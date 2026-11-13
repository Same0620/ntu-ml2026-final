"""The factor store: registry, computation, evaluation and correlation-gated admission.

Layout (data/factors/):
  values/<id>_<name>.csv       date x stock values; row t = known before 09:00 on day t
                               (market-wide factors: one "value" column)
  <vintage>/registry.csv       level-0 fields (status "raw") + that vintage's pool ("pool")
  <vintage>/mining_log.csv     every candidate evaluated for that vintage, with the decision

Vintages (separate pools, same code):
  live    mine on 2020-2023, validate 2024-2025         -> used for Phase 1 / Phase 2
  report  mine on 2020-2022, validate 2023              -> 2024 onward stays an honest test

Admission follows the methodology review (data/factors/README.md): every candidate is
oriented so its mining-period IC is positive, then must (1) be simple and well-formed,
(2) not be redundant with the pool (pairwise |rho| and joint R^2 on its 5 nearest members),
(3) add information beyond its 5 nearest members and each stock's long-run average
behaviour (incremental IC t-stat, stock-label permutation test, consistent years),
(4) hold up in the validation years. One conflict may replace the incumbent only if
the candidate is significantly better (paired t). Market-wide factors are a separate,
hand-curated class.
"""
import datetime as dt
import hashlib
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.core import formula as fx
from src.core import ops, paths
from src.core.fields import FIELDS, Fields

ROOT = paths.DATA / "factors"
VALUES = ROOT / "values"
STOCKS_META = paths.LIVE / "meta" / "stocks.csv"
VINTAGES = {
    "live": dict(train=("2020-01-01", "2023-12-31"), valid=("2024-01-01", "2025-12-31"),
                 test=("2026-01-01", "2100-01-01")),
    "report": dict(train=("2020-01-01", "2022-12-31"), valid=("2023-01-01", "2023-12-31"),
                   test=("2024-01-01", "2026-10-31")),     # frozen test window for the report
}
BUILTIN = {"F0099": ("fixed_effect", "builtin:fixed_effect",
                     "each stock's average past daily rank of its market-adjusted open->close return "
                     "(expanding mean, lagged one day): the static 'which stocks fade or rise intraday' effect; "
                     "always in the pool and used as the baseline of every incremental-IC test")}
WARMUP_END = "2020-12-31"


def pool_vintage(pool):
    """Periods of a pool: 'live', 'report', or an experiment pool '<vintage>_<name>'."""
    base = pool if pool in VINTAGES else pool.split("_")[0]
    if base not in VINTAGES:
        raise SystemExit(f"pool {pool!r} must be one of {list(VINTAGES)} or start with '<vintage>_'")
    return base          # coverage is measured after the first year (250-day windows)
COLUMNS = ["id", "name", "level", "kind", "status", "origin", "vintage", "formula", "description",
           "nodes", "primary_field", "ic_train", "icir_train", "ic_valid", "ic_test", "ic50_train",
           "inc_ic_train", "inc_t_train", "inc_t_valid", "perm_z", "r2_nearest", "max_corr", "corr_with",
           "coverage", "turnover", "trials", "path", "updated"]


@dataclass
class AdmissionPolicy:
    corr_threshold: float = 0.80    # |rho| with a pool member at/above this = conflict (0.70 = sensitivity
                                    # check; loosened per the 2nd methodology review: a pairwise 0.84 is the
                                    # same R^2 as the joint rule below, so 0.70 was stricter than it)
    r2_threshold: float = 0.70      # joint daily R^2 on the 5 nearest pool members
    n_nearest: int = 5
    min_coverage: float = 0.90      # share of (stock, day) cells with a value after warm-up
    min_distinct: int = 30          # median distinct values per day
    max_nodes: int = 20
    max_window: int = 250
    # Incremental IC t-stat and permutation z on the mining period must exceed a
    # Bonferroni-style cut for the number of candidates the miner has tried in this vintage
    # (two-sided family alpha 5%): ~3.35 for 62 tries, 4.06 for 1,000, 4.56 for 10,000.
    family_alpha: float = 0.05
    train_t_floor: float = 3.0
    fixed_t: float = 0.0            # > 0: use this cut instead of the Bonferroni one (experiments only)
    # "incremental" (default): the rules above. "standalone" (experiments): the internship archive's
    # rule instead -- standalone mining IC >= standalone_min_ic, same sign on the 50 scored stocks and
    # in validation, |rho| < corr_threshold with every pool member; no incremental or significance test
    mode: str = "incremental"
    standalone_min_ic: float = 0.03
    n_perm: int = 200
    train_year_share: float = 0.75  # share of mining years with positive incremental IC
    valid_t: float = 2.0            # incremental IC t-stat on the validation period
    replace_t: float = 2.0          # paired t (daily IC difference) needed to replace an incumbent
    max_stock_pool: int = 60
    max_per_field: int = 4          # pool members sharing the same primary field
    market_origins: tuple = ("hand", "fable")   # market-wide factors are curated, not mined
    market_min_ic: float = 0.05     # |corr| with the market's average move, mining period
    market_corr: float = 0.80       # time-series |Spearman| with another market factor = conflict
    max_market_pool: int = 15
    free_nodes: int = 10            # fitness = inc t - 0.05 x (nodes - free_nodes)+
    node_penalty: float = 0.05


def policy_from(overrides):
    """AdmissionPolicy with fields overridden from ["name=value", ...] (CLI --set)."""
    p = AdmissionPolicy()
    for item in overrides or []:
        key, _, val = item.partition("=")
        key = key.strip()
        if not hasattr(p, key):
            raise SystemExit(f"unknown policy field {key!r}; fields: {', '.join(asdict(p))}")
        cur = getattr(p, key)
        setattr(p, key, tuple(v.strip() for v in val.split(",")) if isinstance(cur, tuple)
                else type(cur)(float(val)) if isinstance(cur, (int, float)) else val)
    return p


# ---------------------------------------------------------------------------- statistics
def zrank(df):
    """Per-day ranks standardized to mean 0, sd 1 over that day's valid stocks.
    -> (Z with NaN -> 0, valid mask), both numpy (days x stocks)."""
    r = df.rank(axis=1)
    sd = r.std(axis=1, ddof=0).replace(0, np.nan)
    z = r.sub(r.mean(axis=1), axis=0).div(sd, axis=0)
    return z.fillna(0).to_numpy(), z.notna().to_numpy()


def daily_corr(za, va, zb, vb, min_n=10):
    """Per-day correlation of two standardized rank matrices over stocks valid in both."""
    both = va & vb
    n = both.sum(axis=1).astype(float)
    c = (za * zb * both).sum(axis=1) / np.where(n > 0, n, np.nan)
    c[n < min_n] = np.nan
    return c


def tstat(x):
    x = x[~np.isnan(x)]
    return x.mean() / x.std(ddof=1) * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


def t_threshold(n_trials, policy):
    if getattr(policy, "fixed_t", 0) > 0:
        return policy.fixed_t
    n = max(int(n_trials), 1)
    return max(policy.train_t_floor, NormalDist().inv_cdf(1 - policy.family_alpha / (2 * n)))


def kind_of(values):
    spread = values.std(axis=1, skipna=True)
    return "market" if (spread.fillna(0) < 1e-12).all() else "stock"


def value_hash(values):
    v = np.round(values.to_numpy(dtype=float), 10)
    return hashlib.sha1(np.nan_to_num(v, nan=-9.87654321e9).tobytes()).hexdigest()


class FactorStore:
    def __init__(self, data_dir=None, extra_dates=(), vintage="live", policy=None):
        self.vintage = vintage                 # pool name (a vintage, or <vintage>_<experiment>)
        self.periods = VINTAGES[pool_vintage(vintage)]
        self.dir = ROOT / vintage
        self.policy = policy or AdmissionPolicy()
        self.fields = Fields(data_dir, extra_dates)
        self.sids, self.top50 = self.fields.sids, self.fields.top50
        if STOCKS_META.exists():
            meta = pd.read_csv(STOCKS_META, dtype=str).set_index("sid")
            ops.set_groups("industry", meta["industry_code"].fillna("NA"))
        self._targets()
        self._load_control()
        self.reg = self._load_registry()
        self._cache, self._z = {}, {}

    # ---------------------------------------------------------------- targets
    def _targets(self):
        f = self.fields
        self.r = f.returns()                                             # open->close of day t
        intra = f.aligned("F0004") / f.aligned("F0001") - 1              # previous day's open->close
        self.beta = ops.ts_beta(intra, ops.cs_mean(intra), 250)
        self.m = self.r.mean(axis=1)                                     # day's average (100 stocks)
        self.r_res = self.r - self.beta.fillna(1.0).mul(self.m, axis=0)
        self.tz, self.tv = zrank(self.r_res)                             # target ranks, 100 stocks
        self.tz50, self.tv50 = zrank(self.r_res[self.top50])
        # fixed-effect baseline: each stock's average past rank of r_res (known before t)
        rank = self.r_res.rank(axis=1, pct=True) - 0.5
        self.base = rank.shift(1).expanding(min_periods=60).mean()
        self.bz, self.bv = zrank(self.base)
        idx = self.r.index
        self.mask = {p: np.asarray((idx >= a) & (idx <= b)) for p, (a, b) in self.periods.items()}
        self.after_warmup = np.asarray(idx > WARMUP_END)
        self.years = np.asarray(idx.year)

    def _load_control(self):
        """Optional second baseline: a model's out-of-sample scores, data/factors/<pool>/control.pkl
        (scripts/control_scores.py). With it, incremental IC, the permutation test and the miners'
        targets measure what a candidate adds beyond that model as well as beyond F0099."""
        def load(path):
            c = pd.read_pickle(path)
            c.columns = c.columns.astype(str)
            c = c.reindex(index=self.r.index, columns=[str(s) for s in self.r.columns])
            c.columns = self.r.columns
            return c
        self.control, path = None, self.dir / "control.pkl"
        self.extra_controls = {}             # control_extra/<method>.pkl: further models regressed out
        if path.exists():
            self.control = load(path)
            self.cz, self.cv = zrank(self.control)
            for p in sorted((self.dir / "control_extra").glob("*.pkl")):
                if not p.stem.endswith("_long"):
                    self.extra_controls[p.stem] = zrank(load(p))

    def baselines(self):
        """(z, valid) of the regressors every incremental test controls for: F0099, then the
        control model(s)."""
        if self.control is None:
            return [(self.bz, self.bv)]
        return [(self.bz, self.bv), (self.cz, self.cv)] + list(self.extra_controls.values())

    # ---------------------------------------------------------------- registry
    def _load_registry(self):
        path = self.dir / "registry.csv"
        reg = (pd.read_csv(path, dtype={"id": str}, keep_default_na=False, na_values=[""])
               if path.exists() else pd.DataFrame(columns=COLUMNS))
        reg = reg.reindex(columns=COLUMNS).astype({"id": str})
        # An index built as an independent copy: an index sharing memory with the "id"
        # column gets corrupted when rows are updated (pandas access violation).
        reg.index = pd.Index([str(i) for i in reg["id"]])
        fixed = [dict(id=fd["id"], name=fd["name"], level=0, kind=fd["kind"], status="raw", origin="raw",
                      formula="", description=f"{fd['description']} [{fd['source']}; known {fd['available']}]")
                 for fd in FIELDS]
        fixed += [dict(id=fid, name=name, level=1, kind="stock", status="pool", origin="builtin",
                       vintage=self.vintage, formula=form, description=desc)
                  for fid, (name, form, desc) in BUILTIN.items()]
        new = []
        for row in fixed:
            if row["id"] in reg.index:
                for k, v in row.items():
                    reg.at[row["id"], k] = v
            else:
                new.append(row)
        if new:
            add = pd.DataFrame(new).reindex(columns=COLUMNS)
            add.index = pd.Index([r["id"] for r in new])
            reg = pd.concat([reg, add]) if len(reg) else add
        return reg.sort_index()

    def save_registry(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.reg.sort_index().to_csv(self.dir / "registry.csv", index=False)

    def pool(self, kind=None):
        r = self.reg[self.reg["status"] == "pool"]
        return list(r.index if kind is None else r.index[r["kind"] == kind])

    def trials(self, miner=None):
        """Formulas tried in this vintage (by one miner, if given): the larger of the logged
        candidates and the search sizes recorded in mining_runs.csv."""
        logged = searched = 0
        log, runs = self.dir / "mining_log.csv", self.dir / "mining_runs.csv"
        if log.exists():
            t = pd.read_csv(log, usecols=["miner"])
            logged = int(len(t) if miner is None else (t["miner"] == miner).sum())
        if runs.exists():
            r = pd.read_csv(runs)
            searched = int(r["n_tried"].sum() if miner is None else r.loc[r["miner"] == miner, "n_tried"].sum())
        return max(logged, searched)

    def _known_ids(self):
        """Formula -> id across every vintage, so a formula keeps one id everywhere."""
        out, used = {}, set(range(1, 100))
        for d in [x for x in ROOT.glob("*") if x.is_dir()]:
            for name in ("registry.csv", "mining_log.csv"):
                if not (d / name).exists() or (d / name).stat().st_size == 0:
                    continue
                f = d / name
                if f.exists():
                    t = pd.read_csv(f, usecols=["id", "formula"], dtype=str).dropna()
                    for i, form in zip(t["id"], t["formula"]):
                        used.add(int(i[1:]))
                        if str(form).startswith("builtin:"):
                            continue
                        try:
                            out.setdefault(fx.canonical(form), i)
                        except Exception:
                            pass
        return out, used

    def id_for(self, text):
        known, used = self._known_ids()
        used |= {int(i[1:]) for i in self.reg.index}
        return known.get(fx.canonical(text)) or f"F{max(used) + 1:04d}"

    # ---------------------------------------------------------------- values
    def get(self, fid):
        if fid not in self._cache:
            if fid not in self.reg.index:
                raise KeyError(f"{fid} is not in the {self.vintage} registry")
            row = self.reg.loc[fid]
            if str(row["formula"]) == "builtin:fixed_effect":
                self._cache[fid] = self.base
            else:
                self._cache[fid] = (self.fields.aligned(fid) if int(row["level"]) == 0
                                    else fx.evaluate(row["formula"], self.get))
        return self._cache[fid]

    def compute(self, text):
        return fx.evaluate(text, self.get)

    def _zr(self, fid):
        if fid not in self._z:
            self._z[fid] = zrank(self.get(fid))
        return self._z[fid]

    def level(self, text):
        return 1 + max(int(self.reg.loc[r, "level"]) for r in fx.references(text))

    def primary_field(self, text):
        counts = fx.field_counts(text)
        return max(sorted(counts), key=lambda k: counts[k]) if counts else ""

    # ---------------------------------------------------------------- evaluation
    def ic_series(self, values):
        """Daily rank IC vs r_res on the 100 stocks."""
        z, v = zrank(values)
        return daily_corr(z, v, self.tz, self.tv)

    def evaluate(self, values):
        """Metrics that need no pool. Stock factors: daily rank IC vs r_res (100 stocks);
        market factors: Spearman correlation over days with the day's average return."""
        kind = kind_of(values)
        out = dict(kind=kind)
        live = self.r.notna().to_numpy() & self.after_warmup[:, None]
        out["coverage"] = float((values.notna().to_numpy() & live).sum() / max(live.sum(), 1))
        if kind == "stock":
            ic = self.ic_series(values)
            for p, msk in self.mask.items():
                out[f"ic_{p}"] = float(np.nanmean(ic[msk])) if np.isfinite(ic[msk]).any() else np.nan
            tr = ic[self.mask["train"]]
            out["icir_train"] = float(np.nanmean(tr) / np.nanstd(tr)) if np.isfinite(tr).sum() > 2 else np.nan
            z50, v50 = zrank(values[self.top50])
            out["ic50_train"] = float(np.nanmean(daily_corr(z50, v50, self.tz50, self.tv50)[self.mask["train"]]))
            zv, vv = zrank(values)
            zl, vl = zrank(values.shift(1))
            out["turnover"] = float(1 - np.nanmean(daily_corr(zv, vv, zl, vl)))
            distinct = values[live.any(axis=1)].nunique(axis=1)
            out["distinct"] = float(distinct.median()) if len(distinct) else 0.0
        else:
            s = values.iloc[:, 0]
            for p, msk in self.mask.items():
                ok = msk & s.notna().to_numpy() & self.m.notna().to_numpy()
                out[f"ic_{p}"] = float(s[ok].corr(self.m[ok], method="spearman")) if ok.sum() > 20 else np.nan
        return out

    def correlation(self, a, b, period="train"):
        """Mean daily cross-stock Spearman of two stock factors on `period` (or the
        time-series Spearman of two market factors)."""
        msk = self.mask[period]
        if kind_of(a) == "market" or kind_of(b) == "market":
            x, y = a.iloc[:, 0][msk], b.iloc[:, 0][msk]
            ok = x.notna() & y.notna()
            return float(x[ok].corr(y[ok], method="spearman")) if ok.sum() > 20 else 0.0
        za, va = zrank(a)
        zb, vb = zrank(b)
        return float(np.nanmean(daily_corr(za[msk], va[msk], zb[msk], vb[msk])))

    def _pool_rho(self, z, v):
        msk = self.mask["train"]
        out = {}
        for fid in self.pool("stock"):
            zp, vp = self._zr(fid)
            out[fid] = float(np.nanmean(daily_corr(z[msk], v[msk], zp[msk], vp[msk])))
        return out

    def _residual(self, z, v, others, with_base=True):
        """Per day: regress the candidate's ranks on the others' ranks (+ baseline);
        -> residual (days x stocks), valid mask of the residual, daily R^2."""
        bases = self.baselines() if with_base else []
        Xs = [self._zr(f)[0] for f in others] + [z for z, _ in bases]
        Vs = [self._zr(f)[1] for f in others] + [v for _, v in bases]
        if not Xs:
            return z.copy(), v.copy(), np.zeros(len(z))
        X = np.stack(Xs, axis=2)                       # days x stocks x k
        V = np.stack(Vs, axis=2).all(axis=2) & v
        res, r2 = np.zeros_like(z), np.full(len(z), np.nan)
        for t in range(len(z)):
            ok = V[t]
            if ok.sum() < 15:
                V[t] = False
                continue
            A = np.column_stack([X[t, ok], np.ones(ok.sum())])
            y = z[t, ok]
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            e = y - A @ coef
            res[t, ok] = e
            r2[t] = 1 - e.var() / y.var() if y.var() > 0 else np.nan
        return res, V, r2

    def incremental(self, values, exclude=()):
        """Incremental IC: the candidate's ranks residualized each day on its 5 nearest pool
        members and the baselines (fixed effect; the pool's control model if it has one),
        correlated with r_res ranks."""
        p = self.policy
        z, v = zrank(values)
        rho = {k: c for k, c in self._pool_rho(z, v).items() if k not in exclude}
        nearest = sorted(rho, key=lambda k: -abs(rho[k]))[:p.n_nearest]
        _, _, r2 = self._residual(z, v, nearest, with_base=False)
        res, rv, _ = self._residual(z, v, nearest, with_base=True)
        sd = np.sqrt((res ** 2 * rv).sum(axis=1) / np.maximum(rv.sum(axis=1), 1))
        rz = np.where(rv, res / np.where(sd > 0, sd, np.nan)[:, None], 0)
        rz = np.nan_to_num(rz)
        ic = daily_corr(rz, rv, self.tz, self.tv)
        tr, va = self.mask["train"], self.mask["valid"]
        out = dict(nearest=nearest, ic_daily=ic, rho=rho, r2_nearest=float(np.nanmean(r2[tr])) if nearest else 0.0,
                   inc_ic_train=float(np.nanmean(ic[tr])), inc_t_train=float(tstat(ic[tr])),
                   inc_t_valid=float(tstat(ic[va])))
        yrs = sorted(set(self.years[tr]))
        signs = [np.nanmean(ic[tr & (self.years == y)]) > 0 for y in yrs]
        out["train_year_share"] = float(np.mean(signs)) if signs else 0.0
        out["valid_years_positive"] = all(np.nanmean(ic[va & (self.years == y)]) > 0 for y in sorted(set(self.years[va])))
        # stock-label permutation: one random relabelling of stocks for the whole mining period
        R, Y = rz[tr] * rv[tr], self.tz[tr] * self.tv[tr]
        C = R.T @ Y
        n = max((rv[tr] & self.tv[tr]).sum(), 1)
        rng = np.random.default_rng(0)
        null = np.array([C[np.arange(len(C)), rng.permutation(len(C))].sum() / n for _ in range(p.n_perm)])
        out["perm_z"] = float((np.trace(C) / n - null.mean()) / null.std()) if null.std() > 0 else np.nan
        return out

    def fitness(self, m):
        nodes = m.get("nodes") or 0
        t = m.get("inc_t_train")
        t = -np.inf if t is None or not np.isfinite(t) else t
        return t - self.policy.node_penalty * max(0, nodes - self.policy.free_nodes)

    def search_fitness(self, text, values):
        """Fitness for miners, MINING PERIOD ONLY and aligned with the gate: orient the sign, then
        min(incremental t, permutation z, sqrt(2) x the smaller t of odd / even months), minus the
        size penalty; -inf if the gate would reject it for redundancy (>= 2 conflicts, joint R^2)
        or unstable years. Validation and test rows are never used."""
        p = self.policy
        if kind_of(values) != "stock":
            return -np.inf
        tr = self.mask["train"]
        v = values if np.nanmean(self.ic_series(values)[tr]) >= 0 else -values
        z, valid = zrank(v)
        conflicts = [k for k, c in self._pool_rho(z, valid).items() if abs(c) >= p.corr_threshold]
        if len(conflicts) >= 2:
            return -np.inf
        # A pool factor it clashes with stays in the comparison: near-copies of existing factors
        # then score low, instead of looking strong and failing the gate's replacement test.
        inc = self.incremental(v)
        if inc["r2_nearest"] >= p.r2_threshold or inc["train_year_share"] < p.train_year_share:
            return -np.inf
        ic, month = inc["ic_daily"], np.asarray(self.r.index.month)
        halves = [tstat(ic[tr & (month % 2 == k)]) for k in (0, 1)]
        f = min(inc["inc_t_train"], inc["perm_z"], np.sqrt(2) * min(halves))
        f = -np.inf if not np.isfinite(f) else f
        return f - p.node_penalty * max(0, fx.size(text) - p.free_nodes)

    def quick_fitness(self, text, values):
        """Fitness against the current pool (no permutation test), for ranking a batch."""
        if kind_of(values) == "market":
            m = self.evaluate(values)
            return abs(m.get("ic_train") or 0) * 100
        ic = np.nanmean(self.ic_series(values)[self.mask["train"]])
        inc = self.incremental(values if ic >= 0 else -values)
        return self.fitness(dict(nodes=fx.size(text), inc_t_train=inc["inc_t_train"]))

    # ---------------------------------------------------------------- admission
    def admit(self, text, name, description="", origin="hand", miner=None, values=None, log=True, n_trials=None):
        """Evaluate one candidate against the current pool and decide. -> (decision, metrics)
        n_trials: candidates this miner has tried in this vintage (sets the significance cut)."""
        text = fx.canonical(text)
        m = dict(nodes=fx.size(text), primary_field=self.primary_field(text),
                 trials=n_trials if n_trials is not None else self.trials(miner or origin) + 1)
        decision = self._precheck(text, m)
        if decision is None:
            values = self.compute(text) if values is None else values
            m.update(self.evaluate(values))
            if m["kind"] == "stock" and (m.get("ic_train") or 0) < 0:      # orient: train IC > 0
                text, values = fx.canonical(f"neg({text})"), -values
                m.update(self.evaluate(values))
            m["hash"] = value_hash(values)
            decision = (self._admit_market(values, m, origin) if m["kind"] == "market"
                        else self._admit_stock(values, m))
        fid = self.id_for(text)
        if decision.startswith(("added", "replaced")):
            row = {k: m.get(k) for k in COLUMNS if k in m}
            row.update(id=fid, name=name, level=self.level(text), kind=m["kind"], status="pool", origin=origin,
                       vintage=self.vintage, formula=text, description=description,
                       updated=dt.date.today().isoformat())
            new = pd.DataFrame([row]).reindex(columns=COLUMNS).set_index(pd.Index([fid]))
            self.reg = pd.concat([self.reg[self.reg.index != fid], new])
            self._cache[fid] = values
            self._z.pop(fid, None)
        if log:
            self._log(fid, name, text, origin, miner, m, decision)
        return decision, m

    def _precheck(self, text, m):
        p = self.policy
        if m["nodes"] > p.max_nodes:
            return f"rejected: {m['nodes']} nodes > {p.max_nodes}"
        if max(fx.windows(text), default=0) > p.max_window:
            return f"rejected: window > {p.max_window} days"
        pool_forms = {fx.canonical(f) for f in self.reg.loc[self.pool(), "formula"] if not str(f).startswith("builtin:")}
        if text in pool_forms or fx.canonical(f"neg({text})") in pool_forms:
            return "rejected: already in the pool"
        return None

    def _admit_market(self, values, m, origin):
        p = self.policy
        if origin not in p.market_origins:
            return "rejected: market-wide factors are hand-curated only"
        if not abs(m.get("ic_train") or 0) >= p.market_min_ic:
            return f"rejected: |corr with market| {abs(m.get('ic_train') or 0):.3f} < {p.market_min_ic}"
        if np.sign(m.get("ic_valid") or 0) != np.sign(m["ic_train"]):
            return "rejected: validation sign differs"
        corrs = {f: self.correlation(values, self.get(f)) for f in self.pool("market")}
        if corrs:
            k = max(corrs, key=lambda x: abs(corrs[x]))
            m["max_corr"], m["corr_with"] = abs(corrs[k]), k
            if abs(corrs[k]) >= p.market_corr:
                return f"rejected: |rho| {abs(corrs[k]):.2f} with {k}"
        if len(self.pool("market")) >= p.max_market_pool:
            return "rejected: market pool full"
        return "added"

    def _admit_stock(self, values, m):
        p = self.policy
        if m["coverage"] < p.min_coverage:
            return f"rejected: coverage {m['coverage']:.2f} < {p.min_coverage}"
        if m.get("distinct", 0) < p.min_distinct:
            return f"rejected: {m.get('distinct', 0):.0f} distinct values per day < {p.min_distinct}"
        if any(value_hash(self.get(f)) == m["hash"] for f in self.pool("stock")):
            return "rejected: identical values to a pool factor"
        z, v = zrank(values)
        rho = self._pool_rho(z, v)
        if p.mode == "standalone":
            if rho:
                k = max(rho, key=lambda x: abs(rho[x]))
                m["max_corr"], m["corr_with"] = abs(rho[k]), k
                if abs(rho[k]) >= p.corr_threshold:
                    return f"rejected: |rho| {abs(rho[k]):.2f} >= {p.corr_threshold} with {k}"
            if not (m.get("ic_train") or 0) >= p.standalone_min_ic:
                return f"rejected: mining IC {m.get('ic_train') or 0:.3f} < {p.standalone_min_ic}"
            if not (m.get("ic50_train") or 0) > 0:
                return "rejected: opposite sign on the 50 scored stocks"
            if not (m.get("ic_valid") or 0) > 0:
                return "rejected: validation sign differs"
            return "rejected: stock pool full" if len(self.pool("stock")) >= p.max_stock_pool else "added"
        conflicts = [k for k, c in rho.items() if abs(c) >= p.corr_threshold]
        if rho:
            k = max(rho, key=lambda x: abs(rho[x]))
            m["max_corr"], m["corr_with"] = abs(rho[k]), k
        if len(conflicts) >= 2:
            return f"rejected: |rho| >= {p.corr_threshold} with {len(conflicts)} pool factors"
        inc = self.incremental(values, exclude=conflicts)
        m.update({k: inc[k] for k in ["r2_nearest", "inc_ic_train", "inc_t_train", "inc_t_valid", "perm_z"]})
        if inc["r2_nearest"] >= p.r2_threshold:
            return f"rejected: 5 nearest pool factors explain it (R^2 {inc['r2_nearest']:.2f})"
        t_min = t_threshold(m["trials"], p)
        m["t_min"] = t_min
        if not inc["inc_t_train"] >= t_min:
            return f"rejected: incremental t {inc['inc_t_train']:.1f} < {t_min:.2f}"
        if not inc["perm_z"] >= t_min:
            return f"rejected: permutation z {inc['perm_z']:.1f} < {t_min:.2f} (stock fixed effect?)"
        if inc["train_year_share"] < p.train_year_share:
            return f"rejected: positive in {inc['train_year_share']:.0%} of mining years"
        if not (m.get("ic50_train") or 0) > 0:
            return "rejected: opposite sign on the 50 scored stocks"
        if not inc["inc_t_valid"] >= p.valid_t:
            return f"rejected: validation incremental t {inc['inc_t_valid']:.1f} < {p.valid_t}"
        if not inc["valid_years_positive"]:
            return "rejected: a validation year is negative"
        same_field = [f for f in self.pool("stock") if f not in BUILTIN
                      and self.reg.loc[f, "primary_field"] == m["primary_field"] and f not in conflicts]
        if len(same_field) >= p.max_per_field:
            return f"rejected: {len(same_field)} pool factors already built mainly on {m['primary_field']}"
        if not conflicts:
            return "rejected: stock pool full" if len(self.pool("stock")) >= p.max_stock_pool else "added"
        inc_id = conflicts[0]
        if inc_id in BUILTIN:
            return f"rejected: |rho| {abs(rho[inc_id]):.2f} with the built-in {BUILTIN[inc_id][0]}"
        d = self.ic_series(values) - self.ic_series(self.get(inc_id))
        t_tr, t_va = tstat(d[self.mask["train"]]), tstat(d[self.mask["valid"]])
        inc_nodes = self.reg.loc[inc_id, "nodes"]
        inc_nodes = 99 if pd.isna(inc_nodes) else inc_nodes
        if t_tr >= p.replace_t and t_va >= p.replace_t and m["nodes"] <= inc_nodes:
            self.reg.loc[inc_id, "status"] = "retired"
            return f"replaced {inc_id}"
        return f"rejected: |rho| {abs(rho[inc_id]):.2f} with {inc_id}, not significantly better (t {t_tr:.1f} / {t_va:.1f})"

    def _log(self, fid, name, text, origin, miner, m, decision):
        self.dir.mkdir(parents=True, exist_ok=True)
        keep = ["kind", "nodes", "primary_field", "ic_train", "ic_valid", "ic_test", "ic50_train", "inc_ic_train",
                "inc_t_train", "inc_t_valid", "perm_z", "r2_nearest", "max_corr", "corr_with", "coverage", "trials",
                "t_min"]
        row = dict(time=dt.datetime.now().isoformat(timespec="seconds"), vintage=self.vintage, id=fid, name=name,
                   origin=origin, miner=miner or origin, formula=text, decision=decision,
                   **{k: m.get(k) for k in keep}, policy=str(asdict(self.policy)))
        log = self.dir / "mining_log.csv"
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)

    # ---------------------------------------------------------------- files
    def build(self, write_values=True):
        """Refresh raw metrics and value files of every level-0 field and pool member."""
        VALUES.mkdir(parents=True, exist_ok=True)
        for fid in [i for i in self.reg.index if self.reg.loc[i, "status"] in ("raw", "pool")]:
            try:
                v = self.get(fid)
            except FileNotFoundError:     # extra fields (F0041+) before data/live/extra/ exists
                if self.reg.loc[fid, "status"] == "raw":
                    continue
                raise
            m = self.evaluate(v)
            for k in ["ic_train", "icir_train", "ic_valid", "ic_test", "ic50_train", "coverage", "turnover"]:
                if k in m:
                    self.reg.loc[fid, k] = m[k]
            if write_values:
                path = VALUES / f"{fid}_{self.reg.loc[fid, 'name']}.csv"
                out = v.iloc[:, :1].set_axis(["value"], axis=1) if m["kind"] == "market" else v
                out.to_csv(path, float_format="%.8g")
                self.reg.loc[fid, "path"] = str(path.relative_to(paths.ROOT)).replace("\\", "/")
        for kind in ("stock", "market"):
            ids = self.pool(kind)
            for a in ids:
                cs = {b: self.correlation(self.get(a), self.get(b)) for b in ids if b != a}
                if cs:
                    b = max(cs, key=lambda k: abs(cs[k]))
                    self.reg.loc[a, ["max_corr", "corr_with"]] = [abs(cs[b]), b]
        self.save_registry()

    # ---------------------------------------------------------------- panel for methods
    def panel(self, ids=None, with_ranks=True):
        """One row per (date, stock) with a known return or a future date: pool factors
        (+ xs_<id> daily ranks for stock factors) and targets r, y, r_rel, r_res, beta_mkt_250."""
        ids = ids or self.pool()
        cols = {"r": self.r, "beta_mkt_250": self.beta}
        if self.control is not None:            # the control model's score is an input too (stacking)
            cols["CTRL"], cols["xs_CTRL"] = self.control, ops.cs_rank(self.control)
        for fid in ids:
            v = self.get(fid)
            cols[fid] = v
            if with_ranks and self.reg.loc[fid, "kind"] == "stock":
                cols[f"xs_{fid}"] = ops.cs_rank(v)
        long = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
        long.index.names = ["date", "sid"]
        long = long.reset_index()
        future = long["date"] > self.fields.data_dates.max()
        long = long[long["r"].notna() | future].reset_index(drop=True)
        m = long.groupby("date")["r"].transform("mean")
        long["y"] = (long["r"] > 0).astype(float).where(long["r"].notna())
        long["r_rel"] = long["r"] - m
        long["r_res"] = long["r"] - long["beta_mkt_250"].fillna(1.0) * m
        return long
