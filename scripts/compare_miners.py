"""Head-to-head comparison of factor miners (report vintage: mine 2020-22, validate 2023,
test 2024-01..2026-10).

Every arm starts from the same base pool (the hand library) in its own pool directory
(data/factors/report_<exp>_<arm>/), mines under the same admission rules, and is judged on the
test period, which no miner and no gate ever saw. Metrics follow the protocol in
src/miners/README.md:
  funnel        formulas evaluated -> proposed -> admitted
  decay         IC of admitted factors in mining / validation / test years; test sign hit rate
  P1 (primary)  incremental IC on the test years of the arm's factors combined (equal-weight
                ranks), after removing the base pool and the fixed effect; Newey-West t
  P1 pairs      arm vs arm: paired daily difference of the P1 series, Newey-West t (p1_pairs.csv)
  P2 (primary)  model value over the base pool, 2024-01..2026-10, paired daily score difference
                in bps, Newey-West t, for two models on the same pool columns:
                  p2r  ridge on the stock factors' daily ranks (deterministic)
                  p2   LightGBM, 5-seed bag. A single seed is too noisy: on the same pool seed 0
                       and seed 1 differ by 1.8 bps/day (t 2.8); a 5-seed bag still carries
                       ~0.8 bps of seed noise that the t-stat does not include
  by miner      seeds of one miner averaged, zero-admission seeds included (by_miner.csv)
  diversity     mean |rho| between the arm's factors; effective number of factors
  uniqueness    for each factor, its largest |rho| with any factor of another arm

Usage:
    python scripts/compare_miners.py run --exp h2h                  # all default arms
    python scripts/compare_miners.py run --exp h2h --arms gp_s0 fable
    python scripts/compare_miners.py report --exp h2h               # -> outputs/experiments/h2h/
"""
import _setup  # noqa: F401

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import paths
from src.core.factors import ROOT as FACTORS, FactorStore, zrank

# arm -> (miner, miner settings, budget)
ARMS = {
    "gp_s0": ("gp", {"seed": 0}, 1500), "gp_s1": ("gp", {"seed": 1}, 1500), "gp_s2": ("gp", {"seed": 2}, 1500),
    "random": ("random", {"seed": 0}, 1500),
    # GP after the search-fitness fix (a clashing pool factor stays in the comparison)
    "gpfix_s0": ("gp", {"seed": 0}, 1500), "gpfix_s1": ("gp", {"seed": 1}, 1500),
    "gpfix_s2": ("gp", {"seed": 2}, 1500),
    "fable": ("fable", {}, None),
    "phoenix": ("phoenix", {}, None),
}
SCRIPTS = Path(__file__).resolve().parent
PY = [sys.executable, "-u", "-W", "ignore"]


def nw_t(x, lags=10):
    """Newey-West t-stat of the mean of a daily series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for lag in range(1, lags + 1):
        v += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def pool(exp, arm):
    return f"report_{exp}_{arm}"


def mine(args, pool_name, log):
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(PY + [str(SCRIPTS / "mine.py")] + args + ["--vintage", pool_name],
                           stdout=f, stderr=subprocess.STDOUT, cwd=paths.ROOT)
    if r.returncode:
        raise SystemExit(f"mining failed, see {log}")


def run(exp, arms, force):
    out = paths.OUTPUTS / "experiments" / exp / "logs"
    out.mkdir(parents=True, exist_ok=True)
    base = pool(exp, "base")
    if not (FACTORS / base / "registry.csv").exists():
        print(f"building base pool {base} (hand library)", flush=True)
        mine(["hand"], base, out / "base.log")
    for arm in arms:
        miner, params, budget = ARMS[arm]
        name = pool(exp, arm)
        if (FACTORS / name / "registry.csv").exists() and not force:
            print(f"{arm}: pool exists, skipped (use --force to redo)")
            continue
        shutil.rmtree(FACTORS / name, ignore_errors=True)
        shutil.copytree(FACTORS / base, FACTORS / name)          # same starting pool for every arm
        a = [miner] + (["--budget", str(budget)] if budget else []) + \
            (["--param"] + [f"{k}={v}" for k, v in params.items()] if params else [])
        print(f"{arm}: mining ({' '.join(a)})", flush=True)
        mine(a, name, out / f"{arm}.log")


def backtest_scores(pools, prefix="flgbm_bag_"):
    """Daily beta-neutral scores of one model (flgbm_bag_ = 5-seed LightGBM bag, fridge_ =
    ridge) on each pool, 2024-01..2026-10."""
    from src.core.decisions import decide
    methods = [f"{prefix}{p}" for p in pools]
    subprocess.run(PY + [str(SCRIPTS / "backtest.py")] + methods + ["--start", "2024-01", "--through", "2026-10"],
                   cwd=paths.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
    out = {}
    for p, mth in zip(pools, methods):
        d = pd.read_pickle(paths.BACKTESTS / f"factors_{p}" / f"{mth}.pkl")
        d = d[(d["date"] >= "2024-01-01") & (d["date"] <= "2026-10-31")].reset_index(drop=True)
        d["yhat"] = decide(d, d["s"], None, "beta_neutral", "r_res")
        out[p] = ((2 * d["yhat"] - 1) * d["r"]).groupby(d["date"]).mean()
    return out


def report(exp, arms):
    out = paths.OUTPUTS / "experiments" / exp
    base = FactorStore(vintage=pool(exp, "base"))
    test = base.mask["test"]
    years = base.years
    arms = [a for a in arms if (FACTORS / pool(exp, a) / "registry.csv").exists()]
    rows, frows, values, p1_series = [], [], {}, {}
    for arm in arms:
        miner = ARMS[arm][0]
        st = FactorStore(vintage=pool(exp, arm))
        reg = st.reg
        ids = list(reg.index[(reg["status"] == "pool") & (reg["origin"] == miner)])
        runs = pd.read_csv(st.dir / "mining_runs.csv")
        runs = runs[(runs["miner"] == miner) & (runs.get("dry_run", False) != True)]   # noqa: E712
        log = pd.read_csv(st.dir / "mining_log.csv")
        log = log[log["miner"] == miner]
        dec = log["decision"].fillna("")
        vals = {fid: st.get(fid) for fid in ids}
        values[arm] = vals
        for fid, v in vals.items():
            ic = base.ic_series(v)
            inc = base.incremental(v)["ic_daily"]
            frows.append(dict(arm=arm, id=fid, name=reg.loc[fid, "name"], formula=reg.loc[fid, "formula"],
                              ic_train=np.nanmean(ic[base.mask["train"]]), ic_valid=np.nanmean(ic[base.mask["valid"]]),
                              ic_test=np.nanmean(ic[test]), inc_ic_test=np.nanmean(inc[test]), inc_t_test=nw_t(inc[test])))
        f = pd.DataFrame([r for r in frows if r["arm"] == arm])
        # P1: the arm's factors combined, incremental over the base pool, on the test years
        p1 = p1_t = np.nan
        p1_years = {}
        if vals:
            zs = [pd.DataFrame(zrank(v)[0], index=v.index, columns=v.columns).where(zrank(v)[1]) for v in vals.values()]
            comp = sum(z.fillna(0) for z in zs) / len(zs)
            ic = base.incremental(comp)["ic_daily"]
            p1_series[arm] = pd.Series(ic[test], index=base.r.index[test])
            p1, p1_t = np.nanmean(ic[test]), nw_t(ic[test])
            p1_years = {f"p1_{y}": np.nanmean(ic[test & (years == y)]) for y in (2024, 2025, 2026)}
        # diversity
        mean_rho = eff_n = np.nan
        if len(vals) > 1:
            ks = list(vals)
            c = np.eye(len(ks))
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    c[i, j] = c[j, i] = base.correlation(vals[ks[i]], vals[ks[j]])
            mean_rho = np.abs(c[np.triu_indices(len(ks), 1)]).mean()
            lam = np.clip(np.linalg.eigvalsh(c), 0, None)
            eff_n = lam.sum() ** 2 / (lam ** 2).sum()
        rows.append(dict(arm=arm, evaluated=int(runs["n_tried"].sum()), proposed=len(log),
                         failed_mining_gate=int((~dec.str.startswith(("added", "replaced"))
                                                 & ~dec.str.contains("validation")).sum()),
                         failed_validation=int(dec.str.contains("validation").sum()), admitted=len(ids),
                         ic_train=f["ic_train"].mean() if len(f) else np.nan,
                         ic_valid=f["ic_valid"].mean() if len(f) else np.nan,
                         ic_test=f["ic_test"].mean() if len(f) else np.nan,
                         test_sign_hit=(f["ic_test"] > 0).mean() if len(f) else np.nan,
                         decay_test_over_train=(f["ic_test"] / f["ic_train"]).median() if len(f) else np.nan,
                         p1_inc_ic_test=p1, p1_nw_t=p1_t, **p1_years, mean_abs_rho=mean_rho, eff_n=eff_n))
    summary = pd.DataFrame(rows).set_index("arm")
    # P1 pairs: arm vs arm on the same test days (an arm with no factors adds 0)
    zero = pd.Series(0.0, index=base.r.index[test])
    s1 = {a: p1_series.get(a, zero) for a in arms}
    prow = []
    for a in arms:
        for b2 in arms:
            if a < b2:
                d = (s1[a] - s1[b2]).dropna()
                prow.append(dict(arm_a=a, arm_b=b2, p1_diff=d.mean(), nw_t=nw_t(d.to_numpy())))
    pairs = pd.DataFrame(prow)
    # P2: model value over the base pool, ridge (p2r_) and LightGBM bag (p2_)
    pools = [pool(exp, "base")] + [pool(exp, a) for a in arms]
    for tag, prefix in (("p2r", "fridge_"), ("p2", "flgbm_bag_")):
        sc = backtest_scores(pools, prefix)
        b = sc[pools[0]]
        summary.loc["base", f"{tag}_bps"] = 1e4 * b.mean()
        for a in arms:
            d = (sc[pool(exp, a)] - b).dropna()
            summary.loc[a, f"{tag}_bps"] = 1e4 * sc[pool(exp, a)].mean()
            summary.loc[a, f"{tag}_gain_bps"] = 1e4 * d.mean()
            summary.loc[a, f"{tag}_gain_nw_t"] = nw_t(d.to_numpy())
            for y in (2024, 2025, 2026):
                summary.loc[a, f"{tag}_gain_{y}"] = 1e4 * d[d.index.year == y].mean()
    # uniqueness
    urows = []
    for a in arms:
        for fid, v in values[a].items():
            r = dict(arm=a, id=fid)
            for b2 in arms:
                if b2 != a:
                    cs = [abs(base.correlation(v, w)) for w in values[b2].values()]
                    r[f"max_rho_{b2}"] = max(cs) if cs else np.nan
            urows.append(r)
    uniq = pd.DataFrame(urows)
    for a in arms:
        u = uniq[uniq["arm"] == a].drop(columns=["arm", "id"])
        if len(u):
            m = u.max(axis=1)
            summary.loc[a, "unique_lt_0.5"] = int((m < 0.5).sum())
            summary.loc[a, "shared_ge_0.8"] = int((m >= 0.8).sum())
    # by miner: average the seeds of one miner (gp_s0..2 -> gp), zero-admission seeds included
    fam = summary.drop(index="base").copy()
    fam["miner_arm"] = [a.split("_s")[0] for a in fam.index]
    fam["p1_inc_ic_test"] = fam["p1_inc_ic_test"].fillna(0)
    by_miner = fam.groupby("miner_arm").agg(
        seeds=("admitted", "size"), evaluated=("evaluated", "mean"), admitted=("admitted", "mean"),
        p1_inc_ic_test=("p1_inc_ic_test", "mean"), p2r_gain_bps=("p2r_gain_bps", "mean"),
        p2_gain_bps=("p2_gain_bps", "mean"))
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "p1_pairs.csv", index=False)
    by_miner.to_csv(out / "by_miner.csv")
    summary.to_csv(out / "summary.csv")
    pd.DataFrame(frows).to_csv(out / "factors.csv", index=False)
    uniq.to_csv(out / "uniqueness.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(summary.round(4).T.to_string())
    print("\nby miner (seeds averaged):\n" + by_miner.round(4).to_string())
    print("\nP1 pairs (arm_a - arm_b):\n" + pairs.round(4).to_string(index=False))
    print(f"\nsaved {out.relative_to(paths.ROOT)}/summary.csv, by_miner.csv, p1_pairs.csv, "
          "factors.csv, uniqueness.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "report"])
    ap.add_argument("--exp", default="h2h")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run(args.exp, args.arms, args.force) if args.command == "run" else report(args.exp, args.arms)


if __name__ == "__main__":
    main()
