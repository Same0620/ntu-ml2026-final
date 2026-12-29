"""Decision layers that are learned or optimized (PLAN.md, amendment 2), on LightGBM's walk-forward scores.

    python decision.py            # walk-forward 2023-01..2026-10 -> tables/decision*.csv
    python decision.py contest    # stage 2: second stage fitted on the walk-forward days, scores from the static fit
"""
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from common import CACHE, HERE, STAGE2, daily, nw_t, panel
from src.core.decisions import decide
from src.core.features import GLOBAL_FEATS

df, feats, sids, day = panel()
RET = df[df["sid"].isin(sids)].pivot(index="date", columns="sid", values="r")
GRID = np.arange(51) / 50


def load(name):
    files = sorted((CACHE / "preds" / "wf").glob(f"{name}_20??-??_20??-??.pkl"))
    return pd.concat([pd.read_pickle(f) for f in files], ignore_index=True).sort_values(["date", "sid"]).reset_index(drop=True)


def top_share(p, share):
    """0/1 predictions: 1 for the best-ranked round(share_t * n) stocks of each day."""
    g = p.groupby("date")["s"]
    k = (p["date"].map(share) * g.transform("size")).round()
    return (g.rank(ascending=False, method="first") <= k).astype(int)


def curves(p):
    """S_t(k) in bps for the 51 cuts k/50 -> days x 51."""
    out = {}
    for d, x in p.groupby("date"):
        r = 1e4 * x.sort_values("s", ascending=False)["r"].to_numpy()
        c = np.concatenate([[0], np.cumsum(r)])
        out[d] = (2 * c[np.round(GRID * len(r)).astype(int)] - r.sum()) / len(r)
    return pd.DataFrame(out).T


def day_inputs(p):
    g = p.groupby("date")
    base = pd.Series(decide(p, p["s"], None, "beta_neutral_cap", "r_res"), index=p.index)
    m = day["m"]
    x = pd.DataFrame({"s_mean": g["s"].mean(), "s_sd": g["s"].std(), "s_pos": g["s"].apply(lambda s: (s > 0).mean()),
                      "s_beta": g[["s", "beta_mkt_250"]].corr().iloc[0::2, 1].droplevel(1),
                      "base_share": base.groupby(p["date"]).mean()})
    x["m_sd20"], x["m_mean5"] = m.shift(1).rolling(20).std(), m.shift(1).rolling(5).mean()
    return x.join(day[[c for c in GLOBAL_FEATS if c in day]])


def ridge_fit(X, Y):
    mu, sd = X.mean(), X.std() + 1e-12
    f = lambda Z: ((Z - mu) / sd).clip(-5, 5).fillna(0).to_numpy()   # noqa: E731
    m = Ridge(alpha=len(X)).fit(f(X), Y)
    return lambda Z: m.predict(f(Z))


def binary_mv(p, lam, cov_at):
    """Signs x maximizing x's/n - lam/2 * x'Cx/n^2, by best single flip or swap from the default rule."""
    start = decide(p, p["s"], None, "beta_neutral_cap", "r_res")
    out = np.empty(len(p), int)
    for d, idx in p.groupby("date").indices.items():
        x, s, n = 2.0 * start[idx] - 1, p["s"].to_numpy()[idx], len(idx)
        C = cov_at(d, p["sid"].to_numpy()[idx])
        for _ in range(200):
            g = s / n - lam * (C @ x) / n ** 2                       # gradient of the objective in x
            one = -2 * x * g - 2 * lam * np.diag(C) / n ** 2         # gain of flipping stock i
            both = one[:, None] + one[None, :] - 4 * lam * C * np.outer(x, x) / n ** 2
            np.fill_diagonal(both, one)
            i, j = np.unravel_index(np.argmax(both), both.shape)
            if both[i, j] <= 1e-12:
                break
            x[i] *= -1
            if i != j:
                x[j] *= -1
        out[idx] = (x > 0).astype(int)
    return out


def cov_monthly(fixed=None):
    cache = {}

    def at(d, ids):
        k = fixed if fixed is not None else d.to_period("M").start_time
        if k not in cache:
            R = RET[RET.index < k].iloc[-250:].fillna(0)
            cache[k] = pd.DataFrame(LedoitWolf().fit(R).covariance_, R.columns, R.columns)
        return cache[k].loc[ids, ids].to_numpy()
    return at


def describe(p, yhat, ref=None):
    c = pd.DataFrame(dict(date=p["date"], v=1e4 * (2 * np.asarray(yhat) - 1) * p["r"], y=np.asarray(yhat)))
    d = c.groupby("date")["v"].mean()
    n = c.groupby("date")["y"].sum()
    o = dict(bps=d.mean(), nw_t=nw_t(d), sd=d.std(), ratio=d.mean() / d.std(), worst=d.min(), n_up=n.mean(), n_min=n.min(), n_max=n.max())
    if ref is not None and ref is not d:
        x = d - ref
        o |= dict(vs_default=x.mean(), vs_t=nw_t(x) if x.abs().max() > 0 else 0.0)
    return d, o


def table(rules, p, title, file):
    ref, _ = describe(p, rules["beta_neutral_cap (default)"])
    D, rows = {}, []
    for n, y in rules.items():
        D[n], o = describe(p, y, ref)
        rows.append(dict(rule=n, **o) | {f"y{a}": b for a, b in D[n].groupby(D[n].index.year).mean().items()})
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "tables" / f"{file}.csv", index=False)
    pd.DataFrame(D).to_csv(HERE / "tables" / f"{file}_daily.csv", float_format="%.3f")
    print(f"\n== {title}\n{t.to_string(index=False, float_format=lambda v: f'{v:.2f}')}")


def pick_lambda(p):
    q = p[p["date"] < "2023-01-01"].reset_index(drop=True)
    t = {}
    for lam in (30, 100, 300):
        d, o = describe(q, binary_mv(q, lam, cov_monthly()))
        t[lam] = o["nw_t"]
        print(f"lambda {lam}: 2022 {o['bps']:.2f} bps, sd {o['sd']:.1f}, t {o['nw_t']:.2f}")
    return max(t, key=t.get)


def main():
    p, raw = load("lgbm_bag"), load("ridge_raw")
    lam = pick_lambda(p)
    X, S = day_inputs(p), curves(p)
    best = S.to_numpy().argmax(1) / 50
    raw_share = raw.assign(u=raw["s"] > 0).groupby("date")["u"].mean()
    months = pd.period_range("2023-01", "2026-10", freq="M")
    cut, cur = [], []
    for mo in months:
        tr = X.index < mo.start_time
        te = X.index.to_period("M") == mo
        cut.append(pd.Series(ridge_fit(X[tr], best[tr])(X[te]).clip(0, 1), X.index[te]))
        cur.append(pd.Series(GRID[ridge_fit(X[tr], S[tr].to_numpy())(X[te]).argmax(1)], X.index[te]))
    cut, cur = pd.concat(cut), pd.concat(cur)
    q = p[p["date"] >= "2023-01-01"].reset_index(drop=True)
    rules = {"beta_neutral_cap (default)": decide(q, q["s"], None, "beta_neutral_cap", "r_res"),
             "balanced 25/25": decide(q, q["s"], None, "balanced", "r_res"),
             "cut_ridge": top_share(q, cut), "cut_rawridge": top_share(q, raw_share), "cut_curve": top_share(q, cur),
             f"binary_mv (lambda {lam})": binary_mv(q, lam, cov_monthly())}
    table(rules, q, "Decision layers on LightGBM's ranking, 2023-01..2026-10", "decision")
    print("best possible cut every day (hindsight):", round(S.loc["2023":].max(axis=1).mean(), 1), "bps/day; best constant share:",
          GRID[S.loc["2023":].mean().argmax()], round(S.loc["2023":].mean().max(), 2))
    o = S.loc["2023":].max(axis=1)
    pred = cut.reindex(o.index)
    print("corr(predicted, actual best share):", round(np.corrcoef(pred, S.loc["2023":].to_numpy().argmax(1))[0, 1], 3))


def contest():
    p, raw = load("lgbm_bag"), load("ridge_raw")
    lam = pick_lambda(p)
    X, S = day_inputs(p), curves(p)
    st = pd.read_pickle(CACHE / "preds/static/lgbm_bag.pkl")
    q = st[st["month"] == "stage2"].sort_values(["date", "sid"]).reset_index(drop=True)
    rq = pd.read_pickle(CACHE / "preds/static/ridge_raw.pkl")
    rq = rq[rq["month"] == "stage2"]
    Z = day_inputs(q)
    cut = pd.Series(ridge_fit(X, S.to_numpy().argmax(1) / 50)(Z).clip(0, 1), Z.index)
    cur = pd.Series(GRID[ridge_fit(X, S.to_numpy())(Z).argmax(1)], Z.index)
    rules = {"beta_neutral_cap (default)": decide(q, q["s"], None, "beta_neutral_cap", "r_res"),
             "balanced 25/25": decide(q, q["s"], None, "balanced", "r_res"), "cut_ridge": top_share(q, cut),
             "cut_rawridge": top_share(q, rq.assign(u=rq["s"] > 0).groupby("date")["u"].mean()), "cut_curve": top_share(q, cur),
             f"binary_mv (lambda {lam})": binary_mv(q, lam, cov_monthly(pd.Timestamp(STAGE2[0])))}
    table(rules, q, "Contest, Nov 16 - Dec 24", "decision_contest")


if __name__ == "__main__":
    contest() if sys.argv[1:] == ["contest"] else main()
