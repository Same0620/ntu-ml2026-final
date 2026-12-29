"""Tables for the report from the cached predictions. Writes results.txt and tables/*.csv.

    python analyze.py wf       # walk-forward comparison, variants, black-swan test, decision rules
    python analyze.py stages   # the two contest stages, one fit per stage and daily refits
"""
import json
import sys

import numpy as np
import pandas as pd

from common import CACHE, HERE, STAGE1, STAGE2, WF_MONTHS, daily, nw_t, panel, swan_days
from src.core import paths
from src.core.evaluation import daily_ic

OLD = paths.BACKTESTS / "fresh_us"
(HERE / "tables").mkdir(exist_ok=True)
df, feats, sids, day = panel()
m = 1e4 * day["m"]
SWAN = {k: swan_days(day["m"], k) for k in (3, 4, 5)}


def wf(name):
    files = sorted((CACHE / "preds" / "wf").glob(f"{name}_20??-??_20??-??.pkl"))
    p = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    assert sorted(p["month"].unique()) == [str(x) for x in WF_MONTHS], (name, p["month"].nunique())
    assert not p.duplicated(["date", "sid"]).any()
    return p


def old(path):
    p = pd.read_pickle(path)
    return p[p["month"].between(str(WF_MONTHS[0]), str(WF_MONTHS[-1]))].reset_index(drop=True)


def row(name, d, p=None):
    c = d.index
    out = dict(name=name, days=len(d), bps=d.mean(), nw_t=nw_t(d), sd=d.std(), worst=d.min(),
               pos_days=100 * (d > 0).mean(), pos_months=100 * (d.groupby(c.to_period("M")).mean() > 0).mean(),
               slope_m=np.polyfit(m.reindex(c), d, 1)[0])
    if p is not None:
        out["ic"] = daily_ic(p)
    out.update({f"y{y}": v for y, v in d.groupby(c.year).mean().items()})
    out["no_swans"] = d[~c.isin(SWAN[4])].mean()
    return out


def pair(a, b, label):
    x = (a - b).dropna()
    return dict(test=label, diff=x.mean(), nw_t=nw_t(x), days=len(x),
                swan_days_diff=x[x.index.isin(SWAN[4])].mean())


def show(rows, title, file):
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "tables" / f"{file}.csv", index=False)
    print(f"\n== {title}\n{t.to_string(index=False, float_format=lambda v: f'{v:.2f}')}")


def main_wf():
    P = {n: wf(n) for n in ("ridge_res", "ridge_rel", "ridge_raw", "lgbm_bag", "lgbm_raw", "mlp_mse", "mlp_soft",
                            "attn_mse", "attn_soft", "lgbm_recent", "lgbm_on_ridge", "lgbm_mono")}
    P |= {n: old(OLD / f"{f}.pkl") for n, f in (("xgb_bag", "xgb_res_bag"), ("cat_bag", "cat_res_bag"),
                                               ("lgbm_1seed", "lgbm_res"))}
    for n, f in (("fridge", "factors_report/fridge_res_report"),
                 ("factors_lgbm", "factors_report/flgbm_res_report_bag"),
                 ("all_inputs_lgbm", "both_report/lgbm_plus_report_bag")):
        P[n] = pd.read_pickle(paths.BACKTESTS / f"{f}.pkl")
    D = {n: daily(p, "beta_neutral_cap") for n, p in P.items()}
    # reference: this refit must agree with the backtest the project used before
    o = daily(old(OLD / "lgbm_res_bag.pkl"))
    print(f"refit vs the project's cached LightGBM bag: {D['lgbm_bag'].mean():.2f} vs {o.mean():.2f} bps/day, "
          f"daily corr {np.corrcoef(D['lgbm_bag'], o.reindex(D['lgbm_bag'].index))[0, 1]:.4f}")
    blend = P["lgbm_bag"][["date", "sid", "r", "y", "beta_mkt_250", "month"]].copy()
    zs = []
    for n in ("ridge_res", "lgbm_bag", "mlp_mse", "attn_soft"):
        q = blend[["date", "sid"]].merge(P[n][["date", "sid", "s"]], on=["date", "sid"], how="left")
        g = q.groupby("date")["s"]
        zs.append((q["s"] - g.transform("mean")) / g.transform("std"))
    blend["s"] = sum(zs) / len(zs)
    P["blend4"], D["blend4"] = blend, daily(blend)

    show([row(n, D[n], P[n]) for n in P], "Walk-forward 2022-01..2026-10, rule beta_neutral_cap (bps/day)", "wf_all")
    cut = "2024-01-01"
    show([row(n, D[n][D[n].index >= cut], P[n][P[n]["date"] >= cut])
          for n in ("ridge_res", "fridge", "lgbm_bag", "mlp_mse", "attn_soft", "factors_lgbm", "all_inputs_lgbm")],
         "Same, 2024-01..2026-10 only (clean for the mined factors)", "wf_2024")
    L = D["lgbm_bag"]
    show([pair(L, D[n], f"lgbm_bag - {n}") for n in D if n != "lgbm_bag"]
         + [pair(D["mlp_soft"], D["mlp_mse"], "MLP: soft loss - MSE"),
            pair(D["attn_soft"], D["attn_mse"], "attention: soft loss - MSE"),
            pair(D["attn_mse"], D["mlp_mse"], "MSE: attention - MLP"),
            pair(D["attn_soft"], D["mlp_soft"], "soft loss: attention - MLP"),
            pair(D["ridge_res"], D["ridge_raw"], "ridge: target r_res - r"),
            pair(D["ridge_res"], D["ridge_rel"], "ridge: target r_res - r_rel"),
            pair(D["fridge"], D["ridge_res"], "ridge: mined pool - hand features (2024+)")],
         "Paired daily differences", "wf_pairs")

    p = P["lgbm_bag"]
    R = {r: daily(p, r, day) for r in ("sign", "balanced", "beta_neutral", "beta_neutral_cap", "gated_up_cap")}
    show([row(r, d) for r, d in R.items()], "Decision rules on the LightGBM scores", "rules")
    show([pair(R[r], R["beta_neutral_cap"], f"{r} - beta_neutral_cap") for r in R if r != "beta_neutral_cap"],
         "Decision rules, paired", "rules_pairs")

    # raw-return targets: the score includes the market move, so they are also shown with the sign rule
    S = {n: daily(P[n], "sign") for n in ("ridge_raw", "lgbm_raw")}
    show([row(f"{n}, sign rule", d) for n, d in S.items()], "Raw-return target with the sign rule", "raw_sign")

    # black swans
    rows, prs = [], []
    for base, var in (("ridge_res", "ridge_res_drop3"), ("ridge_res", "ridge_res_drop4"),
                      ("ridge_res", "ridge_res_drop5"), ("ridge_raw", "ridge_raw_drop4"),
                      ("lgbm_bag", "lgbm_bag_drop3"), ("lgbm_bag", "lgbm_bag_drop4"),
                      ("lgbm_bag", "lgbm_bag_drop5"), ("lgbm_raw", "lgbm_raw_drop4"),
                      ("mlp_mse", "mlp_mse_drop4")):
        q = wf(var)
        d = daily(q)
        prs.append(pair(d, D[base], f"{var} - {base}"))
        rows.append(row(var, d, q))
        if "raw" in base:
            prs.append(pair(daily(q, "sign"), S[base], f"{var} - {base} (sign rule)"))
    pl = [daily(wf(f"ridge_res_placebo{i}")).mean() - D["ridge_res"].mean() for i in range(20)]
    show(rows, "Trained without black-swan days", "swans")
    show(prs, "Trained without black-swan days, paired against keeping them", "swans_pairs")
    print(f"placebo (ridge, as many random days dropped, 20 draws): mean {np.mean(pl):+.3f}, "
          f"range {min(pl):+.3f} .. {max(pl):+.3f} bps/day")
    d = pd.DataFrame(D)
    d.to_csv(HERE / "tables" / "wf_daily.csv", float_format="%.3f")
    on = d[d.index.isin(SWAN[4])]
    print(f"\nscores on the {len(on)} flagged walk-forward days (bps):\n{on.mean().round(1).to_string()}")
    pd.DataFrame(R).to_csv(HERE / "tables" / "rules_daily.csv", float_format="%.3f")


def main_stages():
    names = ("ridge_res", "fridge", "lgbm_bag", "mlp_mse", "attn_soft", "xgb_bag", "ridge_raw", "lgbm_bag_drop4")
    rows, dl = [], {}
    for mode in ("static", "daily"):
        for n in names:
            files = sorted((CACHE / "preds" / mode).glob(f"{n}.pkl" if mode == "static" else f"{n}_??.pkl"))
            if not files:
                continue
            p = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
            assert not p.duplicated(["date", "sid"]).any()
            for st, q in p.groupby("month"):
                rules = ["beta_neutral_cap"] + (["gated_up_cap"] if n == "lgbm_bag" else [])
                rules += ["sign"] if n == "ridge_raw" else []
                for r in rules:
                    cut = pd.Timestamp(dict(stage1=STAGE1, stage2=STAGE2)[st][0]) if mode == "static" else "day"
                    x = daily(q, r, day, gate=cut, parts=True)
                    d = x["score"]
                    dl[(mode, st, n, r)] = d
                    rows.append(dict(mode=mode, stage=st, rule=r, **{k: v for k, v in row(n, d, q).items()
                                                                     if not k.startswith(("y2", "pos_months"))},
                                     se=d.std() / np.sqrt(len(d)), total=d.sum() / 1e4, market=x["market"].mean(),
                                     picking=x["picking"].mean(), n_up=x["n_up"].mean()))
    for st, (lo, hi) in (("stage1", ("2026-06-01", "2026-09-30")), ("stage2", ("2026-11-16", "2026-12-24"))):
        x = m.loc[lo:hi]
        for nm, sg in (("all 1s", 1), ("all 0s", -1)):
            rows.append(dict(mode="-", stage=st, rule="-", name=nm, days=len(x), bps=sg * x.mean(), sd=x.std(),
                             worst=(sg * x).min(), pos_days=100 * (sg * x > 0).mean(),
                             no_swans=sg * x[~x.index.isin(SWAN[4])].mean(), se=x.std() / np.sqrt(len(x)),
                             total=sg * x.sum() / 1e4))
        best = 1e4 * df[df["sid"].isin(sids) & df["date"].between(lo, hi)]["r"].abs().groupby(df["date"]).mean()
        print(st, "sessions", len(x), "| best possible", round(best.mean(), 1), "bps/day | flagged:",
              [str(d.date()) for d in x.index if d in SWAN[4]])
    show(rows, "Contest stages", "stages")
    pd.DataFrame(dl).to_csv(HERE / "tables" / "stages_daily.csv", float_format="%.3f")


def main_cost():
    rows = []
    for f in sorted((CACHE / "preds" / "static").glob("*.json")):
        rows += json.load(open(f))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    dict(wf=main_wf, stages=main_stages, cost=main_cost)[sys.argv[1]]()
