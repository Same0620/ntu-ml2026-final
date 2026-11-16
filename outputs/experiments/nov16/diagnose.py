"""Why did Nov 16 score -52 bps with ~120 inputs, and how much do big market days drive the score?

A. Nov 16: split the score into the count tilt (more 1s than 0s on a falling day) and stock picking;
   which input families worked that day, beyond beta.
B. Walk-forward 2022-01..2026-10 (lgbm_res_bag, rule beta_neutral_cap): the same split by market
   move; the score implied by the daily IC; the inputs' historical ICs, on calm and on crash days;
   how many independent signals the ~60 cross-sectional inputs amount to.

Run from the repo root:
    python outputs/experiments/nov16/diagnose.py [--teammate path/to/their_file.csv]
Inputs (data/ is gitignored: it holds our submitted 0/1s): data/features_2026-11-16.csv (the
model's inputs, scores and 0/1s for Nov 16, saved from predict_day), data/quotes_2026-11-16.csv
(Yahoo open/close for Nov 16). Writes results.txt, feature_ic.csv, buckets.csv.
"""
import argparse
import sys

sys.path.insert(0, "scripts")
import _setup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from residual_check import nw_t  # noqa: E402
from src.core import paths  # noqa: E402
from src.core.data import load_info  # noqa: E402
from src.core.decisions import decide  # noqa: E402
from src.core.panels import build_panel  # noqa: E402

OUT = paths.OUTPUTS / "experiments" / "nov16"
FAMILIES = {   # by input name (without the xs_ prefix)
    "intraday vs overnight tendency": ["intra_mean_5", "intra_mean_20", "intra_mean_60", "intra_mean_250", "intra_mean_500",
                                       "gap_mean_5", "gap_mean_20", "gap_mean_60", "gap_mean_250", "intra_minus_gap_250", "up_rate_20"],
    "short-term reversal / momentum": ["r_intra", "r_gap", "r_cc", "mom_5", "mom_10", "mom_20", "mom_60", "close_pos",
                                       "upper_shadow", "lower_shadow", "range", "rsi", "macd_n", "bb_pos", "sma_dev"],
    "institutional flows": ["foreign_net_1", "foreign_net_5", "trust_net_1", "trust_net_5", "dealer_self_net_1",
                            "dealer_self_net_5", "dealer_hedge_net_1", "dealer_hedge_net_5", "foreign_hold", "foreign_hold_chg_5"],
    "volatility / liquidity": ["vol_20", "vol_60", "vol_ratio", "log_vol_rel", "log_trades_rel", "log_turnover", "atr_n"],
    "beta / US exposure": ["beta_mkt_60", "beta_mkt_250", "beta_us_250", "beta_usf_250", "us_exp", "us_exp_fresh"],
}
FEATS = [f for fs in FAMILIES.values() for f in fs]
FAMILY_OF = {f: k for k, fs in FAMILIES.items() for f in fs}
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def rank_ic(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank())) if ok.sum() > 10 else np.nan


def split(y, r):
    """score = count tilt (2 x share of 1s - 1) x market + stock picking (the rest)"""
    tot = float(((2 * y - 1) * r).mean())
    tilt = float((2 * y.mean() - 1) * r.mean())
    return tot, tilt, tot - tilt


def daily_ic(df, cols, by="date"):
    """per-date rank IC of each column with r -> DataFrame dates x cols"""
    R = df.groupby(by)[cols + ["r"]].rank()
    R[by] = df[by].to_numpy()
    Z = (R[cols + ["r"]] - R.groupby(by)[cols + ["r"]].transform("mean")) / R.groupby(by)[cols + ["r"]].transform("std", ddof=0)
    P = Z[cols].mul(Z["r"], axis=0)
    P[by] = df[by].to_numpy()
    return P.groupby(by)[cols].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teammate", default=None, help="a teammate's Nov 16 file, compared if given")
    a = ap.parse_args()

    # ---------------- A. Nov 16
    f = pd.read_csv(OUT / "data" / "features_2026-11-16.csv", dtype={"sid": str}).set_index("sid")
    q = pd.read_csv(OUT / "data" / "quotes_2026-11-16.csv", dtype={"id": str}).set_index("id")
    r = (q["y_close"] / q["y_open"] - 1).reindex(f.index)
    b = f["beta_mkt_250"]
    k, c0 = np.polyfit(b, r, 1)
    res = r - (c0 + k * b)
    say("A. Nov 16 (50 stocks, Yahoo open/close)")
    say(f"  market (equal-weight open->close) {r.mean():+.2%}; {int((r < 0).sum())} of 50 fell")
    say(f"  cross-section: r = {c0:+.2%} + {k:+.2%} x beta_250 (a beta-0 stock still fell {c0:+.2%})")
    files = {"model (31 ones)": f["yhat"], "all 0s": pd.Series(0, index=f.index)}
    if a.teammate:
        t = pd.read_csv(a.teammate, dtype={"id": str}, encoding="utf-8-sig").set_index("id").iloc[:, 0].reindex(f.index)
        files[f"teammate ({int(t.sum())} ones)"] = t
    for name, y in files.items():
        tot, tilt, pick = split(y, r)
        say(f"  {name:20s} total {tot * 1e4:+5.0f} bps = count tilt {tilt * 1e4:+5.0f} + stock picking {pick * 1e4:+4.0f}")
    say(f"  model score s: rank IC with r {rank_ic(f['s'].to_numpy(), r.to_numpy()):+.3f}, "
        f"with beta-residual r {rank_ic(f['s'].to_numpy(), res.to_numpy()):+.3f}; "
        f"rank corr(s, beta) {rank_ic(f['s'].to_numpy(), b.to_numpy()):+.3f}")

    # ---------------- B. walk-forward history
    bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
    bt = bt[bt.month <= "2026-10"].reset_index(drop=True)
    bt["y_cap"] = decide(bt, bt.s, None, "beta_neutral_cap")
    g = bt.groupby("date")
    d = pd.DataFrame({"m": g.r.mean(), "xs_sd": g.r.std(ddof=0), "frac": g.y_cap.mean()})
    d["score"] = ((2 * bt.y_cap - 1) * bt.r).groupby(bt.date).mean()
    d["tilt"] = (2 * d.frac - 1) * d.m
    d["pick"] = d.score - d.tilt
    d["ic"] = daily_ic(bt, ["s"])["s"]
    d["pearson"] = g.apply(lambda x: x.s.corr(x.r))
    say()
    say(f"B. Walk-forward {d.index.min().date()}..{d.index.max().date()}, {len(d)} days, lgbm_res_bag + beta_neutral_cap")
    say(f"  mean score {d.score.mean() * 1e4:+.1f} bps/day (sd {d.score.std() * 1e4:.0f}); count tilt {d.tilt.mean() * 1e4:+.1f}, "
        f"stock picking {d.pick.mean() * 1e4:+.1f}")
    v = d[["tilt", "pick"]].var()
    say(f"  variance of the daily score: tilt {v.tilt / d.score.var():.0%}, picking {v.pick / d.score.var():.0%}, "
        f"covariance {1 - (v.tilt + v.pick) / d.score.var():+.0%}")
    imp = (d.pearson * d.xs_sd * np.sqrt(2 / np.pi)).mean()
    say(f"  implied by the IC: Pearson IC {d.pearson.mean():.3f} x cross-sectional sd {d.xs_sd.mean():.2%} x sqrt(2/pi) "
        f"= {imp * 1e4:.1f} bps/day vs actual stock picking {d.pick.mean() * 1e4:.1f}")
    edges = [-1, -0.02, -0.01, -0.003, 0.003, 0.01, 0.02, 1]
    labs = ["<= -2%", "-2..-1%", "-1..-0.3%", "flat", "+0.3..1%", "+1..2%", ">= +2%"]
    d["bucket"] = pd.cut(d.m, edges, labels=labs)
    bk = d.groupby("bucket", observed=True).agg(days=("m", "size"), market=("m", "mean"), share_ones=("frac", "mean"),
                                                 score=("score", "mean"), tilt=("tilt", "mean"), pick=("pick", "mean"),
                                                 ic=("ic", "mean"), xs_sd=("xs_sd", "mean"))
    for col in ("market", "score", "tilt", "pick", "xs_sd"):
        bk[col] = bk[col] * 1e4
    bk.round(3).to_csv(OUT / "buckets.csv")
    say("  by the day's market move (bps; ic = daily rank IC):")
    say("  " + bk.round({"market": 0, "share_ones": 2, "score": 1, "tilt": 1, "pick": 1, "ic": 3, "xs_sd": 0}).to_string().replace("\n", "\n  "))
    big = d.m.abs() >= 0.02
    say(f"  days with |market| >= 2%: {big.mean():.0%} of days, {(d.score[big].abs().sum() / d.score.abs().sum()):.0%} of the "
        f"absolute daily score; worst 10 days sum {d.score.nsmallest(10).sum() * 1e4:+.0f} bps vs total {d.score.sum() * 1e4:+.0f}")

    # inputs' historical ICs (cross-sectional ranks, 50 scored stocks)
    data = paths.data_dir()
    info = load_info(data)
    df, _ = build_panel("features", data, info["Top100@Y"], fresh_us=True)
    df = df[df.sid.isin([str(s) for s in info["Top50@Y"]]) & df.date.isin(d.index)].copy()
    cols = [c for c in FEATS if c in df.columns]
    ic = daily_ic(df, cols)
    crash = ic.index.isin(d.index[d.m <= -0.02])
    tab = pd.DataFrame({"family": [FAMILY_OF[c] for c in cols],
                        "ic_mean": ic.mean(), "nw_t": [nw_t(ic[c].to_numpy()) for c in cols],
                        "ic_crash_days": ic[crash].mean(), "ic_other_days": ic[~crash].mean()}, index=cols)
    xs_b = f["beta_mkt_250"].to_numpy()
    tab["nov16_ic"] = [rank_ic(f[c].to_numpy(), r.to_numpy()) if c in f else np.nan for c in cols]
    tab["nov16_ic_resid"] = [rank_ic(f[c].to_numpy(), res.to_numpy()) if c in f else np.nan for c in cols]
    tab["nov16_corr_beta"] = [rank_ic(f[c].to_numpy(), xs_b) if c in f else np.nan for c in cols]
    tab["worked_nov16"] = np.sign(tab.ic_mean) * tab.nov16_ic_resid    # > 0: helped beyond beta that day
    tab.round(4).to_csv(OUT / "feature_ic.csv")
    say()
    say(f"  {len(cols)} inputs, {len(ic)} days, {int(crash.sum())} crash days (market <= -2%)")
    fam = tab.groupby("family").agg(n=("ic_mean", "size"), mean_abs_ic=("ic_mean", lambda x: x.abs().mean()),
                                    best_t=("nw_t", lambda x: x.abs().max()),
                                    worked_nov16=("worked_nov16", "mean"))
    # signed family composite: each input oriented by its historical IC sign
    sgn = np.sign(tab.ic_mean)
    comp_ic = {k: (ic[[c for c in cols if FAMILY_OF[c] == k]] * sgn[[c for c in cols if FAMILY_OF[c] == k]]).mean(axis=1)
               for k in FAMILIES}
    comp = pd.DataFrame(comp_ic)
    fam["composite_ic"] = comp.mean()
    fam["composite_ic_crash"] = comp[crash].mean()
    say("  input families (composite = mean of the family's ICs, each oriented by its historical sign):")
    say("  " + fam.round(3).to_string().replace("\n", "\n  "))
    say("  corr of the families' daily composite ICs:")
    say("  " + comp.corr().round(2).to_string().replace("\n", "\n  "))
    # effective number of independent signals among the inputs (daily-IC series, oriented)
    lam = np.linalg.eigvalsh((ic * sgn).dropna(axis=1, how="all").fillna(0).corr().to_numpy())
    say(f"  effective number of independent signals (participation ratio of the IC correlation matrix): "
        f"{lam.sum() ** 2 / (lam ** 2).sum():.1f} of {len(cols)}")
    naive = np.sqrt((tab.ic_mean ** 2).sum())
    say(f"  if the {len(cols)} inputs were independent, combined IC = sqrt(sum IC^2) = {naive:.3f}; the model reaches "
        f"{d.ic.mean():.3f}; the best single input {tab.ic_mean.abs().max():.3f} ({tab.ic_mean.abs().idxmax()})")
    say()
    say("  Nov 16, inputs that helped / hurt most beyond beta (worked_nov16 = historical sign x that day's residual IC):")
    for name, part in (("helped", tab.nlargest(6, "worked_nov16")), ("hurt", tab.nsmallest(6, "worked_nov16"))):
        say(f"   {name}: " + ", ".join(f"{i} {v:+.2f}" for i, v in part.worked_nov16.items()))
    (OUT / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
