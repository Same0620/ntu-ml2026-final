"""Red-team: is squared-error regression on clipped r_res the right objective for the competition score?
Quarterly walk-forward (cheaper than the repo's monthly one), same features / hyper-parameters as lgbm_res,
SEEDS seeds averaged, variants differ only in target / loss / weights. Writes outputs/redteam/objectives_*.csv.
Usage: python scripts/redteam_objectives.py [start_quarter=2024Q1] [n_seeds=2]"""
import _setup  # noqa
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from scipy import stats
from src.core import paths
from src.core.data import load_info
from src.core.decisions import decide
from src.core.panels import build_panel
from src.core.method import training_target
from src.methods.lightgbm.method import PARAMS

START = sys.argv[1] if len(sys.argv) > 1 else "2024Q1"
SEEDS = range(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
OUT = paths.OUTPUTS / "redteam"
data = paths.data_dir()
info = load_info(data)
df, feats = build_panel("features", data, info["Top100@Y"], fresh_us=True)
sids = info["Top50@Y"]
df = df[df.date <= "2026-10-31"].reset_index(drop=True)
df["disp"] = df.groupby("date")["r_rel"].transform("std")
print("panel", df.shape, len(feats), "features")


def clip(v, q=0.005):
    lo, hi = np.quantile(v, [q, 1 - q])
    return np.clip(v, lo, hi)


def reg(X, y, seed, w=None, **kw):
    return lgb.LGBMRegressor(**{**PARAMS, "random_state": seed, **kw}).fit(X, y, sample_weight=w)


def fit_predict(variant, train, test, seed):
    d = train.dropna(subset=["r_res"])
    X, Xt = d[feats], test[feats]
    y = clip(d["r_res"].to_numpy())
    if variant == "base_mse_rres":
        return reg(X, y, seed).predict(Xt)
    if variant == "mse_rrel":
        return reg(X, clip(d["r_rel"].to_numpy()), seed).predict(Xt)
    if variant == "mse_noclip":
        return reg(X, d["r_res"].to_numpy(), seed).predict(Xt)
    if variant == "mse_clip5pct":
        return reg(X, clip(d["r_res"].to_numpy(), 0.05), seed).predict(Xt)
    if variant == "huber":
        return reg(X, y * 100, seed, objective="huber", alpha=1.0).predict(Xt)   # in % units, delta = 1%
    if variant == "l1":
        return reg(X, y * 100, seed, objective="regression_l1").predict(Xt)
    if variant == "mse_volscaled":       # target r_res / vol_20 (equalises stocks); score back in return units
        v = d["vol_20"].clip(lower=0.005).fillna(d["vol_20"].median()).to_numpy()
        z = reg(X, clip(d["r_res"].to_numpy() / v), seed).predict(Xt)
        return z * test["vol_20"].clip(lower=0.005).fillna(0.02).to_numpy()
    if variant == "mse_volscaled_z":     # same model, ranked by the z-score itself
        v = d["vol_20"].clip(lower=0.005).fillna(d["vol_20"].median()).to_numpy()
        return reg(X, clip(d["r_res"].to_numpy() / v), seed).predict(Xt)
    if variant == "mse_dayscaled":       # target r_rel / that day's dispersion: every day counts the same (IC-like)
        return reg(X, clip((d["r_rel"] / d["disp"]).to_numpy()), seed).predict(Xt)
    if variant == "mse_dispweighted":    # extra weight on high-dispersion days
        return reg(X, y, seed, w=(d["disp"] / d["disp"].mean()).to_numpy()).predict(Xt)
    if variant in ("clf_w_absr", "clf_unweighted"):
        lab = (d["r_res"].to_numpy() > 0).astype(int)
        w = np.abs(y) / np.abs(y).mean() if variant == "clf_w_absr" else None
        m = lgb.LGBMClassifier(**{**PARAMS, "objective": "binary", "random_state": seed}).fit(X, lab, sample_weight=w)
        return m.predict_proba(Xt)[:, 1] - 0.5
    if variant == "lambdarank":
        d2 = d.sort_values("date")
        lab = d2.groupby("date")["r_res"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)).astype(int)
        grp = d2.groupby("date", sort=False).size().to_numpy()
        m = lgb.LGBMRanker(**{**PARAMS, "objective": "lambdarank", "random_state": seed, "lambdarank_truncation_level": 100,
                              "label_gain": list(range(10))}).fit(d2[feats], lab, group=grp)
        return m.predict(Xt)
    if variant == "xendcg":
        d2 = d.sort_values("date")
        lab = d2.groupby("date")["r_res"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)).astype(int)
        grp = d2.groupby("date", sort=False).size().to_numpy()
        m = lgb.LGBMRanker(**{**PARAMS, "objective": "rank_xendcg", "random_state": seed}).fit(d2[feats], lab, group=grp)
        return m.predict(Xt)
    raise ValueError(variant)


VARIANTS = ["base_mse_rres", "mse_rrel", "mse_noclip", "mse_clip5pct", "huber", "mse_volscaled",
            "mse_dayscaled", "mse_dispweighted", "clf_w_absr", "clf_unweighted", "lambdarank"]
quarters = pd.period_range(START, "2026Q4", freq="Q")
preds = []
t0 = time.time()
for q in quarters:
    train = df[df.date < q.start_time]
    test = df[(df.date >= q.start_time) & (df.date <= q.end_time) & df.sid.isin(sids)]
    if not len(test):
        continue
    out = test[["date", "sid", "r", "r_rel", "r_res", "beta_mkt_250", "disp"]].copy()
    for v in VARIANTS:
        out[v] = np.mean([fit_predict(v, train, test, s) for s in SEEDS], axis=0)
    preds.append(out)
    print(q, len(train), len(test), "%.0fs" % (time.time() - t0), flush=True)
P = pd.concat(preds, ignore_index=True)
P.to_pickle(OUT / f"objectives_preds_{START}.pkl")


def tstat(x):
    return x.mean() / x.std() * np.sqrt(len(x))


g = P.groupby("date")
rows, daily = [], {}
for v in VARIANTS:
    ic = g.apply(lambda d: stats.spearmanr(d[v], d.r_rel)[0], include_groups=False)
    icp = g.apply(lambda d: np.corrcoef(d[v], d.r_rel)[0, 1], include_groups=False)
    disp = g["disp"].first()
    sb = ((2 * decide(P, P[v], None, "balanced") - 1) * P.r).groupby(P.date).mean()
    sn = ((2 * decide(P, P[v], None, "beta_neutral") - 1) * P.r).groupby(P.date).mean()
    daily[v] = sn
    daily[v + "|bal"] = sb
    rows.append(dict(variant=v, ic_sp=ic.mean(), ic_pe=icp.mean(), ic_dispw=(ic * disp).sum() / disp.sum(),
                     balanced_bps=1e4 * sb.mean(), bn_bps=1e4 * sn.mean(), bn_t=tstat(sn), bn_sd=1e4 * sn.std()))
R = pd.DataFrame(rows).set_index("variant")
D = pd.DataFrame(daily)
for v in VARIANTS:
    R.loc[v, "bn_minus_base"] = 1e4 * (D[v] - D["base_mse_rres"]).mean()
    R.loc[v, "paired_t"] = tstat(D[v] - D["base_mse_rres"]) if v != "base_mse_rres" else 0
    R.loc[v, "bal_minus_base"] = 1e4 * (D[v + "|bal"] - D["base_mse_rres|bal"]).mean()
    R.loc[v, "bal_paired_t"] = tstat(D[v + "|bal"] - D["base_mse_rres|bal"]) if v != "base_mse_rres" else 0
    R.loc[v, "corr_s_base"] = g.apply(lambda d: stats.spearmanr(d[v], d["base_mse_rres"])[0], include_groups=False).mean()
pd.set_option("display.width", 250)
print(f"\n{len(D)} days from {START}, seeds {list(SEEDS)}, quarterly refit")
print(R.round(3).to_string())
R.to_csv(OUT / f"objectives_{START}.csv")
D.to_csv(OUT / f"objectives_daily_{START}.csv")
# simple rank-average blends with the base
for combo in (["base_mse_rres", "clf_w_absr"], ["base_mse_rres", "lambdarank"], ["base_mse_rres", "mse_volscaled"], ["base_mse_rres", "huber"],
              ["base_mse_rres", "clf_w_absr", "lambdarank", "huber"]):
    s = g[combo].rank(pct=True).mean(axis=1)
    x = ((2 * decide(P, s, None, "beta_neutral") - 1) * P.r).groupby(P.date).mean()
    print("blend", "+".join(combo), "bn %.2f bps, vs base %+.2f (paired t %.2f)" % (1e4 * x.mean(), 1e4 * (x - D["base_mse_rres"]).mean(), tstat(x - D["base_mse_rres"])))
print("total %.0fs" % (time.time() - t0))
