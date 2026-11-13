"""Red-team: IC vs score, split rules, market sensitivity. Uses cached walk-forward predictions only."""
import _setup  # noqa
import numpy as np, pandas as pd
from scipy import stats
from src.core import paths
from src.core.decisions import decide
pd.set_option("display.width", 250)

p = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
p = p[p["month"] <= "2026-10"].reset_index(drop=True)
print(p.shape, p.date.min(), p.date.max(), p.groupby("date").size().describe()[["min", "max"]].to_dict())
print("y == (r>0) agreement:", ((p.r > 0).astype(int) == p.y).mean(), " r==0 share:", (p.r == 0).mean())
g = p.groupby("date")
p["m"] = g["r"].transform("mean")
p["rrel"] = p.r - p.m
b = p.beta_mkt_250.fillna(1).clip(0.2, 3)
p["rres"] = p.r - p.beta_mkt_250.fillna(1) * p.m
print("s describe:", p.s.describe().round(5).to_dict())
print("beta describe:", p.beta_mkt_250.describe().round(3).to_dict())


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x))


# ---- daily ICs
rows = {}
for tgt in ["r", "rrel", "rres"]:
    sp = g.apply(lambda d: stats.spearmanr(d.s, d[tgt])[0], include_groups=False)
    pe = g.apply(lambda d: np.corrcoef(d.s, d[tgt])[0, 1], include_groups=False)
    rows[tgt] = dict(spearman=sp.mean(), sp_t=tstat(sp), sp_pos=(sp > 0).mean(), pearson=pe.mean(), pe_t=tstat(pe))
    if tgt == "rrel":
        ic_sp, ic_pe = sp, pe
print("\nDaily IC of s (mean over days):\n", pd.DataFrame(rows).T.round(4))
print("spearman IC vs rrel by year:\n", ic_sp.groupby(ic_sp.index.year).mean().round(4).to_dict())


# ---- rules
def sc(yhat):
    return ((2 * np.asarray(yhat) - 1) * p.r).groupby(p.date).mean()


def summ(x, name):
    m = g["r"].mean()
    return dict(rule=name, bps=1e4 * x.mean(), t=tstat(x), sd=1e4 * x.std(), mkt_beta=np.cov(x, m)[0, 1] / m.var(),
                corr_m=np.corrcoef(x, m)[0, 1])


yh = {}
yh["balanced"] = decide(p, p.s, None, "balanced")
yh["beta_neutral"] = decide(p, p.s, None, "beta_neutral")
yh["sign(s>0)"] = decide(p, p.s, None, "sign")
for k in (15, 20, 30, 35):
    rk = g["s"].rank(ascending=False, method="first")
    yh[f"top{k}"] = (rk <= k).astype(int).to_numpy()
for lam in (0.5,):
    t = p.assign(beta_mkt_250=1 + lam * (p.beta_mkt_250.fillna(1) - 1))
    yh[f"beta_neutral_shrunk{lam}"] = decide(t, p.s, None, "beta_neutral")
yh["oracle_balanced"] = (g["r"].rank(pct=True, method="first") > 0.5).astype(int).to_numpy()
yh["oracle_sign"] = (p.r > 0).astype(int).to_numpy()
S = {k: sc(v) for k, v in yh.items()}
res = pd.DataFrame([dict(summ(S[k], k), n_up=pd.Series(yh[k]).groupby(p.date.values).sum().mean()) for k in S]).set_index("rule")
print("\nSplit rules on cached lgbm_res_bag scores:\n", res.round(3))
d = S["beta_neutral"] - S["balanced"]
print("beta_neutral - balanced: mean bps %.2f, paired t %.2f" % (1e4 * d.mean(), tstat(d)))
nup = pd.Series(yh["beta_neutral"]).groupby(p.date.values).sum()
print("beta_neutral n_up quantiles:", nup.quantile([.01, .1, .5, .9, .99]).to_dict(), "by year mean:",
      nup.groupby(nup.index.year).mean().round(1).to_dict())

m = g["r"].mean()
disp = g["r"].std()
for k in ("balanced", "beta_neutral"):
    x = S[k]
    big = m.abs() >= 0.015
    f = pd.Series(yh[k]).groupby(p.date.values).mean()
    mk = m * (2 * f - 1)
    print(f"{k}: big-|m| days n={big.sum()} mean {1e4*x[big].mean():.1f} sd {1e4*x[big].std():.0f} | calm mean {1e4*x[~big].mean():.1f} sd {1e4*x[~big].std():.0f}"
          f" | mkt_part mean {1e4*mk.mean():.2f} sd {1e4*mk.std():.1f}; stock_part mean {1e4*(x-mk).mean():.2f} sd {1e4*(x-mk).std():.1f}; corr(mkt,stock) {np.corrcoef(mk, x-mk)[0,1]:.2f}")
    print("   mkt_beta by year:", {yr: round(np.cov(x[i], m[i])[0, 1] / m[i].var(), 3) for yr, i in m.groupby(m.index.year).groups.items()})
    last = m.index[-250:]
    print("   last 250 days: mkt_beta %.3f, mean %.1f bps, up-big days mean %.1f (n=%d), down-big mean %.1f (n=%d)" % (
        np.cov(x[last], m[last])[0, 1] / m[last].var(), 1e4 * x[last].mean(),
        1e4 * x[m >= 0.015].mean(), (m >= 0.015).sum(), 1e4 * x[m <= -0.015].mean(), (m <= -0.015).sum()))

x = (b * p.m)
print("\nslope of r on (beta_est*m): %.3f ; slope of r_rel on (beta_est-1)*m: %.3f"
      % (np.polyfit(x, p.r, 1)[0], np.polyfit((b - 1) * p.m, p.rrel, 1)[0]))
print("corr(s, beta) pooled: %.3f ; mean daily xs corr(s,beta): %.3f" % (
    np.corrcoef(p.s, b)[0, 1], g.apply(lambda d: np.corrcoef(d.s, d.beta_mkt_250.fillna(1))[0, 1], include_groups=False).mean()))

# ---- IC vs score
x = S["balanced"]
print("\n=== IC vs daily score (balanced rule, pure stock picking) ===")
print("corr(score, spearman IC) %.3f | corr(score, pearson IC) %.3f | corr(score, IC_sp*disp) %.3f | corr(score, IC_pe*disp) %.3f"
      % (np.corrcoef(x, ic_sp)[0, 1], np.corrcoef(x, ic_pe)[0, 1], np.corrcoef(x, ic_sp * disp)[0, 1], np.corrcoef(x, ic_pe * disp)[0, 1]))
print("corr(beta_neutral score, spearman IC) %.3f" % np.corrcoef(S["beta_neutral"], ic_sp)[0, 1])
q = pd.qcut(disp, 5, labels=False)
tab = pd.DataFrame({"disp_bps": 1e4 * disp.groupby(q).mean(), "IC_sp": ic_sp.groupby(q).mean(), "IC_pe": ic_pe.groupby(q).mean(),
                    "score_bps": 1e4 * x.groupby(q).mean(),
                    "share_of_total": x.groupby(q).sum() / x.sum(), "bn_score_bps": 1e4 * S["beta_neutral"].groupby(q).mean(),
                    "bn_sd": 1e4 * S["beta_neutral"].groupby(q).std()})
print("by dispersion quintile (xs sd of r across the 50):\n", tab.round(3))
print("corr(IC_sp, disp) %.3f ; mean IC %.4f ; disp-weighted mean IC %.4f" % (np.corrcoef(ic_sp, disp)[0, 1], ic_sp.mean(), (ic_sp * disp).sum() / disp.sum()))
p["dec"] = g["s"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
print("mean r_rel (bps) by daily s-decile:", (1e4 * p.groupby("dec").rrel.mean()).round(1).to_dict())
print("mean |r_rel| (bps) by daily s-decile:", (1e4 * p.groupby("dec").rrel.apply(lambda v: v.abs().mean())).round(0).to_dict())
print("capture: balanced / oracle_balanced = %.3f" % (S["balanced"].mean() / S["oracle_balanced"].mean()))
above = p.s > g["s"].transform("median")
acc = (above == (p.rrel > 0)).mean()
wacc = ((above == (p.rrel > 0)) * p.rrel.abs()).sum() / p.rrel.abs().sum()
print("directional acc on r_rel (median split): %.4f ; |r_rel|-weighted acc: %.4f" % (acc, wacc))
print("plain accuracy of beta_neutral yhat vs y: %.4f" % (yh["beta_neutral"] == p.y).mean())
for nm, ss in {"s*beta": p.s * b, "s/beta": p.s / b}.items():
    y = decide(p, ss, None, "balanced")
    print(nm, "balanced bps %.2f" % (1e4 * sc(y).mean()))

for mth in ["lgbm_res", "xgb_res_bag", "cat_res_bag", "ridge_res", "mlp_res"]:
    q_ = pd.read_pickle(paths.BACKTESTS / "fresh_us" / f"{mth}.pkl")
    q_ = q_[q_.month <= "2026-10"].reset_index(drop=True)
    gg = q_.groupby("date")
    rr = q_.r - gg["r"].transform("mean")
    ic = pd.concat([gg["s"].rank(), rr.groupby(q_.date).rank()], axis=1).groupby(q_.date).corr().iloc[0::2, 1].mean()
    sb = ((2 * decide(q_, q_.s, None, "balanced") - 1) * q_.r).groupby(q_.date).mean()
    sn = ((2 * decide(q_, q_.s, None, "beta_neutral") - 1) * q_.r).groupby(q_.date).mean()
    print(f"{mth:12s} IC_sp(rrel) {ic:.4f} balanced {1e4*sb.mean():.2f} beta_neutral {1e4*sn.mean():.2f} bps")
allp = {}
for mth in ["lgbm_res_bag", "xgb_res_bag", "cat_res_bag", "ridge_res", "mlp_res"]:
    q_ = pd.read_pickle(paths.BACKTESTS / "fresh_us" / f"{mth}.pkl")
    q_ = q_[q_.month <= "2026-10"]
    allp[mth] = q_.set_index(["date", "sid"]).s
A = pd.DataFrame(allp).dropna()
R = A.groupby(level=0).rank(pct=True)
pp = p.set_index(["date", "sid"]).loc[A.index].reset_index()
base = ((2 * decide(pp, pp.s, None, "beta_neutral") - 1) * pp.r).groupby(pp.date).mean()
for nm, cols in {"lgbm+xgb+cat": ["lgbm_res_bag", "xgb_res_bag", "cat_res_bag"], "all5": list(allp),
                 "lgbm+ridge+mlp": ["lgbm_res_bag", "ridge_res", "mlp_res"]}.items():
    ss = R[cols].mean(axis=1).to_numpy()
    x2 = ((2 * decide(pp, ss, None, "beta_neutral") - 1) * pp.r).groupby(pp.date).mean()
    print(f"rank-ensemble {nm}: beta_neutral {1e4*x2.mean():.2f} bps t {tstat(x2):.1f} (lgbm_res_bag {1e4*base.mean():.2f}; paired t {tstat(x2 - base):.2f})")
