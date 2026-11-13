"""Red-team: are we using the predictions correctly when turning s into 0/1?
Cached predictions only (no refits): outputs/backtests/fresh_us/lgbm_res_bag.pkl, outputs/redteam/objectives_preds_2023Q1.pkl."""
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.decisions import decide
pd.set_option("display.width", 250)

p = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
p = p[p.month <= "2026-10"].sort_values(["date", "sid"]).reset_index(drop=True)
g = p.groupby("date")
p["m"] = g["r"].transform("mean")
p["b"] = p.beta_mkt_250.fillna(1.0).clip(0.2, 3.0)
p["rres"] = p.r - p.beta_mkt_250.fillna(1.0) * p.m
p["rrel"] = p.r - p.m
p["sbar"] = g["s"].transform("mean")
p["smed"] = g["s"].transform("median")
p["year"] = p.date.dt.year
m = g["r"].mean()
CAP = (18, 34)


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x))


def sc(y):
    return ((2 * np.asarray(y) - 1) * p.r).groupby(p.date).mean()


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    res = y - a - b * x
    se_b = res.std() / (x.std() * np.sqrt(len(x)))
    se_a = res.std() / np.sqrt(len(x)) * np.sqrt(1 + x.mean() ** 2 / x.var())
    return a, b, a / se_a, b / se_b


def cut_by_beta(order_key, cap=None):
    """Sort each day by order_key (desc), mark 1s from the top until their summed beta reaches half the day's total."""
    out = np.zeros(len(p), dtype=int)
    for _, idx in g.groups.items():
        o = order_key.loc[idx].sort_values(ascending=False).index
        cb = p.b.loc[o].cumsum().to_numpy()
        k = int((cb <= cb[-1] / 2).sum())
        if cap:
            k = int(np.clip(k, *cap))
        out[o[:k]] = 1
    return out


def top_k(key, k):
    rk = key.groupby(p.date).rank(ascending=False, method="first")
    return (rk <= (p.date.map(k) if isinstance(k, pd.Series) else k)).astype(int).to_numpy()


print("=" * 20, "A. does the LEVEL of s mean anything?")
print("s: mean %.1f bps, sd %.1f bps; share s>0: %.3f; realised r_res mean %.1f bps, r mean %.1f bps, share r>0 %.3f (r==0 %.3f)" % (
    1e4 * p.s.mean(), 1e4 * p.s.std(), (p.s > 0).mean(), 1e4 * p.rres.mean(), 1e4 * p.r.mean(), (p.r > 0).mean(), (p.r == 0).mean()))
print("variance of s: between days %.0f%%, within day %.0f%%" % (100 * p.sbar.var() / p.s.var(), 100 * (p.s - p.sbar).var() / p.s.var()))
for tgt in ("rres", "r"):
    a, b, ta, tb = ols(p.s, p[tgt])
    print(f"pooled   {tgt:4s} = {1e4*a:+.1f}bps (t {ta:+.1f}) + {b:.2f}*s (t {tb:.1f})   [calibrated would be 0 + 1*s]")
a, b, ta, tb = ols(p.s - p.sbar, p.rres - g["rres"].transform("mean"))
print(f"WITHIN day  (s - day mean) -> (r_res - day mean): slope {b:.2f} (t {tb:.1f})")
a, b, ta, tb = ols(p.s - p.sbar, p.rrel)
print(f"WITHIN day  (s - day mean) -> (r - m):           slope {b:.2f} (t {tb:.1f})")
D = pd.DataFrame({"sbar": g["s"].mean(), "rres": g["rres"].mean(), "m": m, "smed": g["s"].median(), "share_pos": g["s"].apply(lambda v: (v > 0).mean())})
for tgt in ("rres", "m"):
    a, b, ta, tb = ols(D.sbar, D[tgt])
    print(f"BETWEEN days  day-mean {tgt:4s} = {1e4*a:+.1f}bps (t {ta:+.1f}) + {b:.2f}*day-mean s (t {tb:.1f}); corr {np.corrcoef(D.sbar, D[tgt])[0,1]:+.3f}  (n={len(D)} days)")
print("day-mean s: mean %.1f bps sd %.1f bps; day-mean r_res sd %.1f bps; market m sd %.1f bps" % (1e4 * D.sbar.mean(), 1e4 * D.sbar.std(), 1e4 * D.rres.std(), 1e4 * D.m.std()))
print("share of stocks with s>0 per day: mean %.2f, 5%%..95%% %.2f..%.2f ; corr(share s>0, m) %+.3f" % (D.share_pos.mean(), D.share_pos.quantile(.05), D.share_pos.quantile(.95), np.corrcoef(D.share_pos, D.m)[0, 1]))
print("by year: pooled intercept(bps)/slope of r on s | within-day slope | between-day corr(day-mean s, m) | mean s (bps) | mean r (bps) | share s>0")
for yr, q in p.groupby("year"):
    a, b, _, _ = ols(q.s, q.r)
    _, bw, _, _ = ols(q.s - q.sbar, q.rrel)
    d = D[D.index.year == yr]
    print(f"  {yr}: {1e4*a:+5.1f} / {b:.2f} | {bw:.2f} | {np.corrcoef(d.sbar, d.m)[0,1]:+.3f} | {1e4*q.s.mean():+.1f} | {1e4*q.r.mean():+.1f} | {(q.s>0).mean():.2f}")
print("calibration by LEVEL of s (pooled bins): bin range (bps) -> mean s, mean r_res, mean r, mean r-m, n")
bins = [-np.inf, -30, -20, -10, -5, 0, 5, 10, 15, 20, 30, np.inf]
cb = p.groupby(pd.cut(1e4 * p.s, bins), observed=True).agg(s=("s", "mean"), rres=("rres", "mean"), r=("r", "mean"), rrel=("rrel", "mean"), n=("s", "size"))
print((cb.assign(s=1e4 * cb.s, rres=1e4 * cb.rres, r=1e4 * cb.r, rrel=1e4 * cb.rrel)).round(1).to_string())
print("calibration by WITHIN-DAY position (s - day median, bps):")
cb = p.groupby(pd.cut(1e4 * (p.s - p.smed), [-np.inf, -30, -20, -10, -5, 0, 5, 10, 20, np.inf]), observed=True).agg(r=("r", "mean"), rrel=("rrel", "mean"), n=("s", "size"))
print((cb.assign(r=1e4 * cb.r, rrel=1e4 * cb.rrel)).round(1).to_string())
st = p.groupby("sid").agg(share_pos=("s", lambda v: (v > 0).mean()), mean_s=("s", "mean"), mean_r=("r", "mean"), mean_rres=("rres", "mean"), up=("y", "mean"))
print("per stock: share of days s>0: min %.2f median %.2f max %.2f; stocks with >80%% days s>0: %d, <20%%: %d" % (st.share_pos.min(), st.share_pos.median(), st.share_pos.max(), (st.share_pos > .8).sum(), (st.share_pos < .2).sum()))
print("across the 50 stocks: corr(mean s, mean r_res) %.2f ; corr(mean s, mean r) %.2f ; slope mean r on mean s %.2f" % (np.corrcoef(st.mean_s, st.mean_rres)[0, 1], np.corrcoef(st.mean_s, st.mean_r)[0, 1], np.polyfit(st.mean_s, st.mean_r, 1)[0]))

print("\n" + "=" * 20, "B. rules = 'sort by something, choose a cut'")
rules = {}
rules["beta_neutral (old default)"] = decide(p, p.s, None, "beta_neutral")
rules["beta_neutral_cap[18,34] (new default)"] = cut_by_beta(p.s, CAP)
rules["balanced: s > day median"] = decide(p, p.s, None, "balanced")
rules["sign: s > 0"] = (p.s > 0).astype(int).to_numpy()
for c in (-10, -5, 5, 10):
    rules[f"s > {c:+d} bps (fixed level)"] = (p.s > c * 1e-4).astype(int).to_numpy()
rules["s > day mean"] = (p.s > p.sbar).astype(int).to_numpy()
# ev rule with a constant market view mu (bps): y = 1 iff beta*mu + s > 0
for mu in (-10, -5, -3, 3, 5, 10):
    rules[f"ev: s + beta*({mu:+d}bps) > 0"] = ((p.s + p.b * mu * 1e-4) > 0).astype(int).to_numpy()
# the exact solution of 'max sum (2y-1)s  s.t. beta balance': order by s/beta (Lagrangian: y=1 iff s - lambda*beta > 0)
rules["lagrangian neutral: sort by s/beta, beta cut"] = cut_by_beta(p.s / p.b)
rules["lagrangian neutral, cap"] = cut_by_beta(p.s / p.b, CAP)
rules["sort by (s - day median)/beta, beta cut, cap"] = cut_by_beta((p.s - p.smed) / p.b, CAP)
# level-informed count: k = number of s>0, clipped to the cap (uses the level only for the count)
kpos = g["s"].apply(lambda v: (v > 0).sum())
rules["count = #(s>0) clipped to cap"] = top_k(p.s, kpos.clip(*CAP))
kbn = pd.Series(rules["beta_neutral (old default)"]).groupby(p.date.values).sum()
rules["count = avg(beta-neutral count, #(s>0)), cap"] = top_k(p.s, ((kbn + kpos) / 2).round().clip(*CAP))
# shrunk betas
for lam in (0.0, 0.5):
    t = p.assign(b=1 + lam * (p.b - 1))
    o = np.zeros(len(p), dtype=int)
    for _, idx in g.groups.items():
        od = p.s.loc[idx].sort_values(ascending=False).index
        cbv = t.b.loc[od].cumsum().to_numpy()
        o[od[:int(np.clip((cbv <= cbv[-1] / 2).sum(), *CAP))]] = 1
    rules[f"beta cut with betas shrunk to {lam:.1f}*(b-1)+1, cap"] = o
# per-stock recentering: s minus that stock's trailing 250-day mean of s (past days only)
tr = p.sort_values(["sid", "date"]).groupby("sid")["s"].transform(lambda v: v.shift(1).rolling(250, min_periods=60).mean())
p["s_rc"] = p.s - tr.reindex(p.index)
ok = p.s_rc.notna()
rules["per-stock recentred s, beta cut (from day 61)"] = cut_by_beta(p.s_rc.fillna(p.s))
# walk-forward calibrated E[r] = a + b*s + c*beta fitted on all earlier months, y = 1 iff > 0
months = sorted(p.month.unique())
er = pd.Series(np.nan, index=p.index)
co = []
for mo in months[6:]:
    tr_ = p[p.month < mo]
    te = p[p.month == mo]
    X = np.column_stack([np.ones(len(tr_)), tr_.s, tr_.b])
    w = np.linalg.lstsq(X, tr_.r.to_numpy(), rcond=None)[0]
    er.loc[te.index] = w[0] + w[1] * te.s + w[2] * te.b
    co.append(w)
co = np.array(co)
print("walk-forward calibration r = a + b*s + c*beta: a %.1f..%.1f bps, b %.2f..%.2f, c %.1f..%.1f bps" % (1e4 * co[:, 0].min(), 1e4 * co[:, 0].max(), co[:, 1].min(), co[:, 1].max(), 1e4 * co[:, 2].min(), 1e4 * co[:, 2].max()))
late = er.notna().to_numpy()
rules["calibrated E[r] > 0 (walk-forward, from 2022-07)"] = np.where(late, (er > 0).astype(int), rules["beta_neutral (old default)"])

base = sc(rules["beta_neutral_cap[18,34] (new default)"])
rows = []
for nm, y in rules.items():
    x = sc(y)
    k = pd.Series(y).groupby(p.date.values).sum()
    same = (y == rules["beta_neutral_cap[18,34] (new default)"]).mean()
    rows.append(dict(rule=nm, bps=1e4 * x.mean(), t=tstat(x), sd=1e4 * x.std(), slope_on_m=np.cov(x, m)[0, 1] / m.var(), worst=1e4 * x.min(),
                     n1_mean=k.mean(), n1_p1=k.quantile(.01), n1_p99=k.quantile(.99), same_as_default=same,
                     diff_vs_default=1e4 * (x - base).mean(), paired_t=tstat(x - base) if (x - base).std() > 0 else 0))
print(pd.DataFrame(rows).set_index("rule").round(2).to_string())

print("\n" + "=" * 20, "C. where does the score come from relative to the cut? (new default)")
y = rules["beta_neutral_cap[18,34] (new default)"]
p["y"] = y
k = pd.Series(y).groupby(p.date.values).sum()
rk = g["s"].rank(ascending=False, method="first")
p["dist"] = rk - p.date.map(k) - 0.5          # <0: a 1 (above the cut), >0: a 0
p["c"] = (2 * p.y - 1) * p.r
p["c_rel"] = (2 * p.y - 1) * p.rrel
tot = p.c_rel.sum()
for lo, hi in [(0, 3), (3, 6), (6, 10), (10, 15), (15, 50)]:
    q = p[(p.dist.abs() > lo) & (p.dist.abs() <= hi)]
    print(f"  stocks {lo+1:2d}-{hi:2d} places from the cut: {len(q)/len(p):5.1%} of predictions, mean contribution {1e4*q.c_rel.mean():5.1f} bps each (t {tstat(q.c_rel):4.1f}), {q.c_rel.sum()/tot:5.1%} of the stock-picking total; mean |s - cut| {1e4*(q.s - q.groupby('date').s.transform('median')).abs().mean():.1f} bps")
# tie-breakers for the 6 stocks nearest the cut
near = p.dist.abs() <= 3
for nm, alt in {"all 1s": 1, "all 0s": 0}.items():
    x = sc(np.where(near, alt, p.y))
    print(f"  6 nearest-the-cut stocks -> {nm}: {1e4*x.mean():.2f} bps sd {1e4*x.std():.1f} (default {1e4*base.mean():.2f} sd {1e4*base.std():.1f}), paired t {tstat(x-base):+.2f}")
x = sc(np.where(near, (p.b < g["b"].transform("median")).astype(int), p.y))
print(f"  6 nearest -> low-beta 1 / high-beta 0: {1e4*x.mean():.2f} bps, paired t {tstat(x-base):+.2f}")

print("\n" + "=" * 20, "D. is the day's spread of s (predicted dispersion) a usable confidence signal?")
sd_s = g["s"].std()
disp = g["r"].std()
print("corr(day sd of s, realised dispersion) %.3f ; corr(day sd of s, day score) %.3f ; corr(day sd of s, |m|) %.3f" % (np.corrcoef(sd_s, disp)[0, 1], np.corrcoef(sd_s, base)[0, 1], np.corrcoef(sd_s, m.abs())[0, 1]))
q5 = pd.qcut(sd_s, 5, labels=False)
print("day score by quintile of the day's sd of s:", {int(i): round(1e4 * base[q5 == i].mean(), 1) for i in range(5)}, "| sd:", {int(i): round(1e4 * base[q5 == i].std()) for i in range(5)})
print("(we are fully invested every day at equal weight, so day-level confidence cannot be used for sizing)")

print("\n" + "=" * 20, "E. classifier level vs regression level (cached quarterly single-seed predictions, 2023+)")
try:
    P = pd.read_pickle(paths.OUTPUTS / "redteam" / "objectives_preds_2023Q1.pkl")
    gg = P.groupby("date")
    for v in ("base_mse_rres", "clf_w_absr", "clf_unweighted"):
        sgn = ((2 * (P[v] > 0).astype(int) - 1) * P.r).groupby(P.date).mean()
        bn = ((2 * decide(P, P[v], None, "beta_neutral") - 1) * P.r).groupby(P.date).mean()
        mm = gg["r"].mean()
        print(f"  {v:15s}: sign(score>0) {1e4*sgn.mean():5.2f} bps (sd {1e4*sgn.std():.0f}, slope on m {np.cov(sgn, mm)[0,1]/mm.var():+.2f}, avg 1s {(P[v]>0).groupby(P.date).sum().mean():.1f}) | beta_neutral {1e4*bn.mean():5.2f} | share score>0 {(P[v]>0).mean():.2f} | corr(day share>0, m) {np.corrcoef((P[v]>0).groupby(P.date).mean(), mm)[0,1]:+.3f}")
    print("  realised: share r_res>0 %.3f, share r>0 %.3f, mean r_res %.1f bps, |r_res|-weighted share positive %.3f" % (
        (P.r_res > 0).mean(), (P.r > 0).mean(), 1e4 * P.r_res.mean(), (P.r_res.clip(lower=0).sum() / P.r_res.abs().sum())))
except FileNotFoundError:
    print("  (outputs/redteam/objectives_preds_2023Q1.pkl not found; run scripts/redteam_objectives.py 2023Q1 1)")
