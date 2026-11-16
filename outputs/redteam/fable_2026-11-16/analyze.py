"""Paired comparison of raw-return models (rule sign) and count hybrids with the Phase 2 default.
Run from the repo root after fit.py:  python outputs/redteam/fable_2026-11-16/analyze.py
Writes results.txt, daily.csv (daily scores), counts.csv (daily share of 1s), summary.csv."""
import sys, io
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from pathlib import Path
from src.core import paths
from src.core.decisions import decide
from src.core.market import MarketUsRevGated90, MarketRidge, MarketUsRev, daily_market
from src.core.evaluation import walk_forward_market
from src.core.data import load_info
from src.core.panels import build_panel
from residual_check import nw_t

OUT = Path(__file__).resolve().parent
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
buf = io.StringIO()
def P(*a):
    print(*a); print(*a, file=buf)

data = paths.data_dir(); info = load_info(data)
df, feats = build_panel("features", data, info["Top100@Y"], fresh_us=True)
day = daily_market(df, info["Top50@Y"])
bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
bt = bt[bt.month <= "2026-10"].sort_values(["date", "sid"]).reset_index(drop=True)
months = pd.period_range("2022-01", "2026-10", freq="M")
mh = walk_forward_market(day, MarketUsRevGated90, months)
m_ridge = walk_forward_market(day, MarketRidge, months)
m_usrev = walk_forward_market(day, MarketUsRev, months)

Y = {"default": decide(bt, bt.s, mh, "gated_up_cap", "r_res"),
     "cap (no gate)": decide(bt, bt.s, None, "beta_neutral_cap"),
     "all 0": np.zeros(len(bt), int)}
raw = {}
for n in ["ridge_r_xs", "ridge_r_all", "ridge_r_all_hi", "lgbm_r_bag"]:
    f = OUT / f"preds_{n}.pkl"
    if not f.exists():
        P(f"(missing {f.name})"); continue
    p = pd.read_pickle(f).sort_values(["date", "sid"]).reset_index(drop=True)
    assert (p.date.values == bt.date.values).all() and (p.sid.values == bt.sid.values).all()
    raw[n] = p.s.to_numpy()
    Y[n + " | sign"] = (raw[n] > 0).astype(int)

def topk(s, k_by_date):
    """ranking s, k ones per day"""
    rk = pd.Series(s).groupby(bt.date.values).rank(method="first", ascending=False).to_numpy()
    return (rk <= bt.date.map(k_by_date).to_numpy()).astype(int)
for n, lab in (("ridge_r_all", "H1 default rank + ridge_r_all count"), ("lgbm_r_bag", "H2 default rank + lgbm_r count")):
    if n in raw:
        Y[lab] = topk(bt.s.to_numpy(), pd.Series(Y[n + " | sign"]).groupby(bt.date.values).sum())
Y["H3 ev+ridge (lgbm_res_bag)"] = decide(bt, bt.s, m_ridge, "ev", "r_res")

g = bt.groupby("date")
m = g["r"].mean()
S = pd.DataFrame({k: pd.Series((2 * v - 1) * bt.r.to_numpy()).groupby(bt.date.values).mean() for k, v in Y.items()})
F = pd.DataFrame({k: pd.Series(v).groupby(bt.date.values).mean() for k, v in Y.items()})
S.index = F.index = m.index
MK = F.mul(2).sub(1).mul(m, axis=0)          # market part
PK = S - MK                                   # stock picking
P(f"days {len(S)} ({S.index[0].date()}..{S.index[-1].date()}); market m: mean {1e4*m.mean():+.2f} bps, sd {1e4*m.std():.1f}, mean|m| {1e4*m.abs().mean():.1f}")

def w28(x, n=28):
    return x.rolling(n).sum().dropna()
rows = {}
for k in S:
    x, d = S[k], S[k] - S["default"]
    t28 = w28(x)
    rows[k] = {"bps": 1e4 * x.mean(), "nw_t": nw_t(x.to_numpy()), "sd": 1e4 * x.std(),
               "vs_def": 1e4 * d.mean(), "vs_def_t": nw_t(d.to_numpy()) if d.abs().sum() > 0 else 0.0,
               "mkt_part": 1e4 * MK[k].mean(), "mkt_t": nw_t(MK[k].to_numpy()) if MK[k].abs().sum() > 0 else 0.0,
               "pick_part": 1e4 * PK[k].mean(), "ones_mean": 50 * F[k].mean(), "ones_sd": 50 * F[k].std(),
               "corr(tilt,m)": np.corrcoef(2 * F[k] - 1, m)[0, 1] if F[k].std() > 0 else np.nan,
               "P(28tot<0)": (t28 < 0).mean(), "28tot_mean": t28.mean(), "28tot_sd": t28.std(),
               "worst": 1e4 * x.min(), "worst10": 1e4 * x.nsmallest(10).sum(), "best": 1e4 * x.max()}
    rows[k].update({f"y{y}": 1e4 * x[x.index.year == y].mean() for y in range(2022, 2027)})
T = pd.DataFrame(rows).T
P("\n== Summary (bps; vs_def = paired difference with the default, NW lag 5) ==")
P(T.round(2).to_string())
P("\npaired difference by year (bps/day):")
P(pd.DataFrame({k: (S[k] - S["default"]).groupby(S.index.year).mean() * 1e4 for k in S}).T.round(2).to_string())

bins = [-1, -0.02, -0.01, -0.003, 0.003, 0.01, 0.02, 1]
labs = ["<=-2%", "-2..-1%", "-1..-0.3%", "flat", "+0.3..1%", "+1..2%", ">=+2%"]
b = pd.cut(m, bins, labels=labs)
P("\n== Score by the day's market move (bps) ==")
tb = (S.groupby(b, observed=True).mean() * 1e4).T
P("days: " + ", ".join(f"{k} {v}" for k, v in b.value_counts().reindex(labs).items()))
P(tb.round(1).to_string())
P("\n== Share of 1s by the day's market move =="); P(F.groupby(b, observed=True).mean().T.round(2).to_string())
P("\n== Market part by bucket (bps) =="); P((MK.groupby(b, observed=True).mean() * 1e4).T.round(1).to_string())
P("\n== Stock-picking part by bucket (bps) =="); P((PK.groupby(b, observed=True).mean() * 1e4).T.round(1).to_string())

P("\n== Does a daily view predict m? (walk-forward) ==")
pred = {"MarketRidge m_hat": m_ridge.reindex(m.index), "us_rev m_hat": m_usrev.reindex(m.index),
        "default mean score": bt.groupby("date")["s"].mean()}
for n, s in raw.items():
    pred[f"{n} mean prediction"] = pd.Series(s).groupby(bt.date.values).mean().set_axis(m.index)
    pred[f"{n} share of 1s - its mean"] = F[n + " | sign"] - F[n + " | sign"].mean()
for k, v in pred.items():
    c = np.corrcoef(v, m)[0, 1]; sp = v.rank().corr(m.rank())
    hit = (np.sign(v) == np.sign(m)).mean()
    z = np.sign(v) * m
    P(f"  {k:36s} corr {c:+.3f}  rank corr {sp:+.3f}  sign hit {hit:.1%}  all-in on its sign {1e4*z.mean():+.1f} bps/day (NW t {nw_t(z.to_numpy()):+.2f}); "
      + " ".join(f"{y}:{np.corrcoef(v[v.index.year==y], m[m.index.year==y])[0,1]:+.2f}" for y in range(2022, 2027)))

P("\n== Q1: what a market view is worth (bps/day), as a function of forecast quality rho = corr(m_hat, m) ==")
rng = np.random.default_rng(0)
mz = (m - m.mean()) / m.std()
s_def = bt.s.to_numpy()
k_cap = pd.Series(Y["cap (no gate)"]).groupby(bt.date.values).sum().set_axis(m.index)
def sc(y):
    return pd.Series((2 * y - 1) * bt.r.to_numpy()).groupby(bt.date.values).mean().mean() * 1e4
def tilt_score(sign, lo, hi):
    return sc(topk(s_def, pd.Series(np.where(sign > 0, hi, lo), index=m.index)))
def shift_score(sign, d):
    return sc(topk(s_def, (k_cap + d * np.sign(sign)).clip(0, 50).astype(int)))
P(f"  baseline: cap (no gate) {1e4*S['cap (no gate)'].mean():.2f}; perfect sign all-in = mean|m| = {1e4*m.abs().mean():.1f}")
res = []
for rho in [1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.0]:
    acc = {"hit": [], "all-in": [], "ones 15/35": [], "ones 10/40": [], "cap count +-5": []}
    for _ in range(1 if rho == 1 else 30):
        fc = rho * mz.to_numpy() + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(mz))
        sg = np.sign(fc)
        acc["hit"].append((sg == np.sign(mz)).mean())
        acc["all-in"].append(1e4 * (sg * m).mean())
        acc["ones 15/35"].append(tilt_score(sg, 15, 35)); acc["ones 10/40"].append(tilt_score(sg, 10, 40))
        acc["cap count +-5"].append(shift_score(sg, 5))
    res.append({"rho": rho, **{k: np.mean(v) for k, v in acc.items()}, "sim_sd_allin": np.std(acc["all-in"])})
P(pd.DataFrame(res).round(2).to_string(index=False))
P("  (m_hat = rho*z(m) + noise, only its sign is used, a bet every day; 30 noise draws per rho.")
P("   'ones a/b': default ranking, a ones if m_hat<0, b if m_hat>0; 'cap count +-5': the cap file's count +-5)")

S.to_csv(OUT / "daily.csv"); F.to_csv(OUT / "counts.csv"); T.to_csv(OUT / "summary.csv")
(OUT / "results.txt").write_text(buf.getvalue(), encoding="utf-8")
