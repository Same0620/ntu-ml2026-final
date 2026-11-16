"""(a) The Nov 16 file of each raw-return model; (b) threshold / tournament view of the remaining 28 sessions.
Run from the repo root after fit.py and analyze.py:
    python outputs/redteam/fable_2026-11-16/nov16_and_tournament.py path/to/teammate_2026-11-16.csv
(the teammate's Nov 16 file, columns id, value; it stays out of the repo).
Writes results_nov16_tournament.txt."""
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

OUT = Path(__file__).resolve().parent
TEAMMATE = Path(sys.argv[1])   # the teammate's Nov 16 file (not in the repo)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
buf = io.StringIO()
def P(*a):
    print(*a); print(*a, file=buf)

# ---------------- (a) Nov 16 ----------------
N16 = paths.OUTPUTS / "experiments" / "nov16" / "data"
q = pd.read_csv(N16 / "quotes_2026-11-16.csv", dtype={"id": str})
q["r"] = q["y_close"] / q["y_open"] - 1
f = pd.read_csv(N16 / "features_2026-11-16.csv", dtype={"sid": str})
x = f[["sid", "beta_mkt_250", "s", "yhat"]].merge(q[["id", "r"]], left_on="sid", right_on="id").set_index("sid")
m16 = x.r.mean()
files = {"submitted (default)": x.yhat.astype(int)}
tm = pd.read_csv(TEAMMATE, encoding="utf-8-sig", dtype={"id": str}).set_index("id")
files["teammate"] = tm.iloc[:, 0].astype(int).reindex(x.index)
raw16 = {}
for n in ["ridge_r_xs", "ridge_r_all", "ridge_r_all_hi", "lgbm_r_bag"]:
    p = OUT / f"nov16_{n}.csv"
    if p.exists():
        d = pd.read_csv(p, dtype={"sid": str}).set_index("sid")
        raw16[n] = d.s.reindex(x.index)
        files[n + " | sign"] = (raw16[n] > 0).astype(int)
rk = x.s.rank(ascending=False, method="first")
for n in raw16:
    files[f"default rank + {n} count"] = (rk <= files[n + " | sign"].sum()).astype(int)
files["all 0"] = pd.Series(0, index=x.index)
P(f"A. Nov 16: m = {1e4*m16:+.0f} bps (Yahoo open/close, {len(x)} stocks)")
rows = {}
for k, y in files.items():
    sc = ((2 * y - 1) * x.r).mean(); fr = y.mean()
    rows[k] = {"ones": int(y.sum()), "score_bps": 1e4 * sc, "market_part": 1e4 * m16 * (2 * fr - 1),
               "picking": 1e4 * (sc - m16 * (2 * fr - 1)), "agree_teammate": (y == files["teammate"]).mean()}
P(pd.DataFrame(rows).T.round(2).to_string())
for n, s in raw16.items():
    P(f"  {n}: mean prediction {1e4*s.mean():+.1f} bps, sd across stocks {1e4*s.std():.1f} bps, rank IC with r {s.rank().corr(x.r.rank()):+.2f}")

data = paths.data_dir(); info = load_info(data)
df, feats = build_panel("features", data, info["Top100@Y"], pred_dates=[pd.Timestamp("2026-11-16")], fresh_us=True)
day = daily_market(df, info["Top50@Y"])
tr, te = day[day.index < "2026-11-16"], day[day.index == "2026-11-16"]
for cls in (MarketRidge, MarketUsRev, MarketUsRevGated90):
    P(f"  market model {cls.name}: m_hat for Nov 16 = {1e4*float(cls().fit(tr).predict(te).iloc[0]):+.1f} bps")
P("  US inputs that morning: " + ", ".join(f"{c} {te[c].iloc[0]:+.4f}" for c in ["us_ndx_r1", "us_spx_r1", "us_vix_chg", "mkt_cc_1", "twii_r1", "kospi_r1"]))

# ---------------- (b) remaining 28 sessions ----------------
S = pd.read_csv(OUT / "daily.csv", index_col=0, parse_dates=True)
bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
bt = bt[bt.month <= "2026-10"].sort_values(["date", "sid"]).reset_index(drop=True)
m = bt.groupby("date")["r"].mean()
months = pd.period_range("2022-01", "2026-10", freq="M")
mh = walk_forward_market(day, MarketUsRevGated90, months)
mr = walk_forward_market(day, MarketRidge, months).reindex(m.index)
g90 = decide(bt, bt.s, mh, "gated", "r_res")
S["g90 (both legs)"] = pd.Series((2 * g90 - 1) * bt.r.to_numpy()).groupby(bt.date.values).mean().to_numpy()
S["all-in on MarketRidge sign"] = (np.sign(mr) * m).to_numpy()
rng = np.random.default_rng(1)
S["all-in coin flip"] = (rng.choice([-1, 1], len(m)) * m).to_numpy()
keep = [c for c in ["default", "cap (no gate)", "g90 (both legs)", "H3 ev+ridge (lgbm_res_bag)", "ridge_r_all | sign",
                    "H1 default rank + ridge_r_all count", "lgbm_r_bag | sign", "H2 default rank + lgbm_r count",
                    "all-in on MarketRidge sign", "all 0", "all-in coin flip"] if c in S]
W = S[keep].rolling(28).sum().dropna()
P(f"\nB. Totals over 28 sessions, all {len(W)} contiguous windows 2022-01..2026-10 (score units x 1e4 = bps)")
th = [0, 200, 400, 600, 867, 1000]
t = pd.DataFrame({"mean": W.mean() * 1e4, "sd": W.std() * 1e4, "5%": W.quantile(.05) * 1e4, "95%": W.quantile(.95) * 1e4,
                  **{f"P(>{k})": (W * 1e4 > k).mean() for k in th}})
P(t.round(3).to_string())
P("  867 = what we need to end level with a rival who is 467 bps ahead today (+415 vs -52) and then earns the default's mean (400).")

P("\nC. P(our 28-session total beats a rival's by more than a gap); rival = a file with the default's distribution on an")
P("   independent window (an equally skilled neutral team; independence overstates how far two neutral teams drift apart)")
idx = rng.integers(0, len(W), 200000); jdx = rng.integers(0, len(W), 200000)
rows = {}
for k in keep:
    d = (W[k].to_numpy()[idx] - W["default"].to_numpy()[jdx]) * 1e4
    rows[k] = {f"gap {g}": (d > g).mean() for g in [0, 100, 250, 467]}
P(pd.DataFrame(rows).T.round(3).to_string())

P("\nD. Field simulation (ASSUMED field, see memo): 58 rivals over the same 28 days; rank of our file by total.")
lb = pd.read_csv(paths.OUTPUTS / "leaderboard" / "teams.csv", encoding="utf-8-sig")
lb = lb[lb.days >= 8]
betas = lb.market_beta.to_numpy()
gaps = (lb.avg_normal - lb.ours_normal).to_numpy()          # rival minus us on the same calm days
A0 = float(S["cap (no gate)"].mean())                        # rivals' stock picking is centred on ours (backtest level)
alphas = A0 + gaps - gaps.mean()
P(f"   calibration from {len(lb)} practice teams with 8+ days: market_beta mean {betas.mean():+.2f}, sd {betas.std():.2f}; "
  f"calm-day average minus ours on the same days {1e4*gaps.mean():+.1f} bps (sd across teams {1e4*gaps.std():.0f}, mostly sampling noise); "
  f"rival picking skill set to ours ({1e4*A0:.1f} bps/day) + half of each team's deviation")
Sv, mv = S[keep].to_numpy(), m.to_numpy()
def field(start_scores, n_sim=3000, n_riv=58, p_flip=0.3, shrink=0.5, eps_sd=0.0035, head=None):
    """rank stats of each of our strategies. Rival i: a_i + b_it * m_t + noise. 70%: constant b_i drawn from the practice
    betas; 30%: daily all-in-ish flippers (b = +-L, L in {0.3, 0.6, 1}, right 52% of days). a_i = practice calm-day averages
    shrunk toward their mean by `shrink`. head: rivals' Nov 16 scores already banked (array or None)."""
    out = {k: [] for k in keep}
    for _ in range(n_sim):
        s0 = rng.integers(0, len(mv) - 28)
        mm = mv[s0:s0 + 28]
        a = alphas.mean() + shrink * (rng.choice(alphas, n_riv) - alphas.mean())
        b = np.tile(rng.choice(betas, n_riv)[:, None], (1, 28))
        flip = rng.random(n_riv) < p_flip
        L = rng.choice([0.3, 0.6, 1.0], n_riv)[:, None]
        right = rng.random((n_riv, 28)) < 0.52
        bf = L * np.where(right, np.sign(mm)[None, :], -np.sign(mm)[None, :])
        b = np.where(flip[:, None], bf, b)
        a_eff = np.where(flip, a * (1 - L[:, 0]), a)                 # an all-in file has no stock picking
        tot = (a_eff[:, None] + b * mm[None, :] + eps_sd * rng.standard_normal((n_riv, 28)) * np.where(flip, 1 - L[:, 0], 1)[:, None]).sum(1)
        if head is not None:
            tot = tot + head(n_riv, flip, L[:, 0], b[:, 0])
        ours = Sv[s0:s0 + 28].sum(0) + start_scores
        for j, k in enumerate(keep):
            out[k].append(1 + (tot > ours[j]).sum())
    r = {k: np.array(v) for k, v in out.items()}
    return pd.DataFrame({"mean rank": {k: v.mean() for k, v in r.items()}, "P(top 3)": {k: (v <= 3).mean() for k, v in r.items()},
                         "P(top 10)": {k: (v <= 10).mean() for k, v in r.items()}, "P(top half)": {k: (v <= 30).mean() for k, v in r.items()},
                         "P(bottom 10)": {k: (v > 49).mean() for k, v in r.items()}})
P("\n   D1. fresh start (no Nov 16), 28 sessions:")
P(field(0.0).round(3).to_string())
def head16(n, flip, L, b0):
    # Nov 16 banked: constant-beta teams a + b*m16 + noise; flippers +-L*458 (coin flip); 10% of all rivals missed the day (= all 0s, +458)
    h = np.where(flip, L * rng.choice([-1, 1], n) * (-m16), alphas.mean() + b0 * m16 + 0.0035 * rng.standard_normal(n))
    return np.where(rng.random(n) < 0.10, -m16, h)
P("\n   D2. with Nov 16 banked (we are at -52 bps; rivals as assumed), then 28 sessions:")
P(field(-0.0052, head=head16).round(3).to_string())
(OUT / "results_nov16_tournament.txt").write_text(buf.getvalue(), encoding="utf-8")
