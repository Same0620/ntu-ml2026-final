"""If we knew today's opening price before submitting (what pre-open trial matching previews),
how much would it tell us about open -> close? Gap = open_t / close_{t-1} - 1 (adjusted)."""
import sys
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.data import load_info
info = load_info(paths.LIVE)
top50 = [str(x) for x in info["Top50@Y"]]
O, C = {}, {}
for s in top50:
    f = pd.read_csv(paths.LIVE / "market" / f"{s}.csv", parse_dates=["date"]).set_index("date")
    C[s], O[s] = f.iloc[:, 0], f.iloc[:, 1]
O, C = pd.DataFrame(O), pd.DataFrame(C)
R = C / O - 1
G = O / C.shift() - 1
R, G = R.loc["2020-02-01":], G.loc["2020-02-01":]
m, g = R.mean(1), G.mean(1)
def nwt(x, lag=5):
    x = pd.Series(x).dropna().to_numpy(); n = len(x); e = x - x.mean()
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    return x.mean() / np.sqrt(v / n)
print(f"Nov 12: market gap at the open {g['2026-11-12']:+.2%}, open->close {m['2026-11-12']:+.2%}; "
      f"stocks opening up {(G.loc['2026-11-12'] > 0).sum()}, down {(G.loc['2026-11-12'] < 0).sum()}")
print(f"Nov 6:  market gap {g['2026-11-06']:+.2%}, open->close {m['2026-11-06']:+.2%}")
print("\nMARKET: does the day's opening gap predict the day's open->close?")
for lo, hi in ((2020, 2022), (2023, 2024), (2025, 2026)):
    k = (m.index.year >= lo) & (m.index.year <= hi)
    print(f"  {lo}-{hi}: corr(gap, open->close) {np.corrcoef(g[k], m[k])[0, 1]:+.2f}  ({k.sum()} days)")
q = pd.qcut(g, 10, labels=False)
print("  by gap decile (all years): mean gap / mean open->close / share of days market fell")
for d in range(10):
    k = q == d
    print(f"    {d}: gap {g[k].mean():+.2%}  open->close {m[k].mean():+.2%}  fell {(m[k] < 0).mean():.0%}")
# simple market-bet rule from the gap, threshold fixed on 2020-2023, tested 2024-2026
for sign, name in ((-1, "fade the gap"), (1, "follow the gap")):
    tr = g.index.year <= 2023
    best = None
    for thr in np.quantile(g[tr].abs(), [0.7, 0.8, 0.9, 0.95]):
        bet = np.where(g.abs() >= thr, sign * np.sign(g), 0)
        sc = pd.Series(bet * m.to_numpy(), index=g.index)
        if best is None or sc[tr].mean() > best[1]:
            best = (thr, sc[tr].mean(), sc[~tr].mean(), (bet[~tr] != 0).sum())
    print(f"  {name}: |gap| >= {best[0]:.2%} (chosen on 2020-23): market-bet bps/day 2020-23 {1e4 * best[1]:+.1f}, "
          f"2024-26 {1e4 * best[2]:+.1f} on {best[3]} bet days")
print("\nSTOCKS: does each stock's own gap (vs the day's average gap) rank its open->close?")
Gr = G.sub(g, axis=0)
ic = pd.Series({d: pd.Series(Gr.loc[d]).corr(pd.Series(R.loc[d] - m[d]), method="spearman") for d in R.index}).dropna()
for lo, hi in ((2020, 2022), (2023, 2024), (2025, 2026)):
    k = (ic.index.year >= lo) & (ic.index.year <= hi)
    print(f"  {lo}-{hi}: daily IC of own gap {ic[k].mean():+.3f} (NW t {nwt(ic[k]):+.1f})")
# a pure gap-fade file: 1s on the 25 stocks with the lowest relative gap
sc = []
for d in R.index:
    gg = Gr.loc[d].dropna(); rr = R.loc[d, gg.index]
    if len(gg) < 40: continue
    y = (gg.rank() <= len(gg) / 2).astype(int)
    sc.append(((2 * y - 1) * rr).mean())
sc = pd.Series(sc)
print(f"  file with 1s on the half that opened weakest (vs market): {1e4 * sc.mean():+.1f} bps/day over {len(sc)} days")
