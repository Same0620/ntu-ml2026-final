"""Model scores + today's opening gap (upper bound for pre-open trial-matching prices)."""
import sys
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.decisions import decide
from residual_check import nw_t
O, C = {}, {}
for f in (paths.LIVE / "market").glob("*.csv"):
    t = pd.read_csv(f, parse_dates=["date"]).set_index("date")
    C[f.stem], O[f.stem] = t.iloc[:, 0], t.iloc[:, 1]
O, C = pd.DataFrame(O), pd.DataFrame(C)
G = (O / C.shift() - 1).stack().rename("gap")
G.index.names = ["date", "sid"]
for meth in ("lgbm_res_bag", "mlp_res"):
    p = pd.read_pickle(paths.OUTPUTS / "backtests" / "fresh_us" / f"{meth}.pkl").copy()
    p["sid"] = p["sid"].astype(str)
    p = p.join(G, on=["date", "sid"]).dropna(subset=["gap", "s"]).reset_index(drop=True)
    p["rgap"] = p["gap"] - p.groupby("date")["gap"].transform("mean")
    z = lambda x: (x.rank() - x.rank().mean()) / x.rank().std()
    p["zs"] = p.groupby("date")["s"].transform(z)
    p["zg"] = p.groupby("date")["rgap"].transform(lambda x: -z(x))   # weak open -> higher
    corr = p.groupby("date").apply(lambda d: d["zs"].corr(d["zg"])).mean()
    def run(sc):
        y = decide(p, sc, None, "beta_neutral", "r_res")
        return ((2 * y - 1) * p["r"]).groupby(p["date"]).mean()
    tr = p["date"] < "2024-01-01"
    base = run(p["zs"])
    grid = {}
    for w in (0.25, 0.5, 0.75, 1.0, 1.5):
        grid[w] = run(p["zs"] + w * p["zg"])
    wbest = max(grid, key=lambda w: grid[w][grid[w].index < "2024-01-01"].mean())
    comb, gap_only = grid[wbest], run(p["zg"])
    te = base.index >= "2024-01-01"
    d = (comb - base)[te]
    print(f"{meth}: {p['date'].nunique()} days, corr(model rank, gap signal) {corr:+.2f}; weight chosen on 2022-23: {wbest}")
    print(f"   2024-01..2026-10 (test), bps/day: model {1e4 * base[te].mean():+.1f}, gap alone {1e4 * gap_only[te].mean():+.1f}, "
          f"model + gap {1e4 * comb[te].mean():+.1f}  (gain {1e4 * d.mean():+.1f}, NW t {nw_t(d.to_numpy()):+.1f})")
    print("   gain by year:", {y: round(1e4 * (comb - base)[base.index.year == y].mean(), 1) for y in sorted(set(base.index.year))})
    if meth != "lgbm_res_bag":
        continue
    te_rows = p["date"] >= "2024-01-01"
    q = p[te_rows]
    ic = lambda col: q.groupby("date").apply(lambda d: d[col].corr(d["r"], method="spearman")).mean()
    q = q.assign(c05=q["zs"] + 0.5 * q["zg"], c025=q["zs"] + 0.25 * q["zg"], c1=q["zs"] + q["zg"])
    print(f"   test IC vs open->close: model {ic('zs'):+.4f}, gap {ic('zg'):+.4f}, model+0.25 gap {ic('c025'):+.4f}, +0.5 {ic('c05'):+.4f}, +1 {ic('c1'):+.4f}")
    print("   test bps by weight:", {w: round(1e4 * (grid[w][te].mean()), 1) for w in grid})
    # which stocks carry the gap effect: split by size of |r| (small vs large movers) via beta/vol proxy
    big = q["r"].abs() > q.groupby("date")["r"].transform(lambda x: x.abs().median())
    for name, k in (("large moves", big), ("small moves", ~big)):
        sub = q[k]
        print(f"   {name}: IC model {sub.groupby('date').apply(lambda d: d['zs'].corr(d['r'], method='spearman')).mean():+.3f}, "
              f"gap {sub.groupby('date').apply(lambda d: d['zg'].corr(d['r'], method='spearman')).mean():+.3f}")
