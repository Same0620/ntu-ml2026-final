"""How lucky was the quick baseline?  Five pairs of seeds, 2022-2024 (control added in amendment 4)."""
import numpy as np
import pandas as pd

from common import CACHE, daily, nw_t

E = CACHE / "preds/explore"
B = {n: pd.read_pickle(E / f"{n}.pkl").sort_values(["date", "sid"]).reset_index(drop=True) for n in ("base", "base_23", "base_45", "base_67", "base_89") if (E / f"{n}.pkl").exists()}
D = {n: daily(p) for n, p in B.items()}
m = {n: round(d.mean(), 2) for n, d in D.items()}
print("quick baseline by seed pair:", m, "mean", round(np.mean(list(m.values())), 2), "sd", round(np.std(list(m.values()), ddof=1), 2))
C = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob("lgbm_bag_20??-??_20??-??.pkl"))])
c = daily(C[C["date"].between("2022-01-01", "2024-12-31")].reset_index(drop=True))
avg = B["base"].assign(s=sum(p["s"] for p in B.values()) / len(B))
print(f"average of these {2 * len(B)} seeds, quarterly: {daily(avg).mean():.2f}; lgbm_bag (5 seeds, monthly): {c.mean():.2f}")
ref = sum(D.values()) / len(D)                       # expected score of a two-seed baseline
for n in ("kalman", "ranks_lgbm", "windows", "stumps", "pairs", "extra8", "clfw", "clfw_extra8", "extra_trees", "linear_tree", "select40", "similar"):
    if (E / f"{n}.pkl").exists():
        d = daily(pd.read_pickle(E / f"{n}.pkl"))
        print(f"{n:12s} vs seeds 0-1 {(d - D['base']).mean():+.2f} (t {nw_t(d - D['base']):.1f}); vs the average pair {(d - ref).mean():+.2f} (t {nw_t(d - ref):.1f})")
