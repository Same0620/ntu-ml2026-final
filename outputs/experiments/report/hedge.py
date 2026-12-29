"""E8: online learning over experts (Hedge / exponential weights), on finished walk-forward scores. Explore: 2022-2024.
Weights on day t use only the experts' scores up to day t-1."""
import sys
import numpy as np, pandas as pd
from common import CACHE, daily, nw_t
def load(n):
    f = sorted((CACHE / "preds/wf").glob(f"{n}_20??-??_20??-??.pkl"))
    return pd.concat([pd.read_pickle(x) for x in f]).sort_values(["date", "sid"]).reset_index(drop=True)
EXPERTS = ("ridge_res", "lgbm_bag", "mlp_mse", "mlp_soft", "attn_mse", "attn_soft")
P = {n: load(n) for n in EXPERTS}
b = P["lgbm_bag"]; key = b[["date", "sid"]]
z = pd.DataFrame({n: key.merge(p[["date", "sid", "s"]], how="left")["s"] for n, p in P.items()})
z = (z - z.groupby(b["date"]).transform("mean")) / z.groupby(b["date"]).transform("std")
D = pd.DataFrame({n: daily(p) for n, p in P.items()})
T = 250
def mix(eta_scale, decay=1.0):
    eta = eta_scale * np.sqrt(8 * np.log(len(EXPERTS)) / T) / (D.std().mean() * 4)     # Hedge rate for a range of about 4 sd
    past = D.shift(1).fillna(0).rolling(T, min_periods=1).sum()
    w = np.exp(eta * past.sub(past.max(axis=1), axis=0)); return w.div(w.sum(axis=1), axis=0)
lo, hi = ("2022-01-01", "2024-12-31") if sys.argv[1:] != ["confirm"] else ("2025-01-01", "2026-10-31")
R = {"equal weights": pd.DataFrame(1 / len(EXPERTS), D.index, D.columns), "hedge": mix(1), "follow the leader (250 d)": mix(1e3)}
sel = b["date"].between(lo, hi)
ref = daily(b[sel])
for n in EXPERTS:
    x = D[n].loc[lo:hi]; print(f"{n:26s} {x.mean():6.2f} sd {x.std():.1f}  vs lgbm {(x-ref).mean():+.2f} (t {nw_t(x-ref) if n!='lgbm_bag' else 0:.2f})")
for n, w in R.items():
    s = (z.to_numpy() * w.loc[b["date"]].to_numpy()).sum(1)
    x = daily(b.assign(s=s)[sel]); print(f"{n:26s} {x.mean():6.2f} sd {x.std():.1f}  vs lgbm {(x-ref).mean():+.2f} (t {nw_t(x-ref):.2f})  mean weights", w.loc[lo:hi].mean().round(2).to_dict())
for pair in (("lgbm_bag","attn_mse"),("lgbm_bag","attn_soft"),("lgbm_bag","mlp_soft"),("lgbm_bag","mlp_mse"),("lgbm_bag","ridge_res")):
    x = daily(b.assign(s=z[list(pair)].mean(axis=1))[sel]); print(f"half {pair[0]} + half {pair[1]:10s} {x.mean():6.2f} vs lgbm {(x-ref).mean():+.2f} (t {nw_t(x-ref):.2f})")
