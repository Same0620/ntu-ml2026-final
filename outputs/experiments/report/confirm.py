"""The one confirmation look (PLAN.md): 2025-01..2026-10, plus both contest stages -> tables/confirm*.csv"""
import numpy as np, pandas as pd
from statistics import NormalDist
from common import CACHE, HERE, STAGE1, STAGE2, daily, nw_t, panel, swan_days
from src.core.evaluation import daily_ic
def get(folder, pat):
    f = sorted((CACHE / "preds" / folder).glob(pat)); assert f, (folder, pat)
    p = pd.concat([pd.read_pickle(x) for x in f]).sort_values(["date", "sid"]).reset_index(drop=True); assert not p.duplicated(["date", "sid"]).any(); return p
lo, hi = "2025-01-01", "2026-10-31"
cutp = lambda p: p[p["date"].between(lo, hi)].reset_index(drop=True)
W = {n: cutp(get("wf", f"{n}_20??-??_20??-??.pkl")) for n in ("lgbm_bag", "ridge_res")}
W |= {n: get("confirm", f"{n}_20*.pkl") for n in ("peers_us_state", "peers", "regime_state")}
D = {n: daily(p) for n, p in W.items()}; n0 = len(D["lgbm_bag"]); assert all(len(d) == n0 for d in D.values()), {k: len(v) for k, v in D.items()}
tests = [("peers_us_state", "lgbm_bag"), ("peers", "lgbm_bag"), ("regime_state", "ridge_res")]
R = []
for a, b in tests:
    x = D[a] - D[b]; t = nw_t(x); R.append(dict(idea=a, vs=b, bps=D[a].mean(), base=D[b].mean(), diff=x.mean(), t=t, p=1 - NormalDist().cdf(t), sd=D[a].std(), base_sd=D[b].std(), ic=daily_ic(W[a]), base_ic=daily_ic(W[b]), d2025=x.loc["2025"].mean(), d2026=x.loc["2026"].mean()))
t = pd.DataFrame(R).sort_values("p"); ok = True; keep = []
for i, p in enumerate(t["p"]):
    ok = ok and p < .05 / (3 - i); keep.append(ok)
t["confirmed"] = keep; t.to_csv(HERE / "tables/confirm.csv", index=False)
print(f"confirmation {lo}..{hi}, {n0} days\n" + t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
if (CACHE / "preds/contest").exists():
    day = panel()[3]; rows = []
    for st, folder, (a, b) in (("stage1", "stage1", STAGE1), ("stage2", "contest", STAGE2)):
        S = {}
        for f in sorted((CACHE / "preds" / folder).glob("*.pkl")): S[f.stem.rsplit("_", 1)[0]] = pd.read_pickle(f)
        for n in ("lgbm_bag", "ridge_res", "fridge", "mlp_mse", "attn_soft"):
            q = pd.read_pickle(CACHE / f"preds/static/{n}.pkl"); S[n] = q[q["month"] == st].reset_index(drop=True)
        for n, p in S.items():
            x = daily(p, parts=True); d = x["score"]; rows.append(dict(stage=st, model=n, days=len(d), bps=d.mean(), se=d.std() / np.sqrt(len(d)), sd=d.std(), worst=d.min(), pos=100 * (d > 0).mean(), market=x["market"].mean(), picking=x["picking"].mean(), n_up=x["n_up"].mean(), ic=daily_ic(p)))
    s = pd.DataFrame(rows).sort_values(["stage", "bps"], ascending=[True, False]); s.to_csv(HERE / "tables/stages_ideas.csv", index=False); print(s.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
