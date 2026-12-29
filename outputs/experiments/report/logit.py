"""Approach A as a classifier: logistic regression on the sign, weighted by the size of the move (PLAN.md, amendment 4)."""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import CACHE, KEEP, daily, nw_t, panel
from explore import QUARTERS
from src.core.evaluation import daily_ic
from src.core.method import rank_features, training_target



def run(df, feats, sids, periods):
    rk, out = rank_features(feats), []
    for q in periods:
        tr, te = df[df["date"] < q.start_time], df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        d, y = training_target(tr, "r_res")
        y = np.asarray(y)
        # sklearn minimizes C * sum(w * loss) + |b|^2 / 2; near 0 the logistic loss has curvature 1/4, so ridge's alpha corresponds to C = 4 / alpha
        m = LogisticRegression(C=4 / 3e3, max_iter=500).fit(d[rk].fillna(0), y > 0, sample_weight=np.abs(y) / np.abs(y).mean())
        out.append(te[KEEP].assign(s=m.decision_function(te[rk].fillna(0)), month=str(q)))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    df, feats, sids, _ = panel()
    if sys.argv[1:] == ["confirm"]:
        run(df[df["date"] <= "2026-10-31"], feats, sids, pd.period_range("2025-01", "2026-10", freq="M")).to_pickle(CACHE / "preds/confirm/logit_2025-01.pkl")
        print("done")
    elif sys.argv[1:] == ["contest"]:
        for lo, hi in (("2026-06-01", "2026-09-30"), ("2026-11-16", "2026-12-24")):
            run(df, feats, sids, [SimpleNamespace(start_time=pd.Timestamp(lo), end_time=pd.Timestamp(hi))]).to_pickle(CACHE / f"preds/contest/logit_{lo}.pkl")
    else:
        p, r = run(df[df["date"] < "2025-01-01"], feats, sids, QUARTERS), pd.read_pickle(CACHE / "preds/explore/ridge_q.pkl")
        p.to_pickle(CACHE / "preds/explore/logit.pkl")
        x = daily(p) - daily(r)
        print(f"logit {daily(p).mean():.2f} vs ridge {daily(r).mean():.2f}: {x.mean():+.2f} (t {nw_t(x):.2f}), IC {daily_ic(p):.3f} vs {daily_ic(r):.3f}", x.groupby(x.index.year).mean().round(2).to_dict())
