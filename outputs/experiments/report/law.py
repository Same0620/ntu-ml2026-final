"""Post hoc: stock picking = sqrt(2 / pi) x IC x dispersion?  (IC: Pearson, score vs return within the day; dispersion: sd of returns within the day)"""
import numpy as np
import pandas as pd

from common import CACHE, HERE, daily

rows = []
for n in ("ridge_res", "ridge_raw", "lgbm_bag", "lgbm_recent", "lgbm_on_ridge", "lgbm_raw", "mlp_mse", "mlp_soft", "attn_mse", "attn_soft"):
    p = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob(f"{n}_20??-??_20??-??.pkl"))]).reset_index(drop=True)
    b = p.groupby("date")
    sd, ic = 1e4 * b["r"].std(), b.apply(lambda x: x["s"].corr(x["r"]))
    rows.append(dict(model=n, picking=daily(p, parts=True)["picking"].mean(), ic=ic.mean(), dispersion=sd.mean(), predicted=np.sqrt(2 / np.pi) * ic.mean() * sd.mean()))
t = pd.DataFrame(rows)
t.to_csv(HERE / "tables/law.csv", index=False)
print(t.round(3).to_string(index=False), "\nmean |error|", round((t.picking - t.predicted).abs().mean(), 2), "bps; corr", round(t.picking.corr(t.predicted), 3))
