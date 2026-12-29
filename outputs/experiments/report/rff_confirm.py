"""The one confirmation of `rff` (PLAN.md, amendment 4): monthly refits, 2025-01 .. 2026-10, against ridge_res; t >= 2.33 needed."""
import pandas as pd

from common import CACHE, HERE, daily, nw_t
from src.core.evaluation import daily_ic

cat = lambda fs: pd.concat([pd.read_pickle(f) for f in sorted(fs)]).sort_values(["date", "sid"]).reset_index(drop=True)
p = cat((CACHE / "preds/confirm").glob("rff_20*.pkl"))
d, rows = daily(p), []
print(f"rff {len(d)} days: {d.mean():.2f} (t {nw_t(d):.1f}), IC {daily_ic(p):.3f}, sd {d.std():.1f}")
for n in ("ridge_res", "lgbm_bag"):
    b = cat((CACHE / "preds/wf").glob(f"{n}_20??-??_20??-??.pkl"))
    b = b[b["date"].isin(d.index)].reset_index(drop=True)
    assert len(b) == len(p)
    x = d - daily(b)
    rows.append(dict(against=n, rff=d.mean(), other=daily(b).mean(), diff=x.mean(), t=nw_t(x), ic=daily_ic(p), ic_other=daily_ic(b)))
    print(f"minus {n} ({daily(b).mean():.2f}, IC {daily_ic(b):.3f}): {x.mean():+.2f} (t {nw_t(x):.2f})", x.groupby(x.index.year).mean().round(2).to_dict())
pd.DataFrame(rows).to_csv(HERE / "tables/rff_confirm.csv", index=False)
