"""The walk-forward ran on panels built before the last download: check that no row before the contest changed."""
import numpy as np, pandas as pd
from common import CACHE, STAGE1, STAGE2
for kind in ("features", "factors_report"):
    a, fa, _, _ = pd.read_pickle(CACHE / f"panel_{kind}.pkl"); b, fb, sids, day = pd.read_pickle(CACHE / f"panel_{kind}_final.pkl")
    assert fa == fb
    a, b = (x[x.date < "2026-11-01"].reset_index(drop=True) for x in (a, b))
    assert len(a) == len(b) and (a.date.values == b.date.values).all() and (a.sid.values == b.sid.values).all()
    bad = {c: int((~np.isclose(a[c].astype(float), b[c].astype(float), rtol=1e-6, atol=1e-9, equal_nan=True)).sum()) for c in fa + ["r"]}
    bad = {c: n for c, n in bad.items() if n}
    print(kind, len(a), "rows before Nov 2026; columns with changed values:", bad or "none")
    if kind == "features":
        d = day["m"].dropna()
        for n, (lo, hi) in (("stage 1", STAGE1), ("stage 2", STAGE2)): 
            x = d.loc[lo:hi]; print(n, len(x), "sessions", x.index[0].date(), x.index[-1].date(), f"mean {1e4*x.mean():.1f} sd {1e4*x.std():.1f} bps")
        k = b0 = None
