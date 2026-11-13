"""Does training on more stocks improve predictions for the 50 scored ones?

Monthly walk-forward of one method (default lgbm_res_bag), predicting the 50 scored stocks,
trained (a) on those 50 only and (b) on all 100 (the usual setup). Scored with the method's
own decision rule, 2022-01..2023-12 by default (the report's test window, 2024+, is not used).

Decision rule, fixed before the run (Nov 12):
  breadth helps     paired daily IC difference (100 - 50) has NW t >= 2 and the bps difference > 0
                    -> expanding the training universe is worth building
  no help           IC difference t < 1 and |bps difference| < 0.5
  unclear           anything else

    python scripts/breadth_test.py
    python scripts/breadth_test.py --wide     # 100 + the wider universe (scripts/build_wide.py) vs 100

--wide (decided Nov 12, before the wider data existed): arms train100 (as above) and
train_wide = our 100 + ~500 more stocks (data/wide/, universe in outputs/experiments/wide/
universe.csv; their rows only on liquid days, see features.build_wide_dataset), same method
settings, same months, same decision rule with "100 - 50" read as "wide - 100".
Output: outputs/experiments/breadth/result.json (result_wide.json), preds_<arm>.pkl
"""
import _setup  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import paths, registry
from src.core.data import has_us_daily, load_info
from src.core.decisions import decide
from src.core.evaluation import walk_forward
from src.core.panels import build_panel

sys.path.insert(0, str(Path(__file__).parent))
from residual_check import nw_t  # noqa: E402

OUT = paths.OUTPUTS / "experiments" / "breadth"


def daily(p, method):
    m = registry.get(method)
    yhat = decide(p, p["s"], None, m.rule, m.target)
    score = ((2 * yhat - 1) * p["r"]).groupby(p["date"]).mean()
    ic = p.groupby("date").apply(lambda d: d["s"].corr(d["r"], method="spearman"))
    return score, ic


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="lgbm_res_bag")
    ap.add_argument("--start", default="2022-01")
    ap.add_argument("--through", default="2023-12")
    ap.add_argument("--wide", action="store_true")
    a = ap.parse_args()
    data = paths.data_dir()
    info = load_info(data)
    top50, all100 = info["Top50@Y"], info["Top100@Y"]
    t0 = time.time()
    df, feats = build_panel("features", data, all100, fresh_us=has_us_daily(data))
    months = pd.period_range(a.start, a.through, freq="M")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.wide:
        from src.core.features import build_wide_dataset
        from src.data_sources.wide import WIDE
        extra = [str(x) for x in pd.read_csv(paths.OUTPUTS / "experiments" / "wide" / "universe.csv", dtype=str)["sid"]
                 if (WIDE / "market" / f"{x}.csv").exists()]
        wdf = build_wide_dataset(data, all100, WIDE, extra, fresh_us=has_us_daily(data))
        wdf[feats] = wdf[feats].astype("float32")
        print(f"wide panel {wdf.shape}, {wdf['sid'].nunique()} stocks ({time.time() - t0:.0f}s)", flush=True)
        arms = {"train100": df, "train_wide": wdf}
        names = ("train100", "train_wide")
    else:
        arms = {"train50": df[df["sid"].isin(top50)], "train100": df}
        names = ("train50", "train100")
    preds, res = {}, {}
    for arm, d in arms.items():
        cached = OUT / f"preds_{arm}.pkl"
        if arm == "train100" and a.wide and cached.exists():     # same as the 50-vs-100 run
            preds[arm] = pd.read_pickle(cached)
            continue
        preds[arm] = walk_forward(a.method, d, feats, top50, months)
        preds[arm].to_pickle(cached)
        print(f"{arm}: {d['sid'].nunique()} training stocks, {len(months)} months ({time.time() - t0:.0f}s)", flush=True)
    s50, ic50 = daily(preds[names[0]], a.method)
    s100, ic100 = daily(preds[names[1]], a.method)
    ds, dic = (s100 - s50).dropna(), (ic100 - ic50).dropna()
    years = sorted(set(ds.index.year))
    res = dict(method=a.method, months=f"{months[0]}..{months[-1]}", arms=list(names),
               bps_small=1e4 * s50.mean(), bps_large=1e4 * s100.mean(),
               ic_small=ic50.mean(), ic_large=ic100.mean(),
               bps_diff=1e4 * ds.mean(), bps_diff_t=nw_t(ds.to_numpy()),
               ic_diff=dic.mean(), ic_diff_t=nw_t(dic.to_numpy()),
               bps_diff_by_year={int(y): 1e4 * ds[ds.index.year == y].mean() for y in years},
               ic_diff_by_year={int(y): dic[dic.index.year == y].mean() for y in years})
    if res["ic_diff_t"] >= 2 and res["bps_diff"] > 0:
        res["verdict"] = "breadth helps"
    elif abs(res["ic_diff_t"]) < 1 and abs(res["bps_diff"]) < 0.5:
        res["verdict"] = "no help"
    else:
        res["verdict"] = "unclear"
    (OUT / ("result_wide.json" if a.wide else "result.json")).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
