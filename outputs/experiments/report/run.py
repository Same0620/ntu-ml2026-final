"""Fit configurations and store their predictions (cache/preds/<mode>/<name>[_part].pkl).

    python run.py wf     lgbm_bag --months 2022-01 2023-12     # monthly walk-forward, part of the period
    python run.py static ridge_res lgbm_bag                    # one fit per stage, then predict the whole stage
    python run.py daily  lgbm_bag --days 0 10                  # stage 2, refitted every morning (sessions 0..9)
"""
import argparse
import json
import time

import pandas as pd

from common import CACHE, KEEP, STAGE1, STAGE2, WF_MONTHS, panel
from models import PANEL, factories

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["wf", "static", "daily"])
ap.add_argument("names", nargs="+")
ap.add_argument("--months", nargs=2, default=[str(WF_MONTHS[0]), str(WF_MONTHS[-1])])
ap.add_argument("--days", nargs=2, type=int, default=[0, 99])
a = ap.parse_args()
out = CACHE / "preds" / a.mode
out.mkdir(parents=True, exist_ok=True)
day = panel()[3]
fac = factories(day)
panels = {}
for name in a.names:
    kind = PANEL.get(name, "features")
    if kind not in panels:
        panels[kind] = panel(kind)
    df, feats, sids, _ = panels[kind]
    known = df[df["sid"].isin(sids) & df["r"].notna()]
    parts, log = [], []

    def go(cut, lo, hi, tag):
        m, t0 = fac[name](), time.time()
        train = df[df["date"] < cut]
        m.fit(train, feats)
        t1 = time.time()
        te = known[(known["date"] >= lo) & (known["date"] <= hi)]
        parts.append(te[KEEP].assign(s=m.predict(te, feats), month=tag))
        log.append(dict(name=name, tag=tag, rows=len(train), fit_s=t1 - t0, pred_s=time.time() - t1))

    if a.mode == "wf":
        months, suffix = pd.period_range(*a.months, freq="M"), f"_{a.months[0]}_{a.months[1]}"
        for mo in months:
            go(mo.start_time, mo.start_time, mo.end_time, str(mo))
    elif a.mode == "static":
        suffix = ""
        for tag, (lo, hi) in (("stage1", STAGE1), ("stage2", STAGE2)):
            go(pd.Timestamp(lo), pd.Timestamp(lo), pd.Timestamp(hi), tag)
    else:
        days = sorted(known.loc[known["date"].between(*STAGE2), "date"].unique())[slice(*a.days)]
        suffix = f"_{a.days[0]:02d}"
        for d in days:
            go(d, d, d, "stage2")
    pd.concat(parts, ignore_index=True).to_pickle(out / f"{name}{suffix}.pkl")
    json.dump(log, open(out / f"{name}{suffix}.json", "w"))
    print(f"{a.mode} {name}{suffix}: {len(log)} fits, {sum(x['fit_s'] for x in log):.0f}s", flush=True)
