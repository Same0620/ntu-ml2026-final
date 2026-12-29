"""Build the panels once and store them, so every experiment process loads the same rows quickly."""
import os
import sys
import time

from common import CACHE, ROOT  # noqa: F401
from src.core import paths
from src.core.data import load_info
from src.core.market import daily_market
from src.core.panels import build_panel
import pandas as pd

CACHE.mkdir(exist_ok=True)
data = paths.data_dir()
info = load_info(data)
for kind in sys.argv[1:] or ["features", "factors_report"]:
    t0 = time.time()
    df, feats = build_panel(kind.split("_")[0], data, info["Top100@Y"], fresh_us=True,
                            vintage=kind.split("_", 1)[1] if "_" in kind else "live")
    day = daily_market(df, info["Top50@Y"]) if kind == "features" else None
    pd.to_pickle((df, feats, info["Top50@Y"], day), CACHE / f"panel_{kind}{os.environ.get('REPORT_PANEL', '')}.pkl")
    print(kind, df.shape, len(feats), "inputs", df["date"].min().date(), "..",
          df.dropna(subset=["r"])["date"].max().date(), f"{time.time() - t0:.0f}s", flush=True)
