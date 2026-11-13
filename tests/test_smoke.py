"""Smoke tests to run before a Phase 2 morning (or after any change):

    python tests/test_smoke.py          (or: python -m pytest tests)

1. No lookahead: features for day T built from data that ends the day before T are
   identical to the features for T built from the full data.
2. The Phase 2 pipeline (panel -> method -> 0/1 -> file in the template's format) works
   for the day after the data ends; everything is written to a temp folder.
3. Every method and miner folder imports.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.core import paths, registry  # noqa: E402
from src.core.data import load_info  # noqa: E402


def _truncated_copy(cut, dest):
    """data/live with every row dated on or after `cut` removed."""
    for sub in ("market", "global"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(paths.LIVE / "info.json", dest / "info.json")
    for f in (paths.LIVE / "market").glob("*.csv"):
        d = pd.read_csv(f, encoding="utf-8")
        d[d["date"] < cut].to_csv(dest / "market" / f.name, index=False, encoding="utf-8")
    g = pd.read_csv(paths.LIVE / "global" / "global_data.csv")
    g[g["date"] < cut].to_csv(dest / "global" / "global_data.csv", index=False)
    u = pd.read_csv(paths.LIVE / "global" / "us_daily.csv")
    u[u["us_date"] < cut].to_csv(dest / "global" / "us_daily.csv", index=False)


def test_no_lookahead(cut="2026-09-03"):
    from src.core.features import build_dataset, feature_columns
    info = load_info(paths.LIVE)
    t = pd.Timestamp(cut)
    full = build_dataset(paths.LIVE, info["Top100@Y"], fresh_us=True)
    with tempfile.TemporaryDirectory() as tmp:
        _truncated_copy(cut, Path(tmp))
        part = build_dataset(tmp, info["Top100@Y"], pred_dates=[t], fresh_us=True)
    feats = feature_columns(full)
    a = full[full["date"] == t].set_index("sid")[feats].sort_index()
    b = part[part["date"] == t].set_index("sid")[feats].sort_index()
    assert len(a) == len(b) > 90, (len(a), len(b))
    diff = (a - b).abs().max()
    bad = diff[diff > 1e-9]
    assert bad.empty, f"features of {cut} change when later data is removed: {bad.to_dict()}"


def test_phase2_pipeline(method="lgbm_res"):
    from src.core.decisions import decide
    from src.core.market import MARKET_MODELS, daily_market
    from src.core.panels import build_panel
    from src.core.submission import read_template, validate, write_like_template
    info = load_info(paths.LIVE)
    sids = info["Top50@Y"]
    last = pd.Timestamp(pd.read_csv(paths.LIVE / "market" / "2330.csv", usecols=[0]).iloc[-1, 0])
    date = last + pd.offsets.BDay(1)
    m = registry.get(method)
    df, feats = build_panel(m.inputs, paths.LIVE, info["Top100@Y"], pred_dates=[date], fresh_us=True)
    train, test = df[df["date"] < date], df[(df["date"] == date) & df["sid"].isin(sids)].copy()
    assert len(test) == 50
    test["s"] = m.fit(train, feats).predict(test, feats)
    day = daily_market(df, sids)
    mh = MARKET_MODELS[m.market]().fit(day[day.index < date]).predict(day[day.index == date])
    test["yhat"] = decide(test, test["s"], mh, m.rule, m.target)
    assert set(np.unique(test["yhat"])) <= {0, 1}
    with tempfile.TemporaryDirectory() as tmp:
        tpl_path = Path(tmp) / "sample_submission.csv"
        lines = ["id," + date.strftime("%Y-%m-%d")] + [f"{s},0" for s in sids]
        tpl_path.write_bytes(b"\xef\xbb\xbf" + ("\r\n".join(lines) + "\r\n").encode())
        tpl, nl, bom = read_template(tpl_path)
        col = tpl.columns[1]
        out = write_like_template(tpl, {(s, col): y for s, y in zip(test["sid"], test["yhat"])},
                                  Path(tmp) / "out.csv", nl, bom)
        shape, _ = validate(out, tpl_path)
        assert shape == (50, 2)


def test_everything_imports():
    names = registry.names()
    assert "lgbm_res_bag" in names and "lgbm_res" in names, names
    assert not registry._failed, f"method folders failed to import: {registry._failed}"
    miners = registry.miner_names()
    assert "hand" in miners, miners
    for n in names:
        registry.get(n)
    for n in miners:
        registry.get_miner(n)


if __name__ == "__main__":
    failed = 0
    for name, fn in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # report every test, then exit non-zero
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
