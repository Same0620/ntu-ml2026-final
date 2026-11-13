"""Read a competition template and write predictions in exactly its format (BOM, line endings, order)."""
import datetime as dt
import os
from pathlib import Path

import pandas as pd


def read_template(path):
    raw = open(path, "rb").read()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    bom = raw.startswith(b"\xef\xbb\xbf")
    tpl = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    return tpl, newline, bom


def write_like_template(tpl, preds, path, newline, bom):
    """preds: {(stock_id, 'YYYY-MM-DD'): 0/1} for every cell of the template.
    Writes atomically (temp file + rename). If the target is locked (e.g. open in Excel),
    writes <name>_<HHMMSS>.csv instead and says so. Returns the path written."""
    lines = [",".join(tpl.columns)]
    for sid in tpl["id"]:
        lines.append(",".join([sid] + [str(int(preds[(sid, d)])) for d in tpl.columns[1:]]))
    data = (b"\xef\xbb\xbf" if bom else b"") + (newline.join(lines) + newline).encode("utf-8")
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    try:
        os.replace(tmp, path)
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{dt.datetime.now():%H%M%S}{path.suffix}")
        os.replace(tmp, alt)
        print(f"WARNING: {path.name} is locked (open in another program?); wrote {alt.name} instead")
        path = alt
    return path


def validate(out_path, tpl_path):
    """Same checks the competition site runs: header, ids and order, shape, 0/1 values."""
    a = pd.read_csv(out_path, dtype=str, encoding="utf-8-sig")
    b = pd.read_csv(tpl_path, dtype=str, encoding="utf-8-sig")
    assert list(a.columns) == list(b.columns), "header differs from template"
    assert list(a["id"]) == list(b["id"]), "stock ids/order differ from template"
    assert a.shape == b.shape, f"shape {a.shape} != {b.shape}"
    vals = a.iloc[:, 1:].to_numpy().ravel()
    assert set(vals) <= {"0", "1"}, "non 0/1 values present"
    assert open(out_path, "rb").read()[:3] == open(tpl_path, "rb").read()[:3], "BOM differs"
    return a.shape, (vals == "1").mean()
