"""Dec 10, 2026 file: the model's file, with the Broadcom-chain stocks set by Broadcom's after-hours verdict.

Run from the repo root after ~05:30 Taiwan time (Broadcom reports Dec 9 after the US close):
    python scripts/predict_day.py path/to/sample_submission.csv           # the model's file
    python outputs/experiments/avgo_dec10/overlay.py submissions/phase2/phase2_2026-12-10.csv
Writes submissions/phase2/phase2_2026-12-10_avgo.csv (same format) and prints what changed.

Rule (README.md): AVGO's latest after-hours price vs its Dec 9 close. Not clearly bad (> -3%): the 4 chain
stocks -> 1. Clearly bad (<= -3%): -> 0. Every other stock keeps the model's 0/1.
If the after-hours price can't be read, nothing changes and the script says so.
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

CHAIN = ["2330", "3711", "2345", "2383"]
BAD = -0.03
REPORT_DAY = pd.Timestamp("2026-12-09")


def avgo_after_hours():
    """(Dec 9 close, latest after-hours price, its New York time) from Yahoo 5-minute bars incl. extended hours."""
    u = "https://query1.finance.yahoo.com/v8/finance/chart/AVGO?range=5d&interval=5m&includePrePost=true"
    j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))
    j = j["chart"]["result"][0]
    t = pd.to_datetime(j["timestamp"], unit="s").tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    px = pd.Series(j["indicators"]["quote"][0]["close"], index=t).dropna()
    day = px[px.index.normalize() == REPORT_DAY]
    regular = day[(day.index.time >= pd.Timestamp("09:30").time()) & (day.index.time < pd.Timestamp("16:00").time())]
    post = px[(px.index >= REPORT_DAY + pd.Timedelta(hours=16)) & (px.index < REPORT_DAY + pd.Timedelta(hours=28))]
    if regular.empty or post.empty:
        return None
    return float(regular.iloc[-1]), float(post.iloc[-1]), post.index[-1]


def main():
    src = Path(sys.argv[1])
    raw = open(src, "rb").read()
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    bom = raw[:3] == b"\xef\xbb\xbf"
    body = raw[3:] if bom else raw
    rows = body.decode("utf-8").rstrip("\r\n").split(newline.decode())
    header, data = rows[0], [r.split(",") for r in rows[1:]]
    assert header.split(",")[1] == "2026-12-10", f"not the Dec 10 file: {header}"
    got, why = None, "no after-hours bars yet"
    try:
        got = avgo_after_hours()
    except Exception as e:   # no network, Yahoo change: keep the model's file
        why = str(e)
    if got is None:
        print(f"Could not read AVGO's after-hours price ({why}); no change: use {src.name} as it is.")
        return
    close, last, when = got
    move = last / close - 1
    verdict = "clearly bad" if move <= BAD else "not clearly bad"
    target = "0" if move <= BAD else "1"
    print(f"AVGO Dec 9 close {close:.2f}, after hours {last:.2f} at {when:%H:%M} New York time: {move:+.2%} -> {verdict}; "
          f"chain stocks {CHAIN} -> {target}")
    changed = []
    for r in data:
        if r[0] in CHAIN and r[1] != target:
            changed.append(f"{r[0]} {r[1]}->{target}")
            r[1] = target
    out = src.with_name(src.stem + "_avgo.csv")
    text = newline.decode().join([header] + [",".join(r) for r in data]) + newline.decode()
    open(out, "wb").write((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    n1 = sum(r[1] == "1" for r in data)
    print(f"changed {len(changed)}: {', '.join(changed) or 'none (the model already agreed)'}; ones {n1} of {len(data)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
