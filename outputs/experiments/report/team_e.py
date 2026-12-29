"""Approach E (teammate B13902047): linear committee of LinearSVC + Platt scaling and Bayesian ridge, per stock or pooled.

Runs the author's code unchanged and stores its answers for the validation phase, the test phase and a yearly walk-forward.

    python -I -X utf8 team_e.py <folder of the author's package (holds src/, fin_pred_data/, new_data/, sample_submission.csv)> [drop4]

Versions: v1 one model set per stock (3 input groups x 2 learners x 50 stocks), v2 pooled over the 50 stocks with the 3 groups,
v3 pooled with all 25 inputs in one group. Writes cache/team/E_v1.pkl, E_v2.pkl, E_v3.pkl (plan: PLAN.md, amendment 7).
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "cache" / "team"
SRC = Path(sys.argv[1]).resolve()
os.chdir(SRC)                                   # the author's code reads its data through relative paths
sys.path.insert(0, str(SRC / "src"))

import Gemini_data_pipeline as dp1              # noqa: E402
import Gemini_models as m1                      # noqa: E402
import pooled_grouped_data_pipeline as dp2      # noqa: E402
import pooled_grouped_models as m2              # noqa: E402
import pooled_unified_data_pipeline as dp3      # noqa: E402
import pooled_unified_models as m3              # noqa: E402

KW = dict(svc_c=0.5, calib_ratio=0.2, use_r_weight=True)          # the author's settings (Gemini_main.py)
# (label, last training day, first scored day, last scored day): the author's two rounds, then one fold per year
FOLDS = [("val", dp1.TRAIN_END_R1, dp1.VAL_START, dp1.VAL_END), ("test", dp1.TRAIN_END_R2, dp1.TEST_START, dp1.TEST_END)]
FOLDS += [(f"wf{y}", f"{y - 1}-12-31", f"{y}-01-01", f"{y}-12-31" if y < 2026 else "2026-10-31") for y in range(2022, 2027)]


DROP = len(sys.argv) > 2 and sys.argv[2] == "drop4"     # leave the black-swan days (tables/swans_k4.csv, written by team.py) out of training
SWANS = set(pd.to_datetime(pd.read_csv(HERE / "tables" / "swans_k4.csv")["date"])) if DROP else set()


def cut(df, end, lo, hi):
    tr = df[(df["date"] <= pd.Timestamp(end)) & ~df["date"].isin(SWANS)].reset_index(drop=True)
    ev = df[(df["date"] >= pd.Timestamp(lo)) & (df["date"] <= pd.Timestamp(hi))].reset_index(drop=True)
    return tr, ev


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = dp1.get_stock_ids()
    assert len(ids) == 50
    g1 = dp1.build_global_features()
    per_stock = {s: dp1.build_single_stock_df(s, g1)[0] for s in ids}
    g2 = dp2.build_global_features()
    pan2 = pd.concat([dp2.build_single_stock_df(s, g2, is_target=True)[0] for s in ids], ignore_index=True)
    pan2 = pan2.sort_values(["date", "stock_id"]).reset_index(drop=True)
    g3 = dp3.build_global_features()
    pan3 = pd.concat([dp3.build_single_stock_df(s, g3, is_target=True)[0] for s in ids], ignore_index=True)
    pan3 = pan3.sort_values(["date", "stock_id"]).reset_index(drop=True)
    print("rows per stock", len(per_stock[ids[0]]), "| pooled", len(pan2), len(pan3), "| first day", pan2["date"].min().date(), flush=True)

    res = {1: [], 2: [], 3: []}
    for label, end, lo, hi in FOLDS:
        t = time.time()
        sp = {}
        for s in ids:
            tr, ev = cut(per_stock[s], end, lo, hi)
            sp[s] = {"train": tr, "ev": ev}
        r1 = m1.run_all_stocks(sp, train_key="train", eval_keys=["ev"], normalize_intra_std=True, normalize_inter_std=True, **KW)["ev"]
        t1 = time.time() - t
        t = time.time()
        tr, ev = cut(pan2, end, lo, hi)
        r2 = m2.run_pooled_models({"train": tr, "ev": ev}, train_key="train", eval_keys=["ev"], normalize_intra_std=True,
                                  normalize_inter_std=True, **KW)["ev"]
        t2 = time.time() - t
        t = time.time()
        tr, ev = cut(pan3, end, lo, hi)
        r3 = m3.run_pooled_unified_models({"train": tr, "ev": ev}, train_key="train", eval_keys=["ev"], normalize_cls_reg_std=True, **KW)["ev"]
        t3 = time.time() - t
        for v, r, sec in ((1, r1, t1), (2, r2, t2), (3, r3, t3)):
            keep = [c for c in r.columns if c in ("date", "stock_id", "y", "r") or c.startswith(("y_pred", "s_"))]
            res[v].append(r[keep].assign(fold=label, fit_seconds=sec, train_rows=len(tr) if v > 1 else sum(len(x["train"]) for x in sp.values())))
        print(label, "train <=", end, "| days", r1["date"].nunique(), "| seconds", round(t1, 1), round(t2, 1), round(t3, 1), flush=True)
    for v in res:
        d = pd.concat(res[v], ignore_index=True).rename(columns={"stock_id": "sid"})
        d["sid"] = d["sid"].astype(str)
        d.to_pickle(OUT / f"E_v{v}{'_drop4' if DROP else ''}.pkl")
        print("wrote", f"E_v{v}.pkl", d.shape, [c for c in d.columns if c.startswith("y_pred")])


if __name__ == "__main__":
    main()
