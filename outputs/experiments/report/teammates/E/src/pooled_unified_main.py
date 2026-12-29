# pooled_unified_main.py
# 職責：串接全市場 Panel 資料與單一 25 欄大特徵集雙模型 (cls, reg) 訓練，輸出：
#   0. 各區間 漲 / 平盤 / 跌 實際分布
#   1. 2 顆全特徵共用模型表現（含 DailyStd, Mean(s), Mean|s|, Std(s), B-Ridge 誤差、corr 與一致率）
#   2. cls 與 reg 投票表現（soft [= max_abs], hard_and, hard_or + 全猜 1 基準線）
#   3. Phase 1 (Val) vs Phase 2 (Test) 穩定性總表

import numpy as np
import pandas as pd

from pooled_unified_data_pipeline import (
    ALL_FEATURES,
    POOL_ALL_DIR_STOCKS_FOR_TRAIN,
    TEST_END,
    load_pooled_splits,
)
from pooled_unified_models import run_pooled_unified_models

# =========================================================
# 實驗開關設定（可自行切換 True / False 做對照實驗）
# =========================================================
FIXED_SVC_C = 0.5
CALIB_RATIO = 0.2
USE_R_WEIGHT = True             # True = 排除平盤日 (r=0) 並用 |r| 加權訓練 SVC 與 Platt
NORMALIZE_CLS_REG_STD = True    # True = 用 Train Std(s) 對齊 cls 與 reg 尺度
N_STOCKS = 50
STD_DDOF = 1                    # 1 = 樣本標準差 (N-1，同 pandas/STDEV.S)；若需母體標準差請改 0

MODEL_SPECS = [
    ("all_cls", "s_all_cls", None),
    ("all_reg", "s_all_reg", "r_hat_all"),
]

VOTING_METHODS = [
    ("soft",     "y_pred_soft",     "s_soft"),   # 雙模型下 soft 與 max_abs 數學等價
    ("hard_and", "y_pred_hard_and", None),       # 兩者皆看多才判 1（分歧判 0）
    ("hard_or",  "y_pred_hard_or",  None),       # 任一者看多即判 1（分歧判 1）
]


def compute_official_score(pred_df, y_hat, value_col="r", n_stocks=N_STOCKS, ddof=STD_DDOF):
    """
    依競賽公式計算每日得分與總分：
      Daily Score_t  = (1 / 50) * sum_個股 (2 * y_hat - 1) * value
      Official Score = sum_天數 Daily Score_t
      DailyStd       = std(Daily Score_t)  # 跨交易日標準差
    """
    if pred_df.empty:
        return np.nan, np.nan, np.nan, 0, 0

    y_hat_arr = np.asarray(y_hat, dtype=float)
    val_arr = pred_df[value_col].to_numpy(dtype=float)
    contrib = (2.0 * y_hat_arr - 1.0) * val_arr

    tmp = pd.DataFrame({"date": pred_df["date"].to_numpy(), "contrib": contrib})
    grouped = tmp.groupby("date")["contrib"]

    bad_days = int((grouped.size() != n_stocks).sum())
    daily_scores = grouped.sum() / float(n_stocks)
    n_days = len(daily_scores)
    official_score = float(daily_scores.sum())
    daily_avg = float(official_score / n_days) if n_days > 0 else np.nan
    daily_std = float(daily_scores.std(ddof=ddof)) if n_days > ddof else np.nan
    return official_score, daily_avg, daily_std, n_days, bad_days


def evaluate_predictions(pred_df, y_hat, s_values=None):
    """計算 Official Score、日均分、日標準差、日均/標準差比、0/1 Acc、Pos% 與信心統計。"""
    y_hat_arr = np.asarray(y_hat, dtype=int)
    y_true = pred_df["y"].to_numpy(dtype=int)

    official, daily_avg, daily_std, n_days, bad_days = compute_official_score(
        pred_df, y_hat_arr, value_col="r"
    )
    avg_std_ratio = (
        float(daily_avg / daily_std)
        if np.isfinite(daily_avg) and np.isfinite(daily_std) and daily_std > 1e-12
        else np.nan
    )
    acc = float(np.mean(y_hat_arr == y_true)) if len(y_true) > 0 else np.nan
    pos_rate = float(np.mean(y_hat_arr == 1)) if len(y_hat_arr) > 0 else np.nan

    s_mean, conf_mean, conf_std = np.nan, np.nan, np.nan
    if s_values is not None and len(s_values) > 0:
        s_arr = np.asarray(s_values, dtype=float)
        s_mean = float(np.mean(s_arr))
        conf_mean = float(np.mean(np.abs(s_arr)))
        conf_std = float(np.std(s_arr))

    return {
        "official": official,
        "daily_avg": daily_avg,
        "daily_std": daily_std,
        "avg_std_ratio": avg_std_ratio,
        "acc": acc,
        "pos_rate": pos_rate,
        "s_mean": s_mean,
        "conf_mean": conf_mean,
        "conf_std": conf_std,
        "n_days": n_days,
        "bad_days": bad_days,
    }


def compute_bridge_errors(pred_df, y_hat, r_hat_col, actual_daily):
    """計算 B-Ridge 的 MAE(r) 與「預估日均分 - 實際日均分」。"""
    r_true = pred_df["r"].to_numpy(dtype=float)
    r_hat = pred_df[r_hat_col].to_numpy(dtype=float)
    mae_r = float(np.mean(np.abs(r_hat - r_true))) if len(r_true) > 0 else np.nan

    _, pred_daily, _, _, _ = compute_official_score(pred_df, y_hat, value_col=r_hat_col)
    return mae_r, pred_daily - actual_daily


def print_split_report(split_label, pred_df):
    """印出單一區間的完整報表。"""
    n_days = pred_df["date"].nunique() if not pred_df.empty else 0
    print("\n" + "=" * 121)
    print(f"[{split_label}] 共 {n_days} 個交易日，樣本數 = {len(pred_df)} (DailyStd ddof={STD_DDOF})")
    print("=" * 121)

    if pred_df.empty:
        print("  (此區間無可用資料)")
        return

    r_vals = pred_df["r"].to_numpy(dtype=float)
    up_pct = np.mean(r_vals > 1e-12)
    flat_pct = np.mean(np.abs(r_vals) <= 1e-12)
    down_pct = np.mean(r_vals < -1e-12)
    print(f"[實際分布] 漲 (r>0): {up_pct:5.2%} | 平盤 (r=0): {flat_pct:5.2%} | 跌 (r<0): {down_pct:5.2%}")

    bad_days = int((pred_df.groupby("date").size() != N_STOCKS).sum())
    if bad_days > 0:
        print(f"[提示] 有 {bad_days} 個交易日有效股票數 != {N_STOCKS}，公式仍固定除以 {N_STOCKS}。")

    # -----------------------------------------------------
    # 1. 全特徵雙模型表現（cls 與 reg）
    # -----------------------------------------------------
    print(f"\n--- 1. 全特徵共用模型表現 (Unified {len(ALL_FEATURES)} Features: cls = SVC+Platt, reg = BayesianRidge) ---")
    print(
        f"{'Model':<11s} | {'Official':>10s} | {'DailyAvg':>9s} | {'DailyStd':>9s} | "
        f"{'Acc':>6s} | {'Pos%':>6s} | {'Mean(s)':>8s} | {'Mean|s|':>7s} | {'Std(s)':>7s} | "
        f"{'MAE(r)':>8s} | {'Pred-Act/d':>10s}"
    )
    print("-" * 121)

    for name, s_col, r_hat_col in MODEL_SPECS:
        s_vals = pred_df[s_col].to_numpy(dtype=float)
        y_hat = (s_vals > 0.0).astype(int)
        m = evaluate_predictions(pred_df, y_hat, s_values=s_vals)

        if r_hat_col is not None:
            mae_r, diff_d = compute_bridge_errors(pred_df, y_hat, r_hat_col, m["daily_avg"])
            mae_str = f"{mae_r:.6f}"
            diff_str = f"{diff_d:+.6f}"
        else:
            mae_str = "-"
            diff_str = "-"

        print(
            f"{name:<11s} | {m['official']:+10.6f} | {m['daily_avg']:+9.6f} | {m['daily_std']:9.6f} | "
            f"{m['acc']:6.2%} | {m['pos_rate']:6.1%} | {m['s_mean']:+8.4f} | "
            f"{m['conf_mean']:7.4f} | {m['conf_std']:7.4f} | {mae_str:>8s} | {diff_str:>10s}"
        )

    s_cls = pred_df["s_all_cls"].to_numpy(dtype=float)
    s_reg = pred_df["s_all_reg"].to_numpy(dtype=float)
    corr_val = float(pred_df["s_all_cls"].corr(pred_df["s_all_reg"]))
    agree_rate = float(np.mean((s_cls > 0.0) == (s_reg > 0.0)))
    print(f"\n[cls vs reg 相關係數與一致率] corr(s_cls, s_reg) = {corr_val:+.3f} | 方向一致率 (Agree%) = {agree_rate:6.2%}")

    # -----------------------------------------------------
    # 2. cls 與 reg 投票結果 (+ 全猜 1 基準線)
    # -----------------------------------------------------
    print("\n--- 2. cls 與 reg 投票結果 (雙模型下 soft 與 max_abs 數學等價) ---")
    print(
        f"{'Method':<11s} | {'Official':>10s} | {'DailyAvg':>9s} | {'DailyStd':>9s} | "
        f"{'Avg/Std':>8s} | {'Acc':>6s} | {'Pos%':>6s}"
    )
    print("-" * 77)

    for name, col, s_col in VOTING_METHODS:
        y_hat = pred_df[col].to_numpy(dtype=int)
        s_vals = pred_df[s_col].to_numpy(dtype=float) if s_col is not None else None
        m = evaluate_predictions(pred_df, y_hat, s_values=s_vals)
        print(
            f"{name:<11s} | {m['official']:+10.6f} | {m['daily_avg']:+9.6f} | {m['daily_std']:9.6f} | "
            f"{m['avg_std_ratio']:+8.4f} | {m['acc']:6.2%} | {m['pos_rate']:6.1%}"
        )

    y_all_up = np.ones(len(pred_df), dtype=int)
    m_up = evaluate_predictions(pred_df, y_all_up)
    print(
        f"{'all_up(ref)':<11s} | {m_up['official']:+10.6f} | {m_up['daily_avg']:+9.6f} | {m_up['daily_std']:9.6f} | "
        f"{m_up['avg_std_ratio']:+8.4f} | {m_up['acc']:6.2%} | {m_up['pos_rate']:6.1%}"
    )


def print_stability_summary(val_df, test_df):
    """印出 Phase 1 (Validation) 與 Phase 2 (Test) 的穩定性橫向對照總表。"""
    print("\n" + "=" * 121)
    print(f"[Phase 1 (Val) vs Phase 2 (Test) 穩定性摘要]  (DailyStd ddof={STD_DDOF}, Avg/Std = DailyAvg / DailyStd)")
    print("=" * 121)

    if val_df.empty and test_df.empty:
        print("  (無可用資料)")
        return

    print(
        f"{'Method':<11s} | {'P1_Official':>11s} | {'P1_DailyAvg':>11s} | {'P1_DailyStd':>11s} | {'P1_Avg/Std':>10s} | "
        f"{'P2_Official':>11s} | {'P2_DailyAvg':>11s} | {'P2_DailyStd':>11s} | {'P2_Avg/Std':>10s}"
    )
    print("-" * 121)

    rows = [
        ("all_cls",    "score", "s_all_cls"),
        ("all_reg",    "score", "s_all_reg"),
        ("soft",       "pred",  "y_pred_soft"),
        ("hard_and",   "pred",  "y_pred_hard_and"),
        ("hard_or",    "pred",  "y_pred_hard_or"),
        ("all_up(ref)", "ref",  None),
    ]

    for name, mode, col in rows:
        if mode == "ref":
            y_p1 = np.ones(len(val_df), dtype=int)
            y_p2 = np.ones(len(test_df), dtype=int)
        elif mode == "score":
            y_p1 = (val_df[col].to_numpy(dtype=float) > 0.0).astype(int) if not val_df.empty else np.array([], dtype=int)
            y_p2 = (test_df[col].to_numpy(dtype=float) > 0.0).astype(int) if not test_df.empty else np.array([], dtype=int)
        else:
            y_p1 = val_df[col].to_numpy(dtype=int) if not val_df.empty else np.array([], dtype=int)
            y_p2 = test_df[col].to_numpy(dtype=int) if not test_df.empty else np.array([], dtype=int)

        m1 = evaluate_predictions(val_df, y_p1)
        m2 = evaluate_predictions(test_df, y_p2)
        print(
            f"{name:<11s} | {m1['official']:+11.6f} | {m1['daily_avg']:+11.6f} | {m1['daily_std']:11.6f} | {m1['avg_std_ratio']:+10.4f} | "
            f"{m2['official']:+11.6f} | {m2['daily_avg']:+11.6f} | {m2['daily_std']:11.6f} | {m2['avg_std_ratio']:+10.4f}"
        )


def main():
    r1_splits, r2_splits = load_pooled_splits()

    r1_preds = run_pooled_unified_models(
        r1_splits,
        train_key="train",
        eval_keys=["train", "val"],
        svc_c=FIXED_SVC_C,
        calib_ratio=CALIB_RATIO,
        use_r_weight=USE_R_WEIGHT,
        normalize_cls_reg_std=NORMALIZE_CLS_REG_STD,
    )

    r2_preds = run_pooled_unified_models(
        r2_splits,
        train_key="train",
        eval_keys=["test"],
        svc_c=FIXED_SVC_C,
        calib_ratio=CALIB_RATIO,
        use_r_weight=USE_R_WEIGHT,
        normalize_cls_reg_std=NORMALIZE_CLS_REG_STD,
    )

    # 若開啟 POOL_ALL_DIR_STOCKS_FOR_TRAIN=True，Train 報表仍只用目標 50 檔計分以保持口徑一致
    train_eval_df = r1_preds["train"]
    if not train_eval_df.empty:
        train_eval_df = train_eval_df[train_eval_df["is_target"]].reset_index(drop=True)

    train_n_stocks = r1_splits["train"]["stock_id"].nunique() if not r1_splits["train"].empty else 0
    print(
        f"=== Pooled + Unified Feature Set Detailed Report (n_features={len(ALL_FEATURES)}, "
        f"train_stocks={train_n_stocks}, pool_all_dir={POOL_ALL_DIR_STOCKS_FOR_TRAIN}, "
        f"C={FIXED_SVC_C}, use_r_weight={USE_R_WEIGHT}, "
        f"cls_reg_std={NORMALIZE_CLS_REG_STD}, std_ddof={STD_DDOF}) ==="
    )
    print_split_report("Train (<= 2026-05-30, Target 50 Stocks)", train_eval_df)
    print_split_report("Validation / Phase 1 (2026-06-01 ~ 2026-09-30)", r1_preds["val"])
    print_split_report(f"Test / Phase 2 (2026-11-16 ~ {TEST_END})", r2_preds["test"])
    print_stability_summary(r1_preds["val"], r2_preds["test"])


if __name__ == "__main__":
    main()