# pooled_unified_models.py
# 職責：全市場合併訓練 ＋ 單一大特徵集 (25 欄) -> 共 2 顆共用模型 (LinearSVC+Platt, BayesianRidge)
#       -> 依交易日切分 Platt 校準窗（支援 |r| 加權與排除平盤）
#       -> 以 Train Std(s) 對齊 cls 與 reg 尺度 -> cls 與 reg 投票

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from pooled_unified_data_pipeline import ALL_FEATURES


def train_predict_svc_platt(
    X_train,
    y_train,
    r_train,
    dates_train,
    eval_X_dict,
    svc_c=0.5,
    calib_ratio=0.2,
    use_r_weight=True,
):
    """
    分類模型：全市場、全特徵共用 LinearSVC + Platt Scaling。
    依「不重複交易日」按時間順序切前 80% 訓練、後 20% 校準，避免同一天跨股票洩漏。
    當 use_r_weight=True 時：
      - 排除平盤日 (|r| == 0)
      - 使用正規化後的 |r| 作為 sample_weight（維持平均權重 = 1.0）
    回傳有號信心分數 s_cls = 2p - 1。
    """
    unique_dates = np.sort(pd.unique(dates_train))
    n_dates = len(unique_dates)
    n_fit_dates = int(n_dates * (1.0 - calib_ratio))

    if n_fit_dates < 1 or n_fit_dates >= n_dates:
        return {k: np.zeros(len(X), dtype=float) for k, X in eval_X_dict.items()}

    cutoff_date = unique_dates[n_fit_dates - 1]
    fit_mask = dates_train <= cutoff_date
    cal_mask = dates_train > cutoff_date

    X_fit, y_fit, r_fit = X_train[fit_mask], y_train[fit_mask], r_train[fit_mask]
    X_cal, y_cal, r_cal = X_train[cal_mask], y_train[cal_mask], r_train[cal_mask]

    if len(X_fit) < 2 or len(X_cal) < 2:
        return {k: np.zeros(len(X), dtype=float) for k, X in eval_X_dict.items()}

    # 1. 只用前 80% 交易日訓練窗擬合 StandardScaler
    scaler = StandardScaler()
    X_fit_sc = scaler.fit_transform(X_fit)
    X_cal_sc = scaler.transform(X_cal)

    # 2. 準備 SVC 訓練樣本與權重
    if use_r_weight:
        mask_fit = np.abs(r_fit) > 1e-12
        X_fit_use = X_fit_sc[mask_fit]
        y_fit_use = y_fit[mask_fit]
        w_fit = np.abs(r_fit[mask_fit])
        w_fit = w_fit / np.mean(w_fit) if len(w_fit) > 0 else None
    else:
        X_fit_use = X_fit_sc
        y_fit_use = y_fit
        w_fit = None

    if len(y_fit_use) < 2 or len(np.unique(y_fit_use)) < 2:
        return {k: np.zeros(len(X), dtype=float) for k, X in eval_X_dict.items()}

    # 3. 訓練 LinearSVC
    svc = LinearSVC(C=svc_c, dual="auto", max_iter=5000, random_state=42)
    svc.fit(X_fit_use, y_fit_use, sample_weight=w_fit)
    z_cal = svc.decision_function(X_cal_sc)

    # 4. 準備 Platt Scaling 校準樣本與權重（後 20% 交易日校準窗）
    if use_r_weight:
        mask_cal = np.abs(r_cal) > 1e-12
        z_cal_use = z_cal[mask_cal]
        y_cal_use = y_cal[mask_cal]
        w_cal = np.abs(r_cal[mask_cal])
        w_cal = w_cal / np.mean(w_cal) if len(w_cal) > 0 else None
    else:
        z_cal_use = z_cal
        y_cal_use = y_cal
        w_cal = None

    z_mean = float(np.mean(z_cal_use)) if len(z_cal_use) > 0 else 0.0
    z_std = float(np.std(z_cal_use)) if len(z_cal_use) > 0 else 0.0
    can_calibrate = (
        len(y_cal_use) >= 2
        and len(np.unique(y_cal_use)) >= 2
        and z_std > 1e-12
    )

    if can_calibrate:
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        platt.fit(
            ((z_cal_use - z_mean) / z_std).reshape(-1, 1),
            y_cal_use,
            sample_weight=w_cal,
        )

    # 5. 對各區間產出 s_cls = 2 * P(y=1) - 1
    out = {}
    for split_key, X_eval in eval_X_dict.items():
        if len(X_eval) == 0:
            out[split_key] = np.array([], dtype=float)
            continue

        X_eval_sc = scaler.transform(X_eval)
        z_eval = svc.decision_function(X_eval_sc)

        if can_calibrate:
            z_eval_std = ((z_eval - z_mean) / z_std).reshape(-1, 1)
            p_cls = platt.predict_proba(z_eval_std)[:, 1]
        else:
            p_cls = 1.0 / (1.0 + np.exp(-np.clip(z_eval, -30.0, 30.0)))

        out[split_key] = 2.0 * p_cls - 1.0

    return out


def train_predict_bridge(X_train, r_train, eval_X_dict, r_scale=100.0):
    """
    回歸模型：全市場、全特徵共用 BayesianRidge（使用 100% 訓練窗預測連續報酬 r）。
    以 Phi(r_hat / sigma_hat) 轉為有號信心分數 s_reg = 2p - 1。
    """
    if len(X_train) < 2:
        empty_zero = {k: np.zeros(len(X), dtype=float) for k, X in eval_X_dict.items()}
        return empty_zero, empty_zero

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)

    model = BayesianRidge()
    model.fit(X_train_sc, r_train * r_scale)

    s_out = {}
    r_hat_out = {}
    for split_key, X_eval in eval_X_dict.items():
        if len(X_eval) == 0:
            s_out[split_key] = np.array([], dtype=float)
            r_hat_out[split_key] = np.array([], dtype=float)
            continue

        X_eval_sc = scaler.transform(X_eval)
        r_hat_scaled, sigma_scaled = model.predict(X_eval_sc, return_std=True)

        r_hat = r_hat_scaled / r_scale
        sigma_hat = np.maximum(sigma_scaled / r_scale, 1e-12)

        p_reg = norm.cdf(r_hat / sigma_hat)
        s_out[split_key] = 2.0 * p_reg - 1.0
        r_hat_out[split_key] = r_hat

    return s_out, r_hat_out


def apply_pair_voting(s_cls, s_reg):
    """
    針對 cls 與 reg 兩個已對齊尺度的信心分數進行投票：
      1. soft     ：0.5 * (s_cls + s_reg) > 0 判 1（對 2 個模型而言，數學上等價於 max_abs）
      2. hard_and ：兩者皆 > 0 才判 1（分歧時判 0，偏保守）
      3. hard_or  ：任一者 > 0 即判 1（分歧時判 1，偏做多）
    """
    n = len(s_cls)
    if n == 0:
        empty_f = np.array([], dtype=float)
        empty_i = np.array([], dtype=int)
        return empty_f, empty_i, empty_i, empty_i

    s_soft = 0.5 * (s_cls + s_reg)
    y_pred_soft = (s_soft > 0.0).astype(int)

    votes = (s_cls > 0.0).astype(int) + (s_reg > 0.0).astype(int)
    y_pred_hard_and = (votes == 2).astype(int)
    y_pred_hard_or = (votes >= 1).astype(int)

    return s_soft, y_pred_soft, y_pred_hard_and, y_pred_hard_or


def run_pooled_unified_models(
    pooled_splits,
    train_key,
    eval_keys,
    svc_c=0.5,
    calib_ratio=0.2,
    use_r_weight=True,
    normalize_cls_reg_std=True,
):
    """
    以全市場 Panel + 單一 25 欄大特徵集，訓練 2 顆共用模型 (cls, reg)：
      1. 內部必含 train_key，嚴格只從 Train 計算 Std(s) 尺度（無洩漏）
      2. 若 normalize_cls_reg_std=True，先各自除以 Train Std(s) 對齊兩者尺度
      3. 計算 soft（= max_abs）、hard_and、hard_or 三種 cls+reg 投票結果
    """
    all_keys = list(dict.fromkeys([train_key] + list(eval_keys)))
    train_df = pooled_splits[train_key]

    if train_df.empty:
        return {ek: pd.DataFrame() for ek in eval_keys}

    X_train = train_df[ALL_FEATURES].to_numpy(dtype=float)
    y_train = train_df["y"].to_numpy(dtype=int)
    r_train = train_df["r"].to_numpy(dtype=float)
    dates_train = train_df["date"].to_numpy()

    eval_X_dict = {
        k: pooled_splits[k][ALL_FEATURES].to_numpy(dtype=float)
        for k in all_keys
    }

    # -----------------------------------------------------
    # 步驟 1：訓練 2 顆全市場、全特徵共用模型
    # -----------------------------------------------------
    s_cls_map = train_predict_svc_platt(
        X_train,
        y_train,
        r_train,
        dates_train,
        eval_X_dict,
        svc_c=svc_c,
        calib_ratio=calib_ratio,
        use_r_weight=use_r_weight,
    )
    s_reg_map, r_hat_map = train_predict_bridge(
        X_train,
        r_train,
        eval_X_dict,
    )

    dfs = {}
    for k in all_keys:
        cur_df = pooled_splits[k]
        if cur_df.empty:
            dfs[k] = pd.DataFrame()
            continue

        dfs[k] = pd.DataFrame({
            "date": cur_df["date"].to_numpy(),
            "stock_id": cur_df["stock_id"].to_numpy(),
            "is_target": cur_df["is_target"].to_numpy(dtype=bool),
            "y": cur_df["y"].to_numpy(dtype=int),
            "r": cur_df["r"].to_numpy(dtype=float),
            "s_all_cls": s_cls_map[k],
            "s_all_reg": s_reg_map[k],
            "r_hat_all": r_hat_map[k],
        })

    # -----------------------------------------------------
    # 步驟 2：cls 與 reg 尺度對齊（只用 Train 的 Std(s)）
    # -----------------------------------------------------
    if normalize_cls_reg_std:
        for col in ("s_all_cls", "s_all_reg"):
            train_std = float(dfs[train_key][col].std(ddof=0))
            if train_std > 1e-12:
                for k in all_keys:
                    if not dfs[k].empty:
                        dfs[k][col] = dfs[k][col] / train_std

    # -----------------------------------------------------
    # 步驟 3：cls 與 reg 投票
    # -----------------------------------------------------
    results = {}
    for ek in eval_keys:
        df_ek = dfs[ek]
        if df_ek.empty:
            results[ek] = df_ek
            continue

        s_soft, y_soft, y_hard_and, y_hard_or = apply_pair_voting(
            df_ek["s_all_cls"].to_numpy(dtype=float),
            df_ek["s_all_reg"].to_numpy(dtype=float),
        )
        df_ek["s_soft"] = s_soft
        df_ek["y_pred_soft"] = y_soft
        df_ek["y_pred_hard_and"] = y_hard_and
        df_ek["y_pred_hard_or"] = y_hard_or
        results[ek] = df_ek

    return results