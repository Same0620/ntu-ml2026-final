# models.py
# 職責：無洩漏標準化 -> 訓練 LinearSVC+Platt (支援 |r| 加權與排除平盤) 與 BayesianRidge
#       -> 以 Train Std(s) 做組內與組間尺度對齊 -> 三種組間投票

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from Gemini_data_pipeline import FEATURE_GROUPS

GROUP_NAMES = ["global", "inst", "stock"]


def train_predict_svc_platt(
    X_train,
    y_train,
    r_train,
    eval_X_dict,
    svc_c=0.5,
    calib_ratio=0.2,
    use_r_weight=True,
):
    """
    分類小模型：LinearSVC + Platt Scaling（按時間切前 80% 訓練、後 20% 校準）。
    當 use_r_weight=True 時：
      - 排除平盤日 (|r| == 0)，避免把得分為 0 的平盤當成下跌標籤學習
      - 使用 |r| 作為 sample_weight（並正規化使平均權重=1，維持 svc_c 正規化尺度一致）
    回傳有號信心分數 s_cls = 2p - 1。
    """
    n_total = len(X_train)
    n_fit = int(n_total * (1.0 - calib_ratio))

    if n_fit < 2 or (n_total - n_fit) < 2:
        return {k: np.zeros(len(X), dtype=float) for k, X in eval_X_dict.items()}

    X_fit, y_fit, r_fit = X_train[:n_fit], y_train[:n_fit], r_train[:n_fit]
    X_cal, y_cal, r_cal = X_train[n_fit:], y_train[n_fit:], r_train[n_fit:]

    # 1. 只用前 80% 訓練窗擬合 StandardScaler（避免洩漏到校準與驗證/測試集）
    scaler = StandardScaler()
    X_fit_sc = scaler.fit_transform(X_fit)
    X_cal_sc = scaler.transform(X_cal)

    # 2. 準備 SVC 訓練樣本與權重
    if use_r_weight:
        mask_fit = np.abs(r_fit) > 1e-12
        X_fit_use = X_fit_sc[mask_fit]
        y_fit_use = y_fit[mask_fit]
        w_fit = np.abs(r_fit[mask_fit])
        # 平均權重正規化為 1.0，確保相同 C 值對應相同的正規化強度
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

    # 4. 準備 Platt Scaling 校準樣本與權重（後 20% 校準窗）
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
        # 先對 z 做線性標準化，並以幾乎無正規化 (C=1e6) 擬合一維 Platt Sigmoid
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
    回歸小模型：BayesianRidge（使用 100% 訓練窗預測連續報酬 r）。
    將 r 乘上 r_scale=100 避免方差過小提早停止，推論時除回並以 Phi(r_hat / sigma_hat) 轉信心分數。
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


def apply_group_voting(s_global, s_inst, s_stock):
    """
    依三組信心分數計算三種組間投票結果：
      1. hard    ：各組轉 0/1 後多數決 (>= 2 票判 1)
      2. max_abs ：取三組中 |s| 最大那一組的方向
      3. soft    ：三組等權平均 > 0 判 1
    """
    n = len(s_global)
    if n == 0:
        empty = np.array([], dtype=int)
        return empty, empty, empty

    s_mat = np.column_stack([s_global, s_inst, s_stock])

    votes = (s_mat > 0.0).astype(int)
    y_pred_hard = (votes.sum(axis=1) >= 2).astype(int)

    best_group_idx = np.argmax(np.abs(s_mat), axis=1)
    best_s = s_mat[np.arange(n), best_group_idx]
    y_pred_max_abs = (best_s > 0.0).astype(int)

    s_mean = s_mat.mean(axis=1)
    y_pred_soft = (s_mean > 0.0).astype(int)

    return y_pred_hard, y_pred_max_abs, y_pred_soft


def run_all_stocks(
    stock_splits,
    train_key,
    eval_keys,
    svc_c=0.5,
    calib_ratio=0.2,
    use_r_weight=True,
    normalize_intra_std=True,
    normalize_inter_std=True,
):
    """
    對全部 50 檔 x 3 組 x 2 模型訓練與推論：
      1. 內部一定會一併推論 train_key，用來嚴格只從 Train 計算 Std(s) 尺度（無洩漏）
      2. 組內對齊：各自除以該小模型在 Train 的 Std(s) 後，再算 s_g = 0.5 * (s_cls + s_reg)
      3. 組間對齊：各組再除以該組在 Train 的 Std(s) 後，執行三種組間投票
    """
    # 確保 train_key 一定在推論清單內（例如 Round 2 只評估 test 時仍需 Train 的 Std）
    all_keys = list(dict.fromkeys([train_key] + list(eval_keys)))
    collected = {k: [] for k in all_keys}

    # -----------------------------------------------------
    # 步驟 1：訓練全部 300 顆小模型並收集原始分數
    # -----------------------------------------------------
    for stock_id, splits in stock_splits.items():
        train_df = splits[train_key]
        if train_df.empty:
            print(f"[警告] 股票 {stock_id} 在 {train_key} 區間沒有可用資料，跳過。")
            continue

        y_train = train_df["y"].to_numpy(dtype=int)
        r_train = train_df["r"].to_numpy(dtype=float)

        group_cls_scores = {}
        group_reg_scores = {}
        group_reg_rhat = {}

        for g in GROUP_NAMES:
            feat_cols = FEATURE_GROUPS[g]
            X_train = train_df[feat_cols].to_numpy(dtype=float)
            eval_X_dict = {
                k: splits[k][feat_cols].to_numpy(dtype=float)
                for k in all_keys
            }

            s_cls_map = train_predict_svc_platt(
                X_train,
                y_train,
                r_train,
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

            group_cls_scores[g] = s_cls_map
            group_reg_scores[g] = s_reg_map
            group_reg_rhat[g] = r_hat_map

        for k in all_keys:
            cur_df = splits[k]
            if cur_df.empty:
                continue

            out_df = pd.DataFrame({
                "date": cur_df["date"].to_numpy(),
                "stock_id": stock_id,
                "y": cur_df["y"].to_numpy(dtype=int),
                "r": cur_df["r"].to_numpy(dtype=float),
                "s_global_cls": group_cls_scores["global"][k],
                "s_global_reg": group_reg_scores["global"][k],
                "r_hat_global": group_reg_rhat["global"][k],
                "s_inst_cls": group_cls_scores["inst"][k],
                "s_inst_reg": group_reg_scores["inst"][k],
                "r_hat_inst": group_reg_rhat["inst"][k],
                "s_stock_cls": group_cls_scores["stock"][k],
                "s_stock_reg": group_reg_scores["stock"][k],
                "r_hat_stock": group_reg_rhat["stock"][k],
            })
            collected[k].append(out_df)

    # 合併各區間的全部 50 檔結果
    dfs = {}
    for k in all_keys:
        if collected[k]:
            dfs[k] = (
                pd.concat(collected[k], ignore_index=True)
                .sort_values(["date", "stock_id"])
                .reset_index(drop=True)
            )
        else:
            dfs[k] = pd.DataFrame()

    if dfs[train_key].empty:
        return {ek: pd.DataFrame() for ek in eval_keys}

    # -----------------------------------------------------
    # 步驟 2：組內尺度對齊（只用 Train 的 Std(s)）與組內融合
    # -----------------------------------------------------
    if normalize_intra_std:
        for g in GROUP_NAMES:
            for suffix in ("cls", "reg"):
                col = f"s_{g}_{suffix}"
                train_std = float(dfs[train_key][col].std(ddof=0))
                if train_std > 1e-12:
                    for k in all_keys:
                        if not dfs[k].empty:
                            dfs[k][col] = dfs[k][col] / train_std

    for k in all_keys:
        if dfs[k].empty:
            continue
        for g in GROUP_NAMES:
            dfs[k][f"s_{g}"] = 0.5 * (dfs[k][f"s_{g}_cls"] + dfs[k][f"s_{g}_reg"])

    # -----------------------------------------------------
    # 步驟 3：組間尺度對齊（只用 Train 的 Std(s)）與三種組間投票
    # -----------------------------------------------------
    if normalize_inter_std:
        for g in GROUP_NAMES:
            col = f"s_{g}"
            train_std = float(dfs[train_key][col].std(ddof=0))
            if train_std > 1e-12:
                for k in all_keys:
                    if not dfs[k].empty:
                        dfs[k][col] = dfs[k][col] / train_std

    results = {}
    for ek in eval_keys:
        df_ek = dfs[ek]
        if df_ek.empty:
            results[ek] = df_ek
            continue

        y_hard, y_max_abs, y_soft = apply_group_voting(
            df_ek["s_global"].to_numpy(dtype=float),
            df_ek["s_inst"].to_numpy(dtype=float),
            df_ek["s_stock"].to_numpy(dtype=float),
        )
        df_ek["y_pred_hard"] = y_hard
        df_ek["y_pred_max_abs"] = y_max_abs
        df_ek["y_pred_soft"] = y_soft
        results[ek] = df_ek

    return results