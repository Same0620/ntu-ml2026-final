# pooled_grouped_data_pipeline.py
# 職責：讀檔合併 -> 清理無效列 -> 逐股計算 Ground Truth 與三組特徵 (25 欄)
#       -> 合併全市場為單一 Panel 並切分兩輪區間（Val/Test 嚴格只保留目標 50 檔）

import os
import numpy as np
import pandas as pd


# =========================================================
# 1. 路徑與實驗設定區（執行前請確認 STOCK_IDS 與 COL_MAP）
# =========================================================
OLD_GLOBAL_PATH = "fin_pred_data/data/global/global_data.csv"
NEW_GLOBAL_PATH = "new_data/1228/data/global/global_data.csv"
OLD_MARKET_DIR = "fin_pred_data/data/market"
NEW_MARKET_DIR = "new_data/1228/data/market"

# 50 檔目標股票名單（二選一填入）
# 方法 A：指定 sample_submission.csv 路徑，自動讀取第 1 欄唯一代號
SAMPLE_SUBMISSION_PATH = "sample_submission.csv"
# 方法 B：直接填入 50 檔代號 list，例如 ["2330", "2317", ...]
STOCK_IDS = []

# 訓練資料合併範圍開關：
# False = 合併目標 50 檔的訓練資料（與 50 檔獨立模型做嚴格同資料量對照）
# True  = 掃描 OLD_MARKET_DIR 內所有股票 CSV（例如全部 100 檔）一起訓練，但 Val/Test 仍嚴格只評目標 50 檔
POOL_ALL_DIR_STOCKS_FOR_TRAIN = False

# 時間切分設定
TRAIN_END_R1 = "2026-05-30"   # Round 1 訓練截止日
VAL_START = "2026-06-01"      # Validation 起始日 (Phase 1)
VAL_END = "2026-09-30"        # Validation 截止日

TRAIN_END_R2 = "2026-11-15"   # Round 2 重訓截止日
TEST_START = "2026-11-16"     # Test 起始日 (Phase 2 Competition)
TEST_END = "2026-12-24"       # 若要把 1228 資料夾後面幾天也算進 Test，改這裡即可

# 美股欄位位移開關：
# 0 = global_data.csv 每一列的美股已對齊「台股當日開盤前剛收盤的前一美國交易日」
# 1 = 若實際檢查發現該列是美國當地同日收盤（晚於台股收盤），改成 1 全部多往後移 1 天
US_SHIFT = 0

# Global CSV 欄位對照
GLOBAL_COL_MAP = {
    "date": "date",
    "gspc": "^GSPC",
    "ixic": "^IXIC",
    "vix": "^VIX",
    "twii": "^TWII",
}

# 個股 CSV 欄位對照（若欄名不符，程式會直接報錯並印出實際表頭方便對照）
MARKET_COL_MAP = {
    "date": "date",
    "y": "y",                        # 僅做一致性抽檢用，不當特徵
    "adj_open": "etl:adj_open",
    "adj_close": "etl:adj_close",
    "adj_high": "etl:adj_high",
    "adj_low": "etl:adj_low",
    "volume": "price:成交股數",
    "foreign_net": "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)",
    "trust_net": "institutional_investors_trading_summary:投信買賣超股數",
    "dealer_self_net": "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)",
    "sma": "SMA",
    "rsi": "RSI",
}

# 三組特徵名稱清單（共 8 + 9 + 8 = 25 欄）
FEATURE_GROUPS = {
    "global": [
        "gspc_ret_t0",
        "vix_ret_t0",
        "ixic_ret_t0", "ixic_ret_t1", "ixic_ret_t2",
        "twii_ret_t1", "twii_ret_t2", "twii_ret_t3",
    ],
    "inst": [
        "foreign_ratio_t1", "foreign_ratio_t2", "foreign_ratio_t3",
        "trust_ratio_t1", "trust_ratio_t2", "trust_ratio_t3",
        "dealer_self_ratio_t1", "dealer_self_ratio_t2", "dealer_self_ratio_t3",
    ],
    "stock": [
        "sma_bias_t1",
        "rsi_t1",
        "body_ret_t1", "body_ret_t2", "body_ret_t3",
        "amp_ratio_t1", "amp_ratio_t2", "amp_ratio_t3",
    ],
}

ALL_FEATURES = (
    FEATURE_GROUPS["global"]
    + FEATURE_GROUPS["inst"]
    + FEATURE_GROUPS["stock"]
)


# =========================================================
# 2. 基礎讀檔與檢查工具
# =========================================================
def get_target_stock_ids():
    """回傳要評分的固定 50 檔目標股票代號清單。"""
    if STOCK_IDS:
        ids = [str(s).strip() for s in STOCK_IDS]
    elif SAMPLE_SUBMISSION_PATH:
        sub_df = pd.read_csv(SAMPLE_SUBMISSION_PATH, dtype=str, encoding="utf-8-sig")
        ids = sub_df.iloc[:, 0].dropna().str.strip().unique().tolist()
    else:
        raise ValueError(
            "請先在 pooled_grouped_data_pipeline.py 頂端填入 STOCK_IDS（50 檔代號）"
            "或設定 SAMPLE_SUBMISSION_PATH。"
        )

    if len(ids) != 50:
        print(f"[警告] 讀到的目標股票數為 {len(ids)} 檔（競賽公式固定除以 50）。")
    return ids


def get_train_stock_ids(target_ids):
    """決定要載入並合併訓練的股票名單。"""
    if not POOL_ALL_DIR_STOCKS_FOR_TRAIN:
        return list(target_ids)

    dir_ids = sorted(
        os.path.splitext(fn)[0]
        for fn in os.listdir(OLD_MARKET_DIR)
        if fn.lower().endswith(".csv")
    )
    # 確保目標 50 檔一定都在清單內並保序去重
    return list(dict.fromkeys(list(target_ids) + dir_ids))


def validate_columns(df, required_cols, file_label):
    """確認 CSV 具備所有必要欄位，缺欄時印出實際表頭以便修正 COL_MAP。"""
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"{file_label} 缺少欄位：{missing}\n"
            f"實際欄位清單：{list(df.columns)}\n"
            f"請至 pooled_grouped_data_pipeline.py 頂端的 COL_MAP 修改對應名稱。"
        )


def load_and_merge_csv(old_path, new_path, date_col, allow_missing_new=False):
    """讀取舊/新兩份 CSV 並合併，依日期排序去重（重疊日保留較新檔案）。"""
    df_old = pd.read_csv(old_path, encoding="utf-8-sig")
    validate_columns(df_old, [date_col], old_path)

    if os.path.exists(new_path):
        df_new = pd.read_csv(new_path, encoding="utf-8-sig")
        validate_columns(df_new, [date_col], new_path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    elif allow_missing_new:
        df = df_old.copy()
    else:
        raise FileNotFoundError(f"找不到新資料檔案：{new_path}")

    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    df = df.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")
    return df.reset_index(drop=True)


def safe_divide(numerator, denominator):
    """安全除法：分母 <= 0 或無效時回傳 NaN，避免產生 inf。"""
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    out = np.full(num.shape, np.nan, dtype=float)
    valid = np.isfinite(num) & np.isfinite(den) & (den > 0)
    out[valid] = num[valid] / den[valid]
    return out


# =========================================================
# 3. Group 1：全球市場特徵（8 欄）
# =========================================================
def build_global_features():
    """讀取合併後的 global_data.csv，計算 Global 組 8 個特徵。"""
    raw = load_and_merge_csv(OLD_GLOBAL_PATH, NEW_GLOBAL_PATH, GLOBAL_COL_MAP["date"])
    validate_columns(raw, list(GLOBAL_COL_MAP.values()), "global_data.csv")

    df = pd.DataFrame({"date": raw[GLOBAL_COL_MAP["date"]]})

    def clean_positive(col_name):
        s = pd.to_numeric(raw[col_name], errors="coerce").replace(-1, np.nan)
        return s.where(s > 0, np.nan)

    gspc = clean_positive(GLOBAL_COL_MAP["gspc"])
    ixic = clean_positive(GLOBAL_COL_MAP["ixic"])
    vix = clean_positive(GLOBAL_COL_MAP["vix"])
    twii = clean_positive(GLOBAL_COL_MAP["twii"])

    # 美股：先 ffill 再算單日漲跌幅（遇美國休市、台股開市時，變化率自動為 0.0）
    gspc_ret = gspc.ffill().pct_change(fill_method=None)
    vix_ret = vix.ffill().pct_change(fill_method=None)
    ixic_ret = ixic.ffill().pct_change(fill_method=None)

    df["gspc_ret_t0"] = gspc_ret.shift(US_SHIFT)
    df["vix_ret_t0"] = vix_ret.shift(US_SHIFT)
    df["ixic_ret_t0"] = ixic_ret.shift(US_SHIFT)
    df["ixic_ret_t1"] = ixic_ret.shift(US_SHIFT + 1)
    df["ixic_ret_t2"] = ixic_ret.shift(US_SHIFT + 2)

    # 台股大盤 ^TWII：僅在有值的台股交易日計算漲跌幅並 shift(1..3)
    valid_twii_idx = df.index[twii.notna()]
    twii_ret_valid = twii.loc[valid_twii_idx].pct_change(fill_method=None)
    df["twii_ret_t1"] = np.nan
    df["twii_ret_t2"] = np.nan
    df["twii_ret_t3"] = np.nan
    df.loc[valid_twii_idx, "twii_ret_t1"] = twii_ret_valid.shift(1)
    df.loc[valid_twii_idx, "twii_ret_t2"] = twii_ret_valid.shift(2)
    df.loc[valid_twii_idx, "twii_ret_t3"] = twii_ret_valid.shift(3)

    return df[["date"] + FEATURE_GROUPS["global"]]


# =========================================================
# 4. 單一股票資料處理（個股內 shift 防跨股洩漏）
# =========================================================
def build_single_stock_df(stock_id, global_feat_df, is_target=True):
    """
    在個股內部完成清理與所有 lag 特徵計算後回傳，確保後續合併為 Panel 時不會跨股錯位。
    """
    old_path = os.path.join(OLD_MARKET_DIR, f"{stock_id}.csv")
    new_path = os.path.join(NEW_MARKET_DIR, f"{stock_id}.csv")
    date_col = MARKET_COL_MAP["date"]

    raw = load_and_merge_csv(
        old_path,
        new_path,
        date_col,
        allow_missing_new=(not is_target),
    )

    required_cols = [v for k, v in MARKET_COL_MAP.items() if k != "y"]
    validate_columns(raw, required_cols, f"{stock_id}.csv")

    # 步驟 A：刪除「所有非日期欄位全為 -1 或 NaN」的佔位無效列
    value_cols = [c for c in raw.columns if c != date_col]
    num_all = raw[value_cols].apply(pd.to_numeric, errors="coerce")
    all_placeholder = (num_all.isna() | (num_all == -1)).all(axis=1)
    raw = raw.loc[~all_placeholder].copy()

    df = pd.DataFrame({"date": raw[date_col]})
    for key in [
        "adj_open", "adj_close", "adj_high", "adj_low", "volume",
        "foreign_net", "trust_net", "dealer_self_net", "sma", "rsi",
    ]:
        df[key] = pd.to_numeric(raw[MARKET_COL_MAP[key]], errors="coerce")

    has_csv_y = MARKET_COL_MAP["y"] in raw.columns
    if has_csv_y:
        df["csv_y"] = pd.to_numeric(raw[MARKET_COL_MAP["y"]], errors="coerce")

    # 步驟 B：刪除停牌或資料異常列
    valid_trade = (
        df["adj_open"].notna() & (df["adj_open"] > 0)
        & df["adj_close"].notna() & (df["adj_close"] > 0)
        & df["adj_high"].notna() & (df["adj_high"] > 0)
        & df["adj_low"].notna() & (df["adj_low"] > 0)
        & df["volume"].notna() & (df["volume"] > 0)
    )
    df = df.loc[valid_trade].reset_index(drop=True)

    # 步驟 C：計算 Ground Truth
    df["r"] = (df["adj_close"] - df["adj_open"]) / df["adj_open"]
    df["y"] = (df["adj_close"] > df["adj_open"]).astype(int)

    y_mismatch = 0
    if has_csv_y:
        valid_y = df["csv_y"].notna()
        y_mismatch = int((df.loc[valid_y, "csv_y"].astype(int) != df.loc[valid_y, "y"]).sum())

    # 步驟 D：Group 2 法人籌碼特徵（t-1..t-3）
    foreign_ratio = pd.Series(safe_divide(df["foreign_net"], df["volume"]))
    trust_ratio = pd.Series(safe_divide(df["trust_net"], df["volume"]))
    dealer_self_ratio = pd.Series(safe_divide(df["dealer_self_net"], df["volume"]))

    unit_warn = any(
        s.notna().any() and (s.abs().max() > 1.5)
        for s in (foreign_ratio, trust_ratio, dealer_self_ratio)
    )

    for lag in (1, 2, 3):
        df[f"foreign_ratio_t{lag}"] = foreign_ratio.shift(lag)
        df[f"trust_ratio_t{lag}"] = trust_ratio.shift(lag)
        df[f"dealer_self_ratio_t{lag}"] = dealer_self_ratio.shift(lag)

    # 步驟 E：Group 3 個股價量與技術指標特徵（t-1..t-3）
    sma_bias = pd.Series(safe_divide(df["adj_close"] - df["sma"], df["sma"]))
    body_ret = pd.Series(safe_divide(df["adj_close"] - df["adj_open"], df["adj_open"]))
    amp_ratio = pd.Series(safe_divide(df["adj_high"] - df["adj_low"], df["adj_open"]))

    df["sma_bias_t1"] = sma_bias.shift(1)
    df["rsi_t1"] = df["rsi"].shift(1)
    for lag in (1, 2, 3):
        df[f"body_ret_t{lag}"] = body_ret.shift(lag)
        df[f"amp_ratio_t{lag}"] = amp_ratio.shift(lag)

    # 步驟 F：合併 Global 特徵並移除缺值列
    merged = pd.merge(
        df[["date", "y", "r"] + FEATURE_GROUPS["inst"] + FEATURE_GROUPS["stock"]],
        global_feat_df,
        on="date",
        how="left",
    )

    check_cols = ALL_FEATURES + ["y", "r"]
    merged[check_cols] = merged[check_cols].replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=check_cols).reset_index(drop=True)
    merged.insert(1, "stock_id", stock_id)
    merged.insert(2, "is_target", bool(is_target))

    return merged[["date", "stock_id", "is_target", "y", "r"] + ALL_FEATURES], y_mismatch, unit_warn


# =========================================================
# 5. 對外主函式：合併全市場為 Panel 並切出兩輪區間
# =========================================================
def load_pooled_splits():
    """
    回傳兩組已合併並依 (date, stock_id) 排序的 Panel DataFrame 字典：
      - r1_splits = {"train": 全市場 <= 2026-05-30, "val": 目標50檔 2026-06-01 ~ 2026-09-30}
      - r2_splits = {"train": 全市場 <= 2026-11-15, "test": 目標50檔 2026-11-16 ~ TEST_END}
    """
    target_ids = get_target_stock_ids()
    target_set = set(target_ids)
    train_ids = get_train_stock_ids(target_ids)
    global_feat_df = build_global_features()

    all_stock_dfs = []
    total_y_mismatch = 0
    unit_warn_stocks = []

    for sid in train_ids:
        stock_df, y_mismatch, unit_warn = build_single_stock_df(
            sid,
            global_feat_df,
            is_target=(sid in target_set),
        )
        total_y_mismatch += y_mismatch
        if unit_warn:
            unit_warn_stocks.append(sid)
        if not stock_df.empty:
            all_stock_dfs.append(stock_df)

    if total_y_mismatch > 0:
        print(f"[警告] CSV 內建 y 與 (adj_close > adj_open) 有 {total_y_mismatch} 筆不一致，目前使用重算後的 y。")
    if unit_warn_stocks:
        print(f"[警告] 以下股票法人買賣超佔比超過 ±1.5，請確認與成交股數單位是否一致：{unit_warn_stocks[:10]}")

    if not all_stock_dfs:
        empty = pd.DataFrame(columns=["date", "stock_id", "is_target", "y", "r"] + ALL_FEATURES)
        return {"train": empty, "val": empty}, {"train": empty, "test": empty}

    panel_df = (
        pd.concat(all_stock_dfs, ignore_index=True)
        .sort_values(["date", "stock_id"])
        .reset_index(drop=True)
    )

    t_train_end_r1 = pd.Timestamp(TRAIN_END_R1)
    t_val_start = pd.Timestamp(VAL_START)
    t_val_end = pd.Timestamp(VAL_END)
    t_train_end_r2 = pd.Timestamp(TRAIN_END_R2)
    t_test_start = pd.Timestamp(TEST_START)
    t_test_end = pd.Timestamp(TEST_END)

    is_target_mask = panel_df["is_target"]

    r1_splits = {
        "train": panel_df[panel_df["date"] <= t_train_end_r1].reset_index(drop=True),
        "val": panel_df[
            is_target_mask & (panel_df["date"] >= t_val_start) & (panel_df["date"] <= t_val_end)
        ].reset_index(drop=True),
    }
    r2_splits = {
        "train": panel_df[panel_df["date"] <= t_train_end_r2].reset_index(drop=True),
        "test": panel_df[
            is_target_mask & (panel_df["date"] >= t_test_start) & (panel_df["date"] <= t_test_end)
        ].reset_index(drop=True),
    }

    return r1_splits, r2_splits