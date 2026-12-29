# data_pipeline.py
# 職責：讀檔合併 -> 清理無效列 -> 算 Ground Truth 與三組特徵 (25 欄) -> 切分兩輪區間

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

# 50 檔股票名單（二選一填入，避免誤把資料夾內 100 檔全讀進來）
# 方法 A：指定 sample_submission.csv 路徑，自動讀取第 1 欄唯一代號
SAMPLE_SUBMISSION_PATH = "sample_submission.csv"  # 例如 "../fin_pred_data/sample_submission.csv"
# 方法 B：直接填入 50 檔代號 list，例如 ["2330", "2317", ...]
STOCK_IDS = []

# 時間切分設定
TRAIN_END_R1 = "2026-05-30"   # Round 1 訓練截止日
VAL_START = "2026-06-01"      # Validation 起始日 (Phase 1)
VAL_END = "2026-09-30"        # Validation 截止日

TRAIN_END_R2 = "2026-11-15"   # Round 2 重訓截止日
TEST_START = "2026-11-16"     # Test 起始日 (Phase 2 Competition)
TEST_END = "2026-12-24"       # 若要把 1228 資料夾後面幾天也算進 Test，改這裡即可

# 美股欄位位移開關：
# 0 = global_data.csv 每一列的美股已對齊「台股當日開盤前剛收盤的前一美國交易日」(直接用當列算漲跌幅)
# 1 = 若實際檢查發現該列是美國當地同日收盤（會晚於台股收盤），改成 1 即可全部多往後移 1 天
US_SHIFT = 0

# Global CSV 欄位對照
GLOBAL_COL_MAP = {
    "date": "date",
    "gspc": "^GSPC",
    "ixic": "^IXIC",
    "vix": "^VIX",
    "twii": "^TWII",
}

# 個股 CSV 欄位對照（若跑起來有欄位名不符，程式會直接報錯並印出實際表頭方便對照）
MARKET_COL_MAP = {
    "date": "date",
    "y": "y",                        # 僅做一致性抽檢用，不當特徵
    "adj_open": "etl:adj_open",
    "adj_close": "etl:adj_close",
    "adj_high": "etl:adj_high",      # [TODO] 請確認還原最高價欄名
    "adj_low": "etl:adj_low",        # [TODO] 請確認還原最低價欄名
    "volume": "price:成交股數",
    # [TODO] 請確認三大法人買賣超實際欄名（需與 volume 同單位：同為股或同為張）
    "foreign_net": "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)",
    "trust_net": "institutional_investors_trading_summary:投信買賣超股數",
    "dealer_self_net": "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)",
    # [TODO] 請確認技術指標實際欄名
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
def get_stock_ids():
    """回傳要訓練與評分的固定 50 檔股票代號清單。"""
    if STOCK_IDS:
        ids = [str(s).strip() for s in STOCK_IDS]
    elif SAMPLE_SUBMISSION_PATH:
        sub_df = pd.read_csv(SAMPLE_SUBMISSION_PATH, dtype=str, encoding="utf-8-sig")
        # 相容 Phase 1（多日重複）與 Phase 2（單日 50 列）：取第 1 欄唯一值並保序
        ids = sub_df.iloc[:, 0].dropna().str.strip().unique().tolist()
    else:
        raise ValueError(
            "請先在 data_pipeline.py 頂端填入 STOCK_IDS（50 檔代號）"
            "或設定 SAMPLE_SUBMISSION_PATH。"
        )

    if len(ids) != 50:
        print(f"[警告] 讀到的股票數為 {len(ids)} 檔（競賽公式固定除以 50）。")
    return ids


def validate_columns(df, required_cols, file_label):
    """確認 CSV 具備所有必要欄位，缺欄時印出實際表頭以便修正 COL_MAP。"""
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"{file_label} 缺少欄位：{missing}\n"
            f"實際欄位清單：{list(df.columns)}\n"
            f"請至 data_pipeline.py 頂端的 COL_MAP 修改對應名稱。"
        )


def load_and_merge_csv(old_path, new_path, date_col):
    """讀取舊/新兩份 CSV 並合併，依日期排序去重（重疊日保留較新檔案）。"""
    df_old = pd.read_csv(old_path, encoding="utf-8-sig")
    df_new = pd.read_csv(new_path, encoding="utf-8-sig")

    validate_columns(df_old, [date_col], old_path)
    validate_columns(df_new, [date_col], new_path)

    df = pd.concat([df_old, df_new], ignore_index=True)
    # 統一轉為不含時分秒的 Timestamp，避免字串格式不同造成合併對不上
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
    """
    讀取合併後的 global_data.csv，計算 Global 組 8 個特徵：
      - 美股 (^GSPC, ^IXIC, ^VIX)：預設 US_SHIFT=0（原表當列已對齊台股盤前）
      - 台股大盤 (^TWII)：原表當列為台股當日收盤，預測當日 t 必須嚴格 shift(1..3)
    """
    raw = load_and_merge_csv(OLD_GLOBAL_PATH, NEW_GLOBAL_PATH, GLOBAL_COL_MAP["date"])
    validate_columns(raw, list(GLOBAL_COL_MAP.values()), "global_data.csv")

    df = pd.DataFrame({"date": raw[GLOBAL_COL_MAP["date"]]})

    # 指數與 VIX 點數必為正數，將 -1 與 <=0 視為缺值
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

    # 台股大盤 ^TWII：僅在有值的台股交易日計算漲跌幅並 shift(1..3)，避免假日列影響 lag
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
# 4. 單一股票資料處理（Group 2 + Group 3 + Ground Truth + 合併 Global）
# =========================================================
def build_single_stock_df(stock_id, global_feat_df):
    """
    處理單檔股票：
      1. 合併舊/新 CSV 並刪除全為 -1/NaN 的佔位列與無效交易列
      2. 計算當日 t 的 Ground Truth：r = (C - O) / O、y = 1(C > O)
      3. 計算法人組 (9 欄) 與個股組 (8 欄) 特徵，全數嚴格 shift(1..3) 防洩漏
      4. 合併 Global 組 (8 欄)，移除任何含 NaN/inf 的列
    """
    old_path = os.path.join(OLD_MARKET_DIR, f"{stock_id}.csv")
    new_path = os.path.join(NEW_MARKET_DIR, f"{stock_id}.csv")
    date_col = MARKET_COL_MAP["date"]

    raw = load_and_merge_csv(old_path, new_path, date_col)

    required_cols = [v for k, v in MARKET_COL_MAP.items() if k != "y"]
    validate_columns(raw, required_cols, f"{stock_id}.csv")

    # 步驟 A：先刪除「所有非日期欄位全為 -1 或 NaN」的佔位無效列
    # 注意：不可把個別欄位的 -1 全部當 NaN，因為法人買賣超本身可能是 -1
    value_cols = [c for c in raw.columns if c != date_col]
    num_all = raw[value_cols].apply(pd.to_numeric, errors="coerce")
    all_placeholder = (num_all.isna() | (num_all == -1)).all(axis=1)
    raw = raw.loc[~all_placeholder].copy()

    # 抽取並轉成數值型別
    df = pd.DataFrame({"date": raw[date_col]})
    for key in [
        "adj_open", "adj_close", "adj_high", "adj_low", "volume",
        "foreign_net", "trust_net", "dealer_self_net", "sma", "rsi",
    ]:
        df[key] = pd.to_numeric(raw[MARKET_COL_MAP[key]], errors="coerce")

    has_csv_y = MARKET_COL_MAP["y"] in raw.columns
    if has_csv_y:
        df["csv_y"] = pd.to_numeric(raw[MARKET_COL_MAP["y"]], errors="coerce")

    # 步驟 B：刪除停牌或資料異常列（價格或成交量 <= 0 / NaN），避免後續除零或產生假報酬
    valid_trade = (
        df["adj_open"].notna() & (df["adj_open"] > 0)
        & df["adj_close"].notna() & (df["adj_close"] > 0)
        & df["adj_high"].notna() & (df["adj_high"] > 0)
        & df["adj_low"].notna() & (df["adj_low"] > 0)
        & df["volume"].notna() & (df["volume"] > 0)
    )
    df = df.loc[valid_trade].reset_index(drop=True)

    # 步驟 C：計算當日 t 的 Ground Truth（與競賽計分公式一致）
    df["r"] = (df["adj_close"] - df["adj_open"]) / df["adj_open"]
    df["y"] = (df["adj_close"] > df["adj_open"]).astype(int)

    # 順手檢查 CSV 原本的 y 與重算結果是否一致
    y_mismatch = 0
    if has_csv_y:
        valid_y = df["csv_y"].notna()
        y_mismatch = int((df.loc[valid_y, "csv_y"].astype(int) != df.loc[valid_y, "y"]).sum())

    # 步驟 D：Group 2 法人籌碼特徵（買賣超除以當日成交股數，取 t-1, t-2, t-3）
    foreign_ratio = pd.Series(safe_divide(df["foreign_net"], df["volume"]))
    trust_ratio = pd.Series(safe_divide(df["trust_net"], df["volume"]))
    dealer_self_ratio = pd.Series(safe_divide(df["dealer_self_net"], df["volume"]))

    # 防呆檢查：若分子分母單位不同（例如張 vs 股），佔比絕對值會遠超過 1
    unit_warn = any(
        s.notna().any() and (s.abs().max() > 1.5)
        for s in (foreign_ratio, trust_ratio, dealer_self_ratio)
    )

    for lag in (1, 2, 3):
        df[f"foreign_ratio_t{lag}"] = foreign_ratio.shift(lag)
        df[f"trust_ratio_t{lag}"] = trust_ratio.shift(lag)
        df[f"dealer_self_ratio_t{lag}"] = dealer_self_ratio.shift(lag)

    # 步驟 E：Group 3 個股價量與技術指標特徵（全數取 t-1 或 t-1..t-3）
    sma_bias = pd.Series(safe_divide(df["adj_close"] - df["sma"], df["sma"]))
    body_ret = pd.Series(safe_divide(df["adj_close"] - df["adj_open"], df["adj_open"]))
    amp_ratio = pd.Series(safe_divide(df["adj_high"] - df["adj_low"], df["adj_open"]))

    df["sma_bias_t1"] = sma_bias.shift(1)
    df["rsi_t1"] = df["rsi"].shift(1)
    for lag in (1, 2, 3):
        df[f"body_ret_t{lag}"] = body_ret.shift(lag)
        df[f"amp_ratio_t{lag}"] = amp_ratio.shift(lag)

    # 步驟 F：合併 Global 特徵，並刪除任一特徵或標籤缺失的列
    # 確保三組特徵在同一天對齊完全相同的樣本，組間投票才不會缺票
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

    return merged[["date", "stock_id", "y", "r"] + ALL_FEATURES], y_mismatch, unit_warn


# =========================================================
# 5. 對外主函式：載入全部 50 檔並切出兩輪區間
# =========================================================
def load_all_stock_splits():
    """
    回傳兩組字典（以 stock_id 為 key）：
      - r1_splits[sid] = {"train": <= 2026-05-30, "val": 2026-06-01 ~ 2026-09-30}
      - r2_splits[sid] = {"train": <= 2026-11-15, "test": 2026-11-16 ~ TEST_END}
    """
    stock_ids = get_stock_ids()
    global_feat_df = build_global_features()

    r1_splits = {}
    r2_splits = {}
    total_y_mismatch = 0
    unit_warn_stocks = []

    t_train_end_r1 = pd.Timestamp(TRAIN_END_R1)
    t_val_start = pd.Timestamp(VAL_START)
    t_val_end = pd.Timestamp(VAL_END)
    t_train_end_r2 = pd.Timestamp(TRAIN_END_R2)
    t_test_start = pd.Timestamp(TEST_START)
    t_test_end = pd.Timestamp(TEST_END)

    for sid in stock_ids:
        stock_df, y_mismatch, unit_warn = build_single_stock_df(sid, global_feat_df)
        total_y_mismatch += y_mismatch
        if unit_warn:
            unit_warn_stocks.append(sid)

        r1_splits[sid] = {
            "train": stock_df[stock_df["date"] <= t_train_end_r1].reset_index(drop=True),
            "val": stock_df[
                (stock_df["date"] >= t_val_start) & (stock_df["date"] <= t_val_end)
            ].reset_index(drop=True),
        }
        r2_splits[sid] = {
            "train": stock_df[stock_df["date"] <= t_train_end_r2].reset_index(drop=True),
            "test": stock_df[
                (stock_df["date"] >= t_test_start) & (stock_df["date"] <= t_test_end)
            ].reset_index(drop=True),
        }

    # 僅在異常時印出單行提示，不洗版
    if total_y_mismatch > 0:
        print(f"[警告] CSV 內建 y 與 (adj_close > adj_open) 有 {total_y_mismatch} 筆不一致，目前使用重算後的 y。")
    if unit_warn_stocks:
        print(f"[警告] 以下股票法人買賣超佔比超過 ±1.5，請確認與成交股數單位是否一致：{unit_warn_stocks[:10]}")

    return r1_splits, r2_splits