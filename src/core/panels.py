"""Build the training table a method asks for (Method.inputs).

  "features"  core/features.py: the original hand-coded panel (~120 inputs)
  "factors"   core/factors.py: the factor pool from data/factors/registry.csv
              (each pool factor + its daily rank for per-stock factors)
  "both"      the features panel with the pool's columns added (does mining add to it?)

Both return one row per (date, stock) with the same target columns
(r, y, r_rel, r_res, beta_mkt_250), so methods and decision rules work on either.
"""
from src.core.features import build_dataset, feature_columns

KINDS = ("features", "factors", "both")


def build_panel(kind, data_dir, sids, pred_dates=None, fresh_us=True, vintage="live"):
    """-> (panel DataFrame, list of input columns)"""
    if kind == "features":
        df = build_dataset(data_dir, sids, pred_dates=pred_dates, fresh_us=fresh_us)
        return df, feature_columns(df)
    if kind == "factors":
        from src.core.factors import FactorStore
        store = FactorStore(data_dir, extra_dates=pred_dates or (), vintage=vintage)
        if not store.pool():
            raise RuntimeError(f"the {vintage} factor pool is empty; run scripts/mine.py hand --vintage {vintage}")
        df = store.panel()
        df = df[df["sid"].isin(sids)].reset_index(drop=True)
        # CTRL / xs_CTRL: the control model's score, when the pool has one (factors.py)
        return df, [c for c in df.columns if c.startswith(("F", "xs_F")) or c in ("CTRL", "xs_CTRL")]
    if kind == "both":
        df, feats = build_panel("features", data_dir, sids, pred_dates, fresh_us)
        fdf, ffeats = build_panel("factors", data_dir, sids, pred_dates, fresh_us, vintage)
        clash = set(ffeats) & set(df.columns)
        if clash:
            raise RuntimeError(f"pool columns clash with feature columns: {sorted(clash)}")
        fdf = fdf[["date", "sid"] + ffeats].astype({"sid": df["sid"].dtype})
        df = df.merge(fdf, on=["date", "sid"], how="left")
        return df, feats + ffeats
    raise ValueError(f"unknown panel kind {kind!r}; choose from {KINDS}")
