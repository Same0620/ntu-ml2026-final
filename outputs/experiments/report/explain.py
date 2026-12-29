"""What the models use, and how fit time grows.

    python explain.py importance     # share of each input family: ridge |coef|, LightGBM SHAP; top inputs
    python explain.py scaling        # fit time on 25 / 50 / 100% of the training rows (run on an idle machine)
"""
import sys
import time

import numpy as np
import pandas as pd

from common import HERE, STAGE2, panel
from models import PANEL, factories
from src.core.features import GLOBAL_FEATS

FAMILY = [
    ("Long-run day/night tendency", ("intra_mean_60", "intra_mean_250", "intra_mean_500", "gap_mean_60",
                                     "gap_mean_250", "intra_minus_gap_250", "up_rate_20")),
    ("Recent returns, momentum", ("r_intra", "r_gap", "r_cc", "mom_5", "mom_10", "mom_20", "intra_mean_5",
                                    "intra_mean_20", "gap_mean_5", "gap_mean_20", "mom_60")),
    ("Institutional flows, holdings", ("foreign_net", "trust_net", "dealer_self_net", "dealer_hedge_net", "foreign_hold")),
    ("Volatility and candle shape", ("range", "upper_shadow", "lower_shadow", "close_pos", "vol_20", "vol_60",
                                     "vol_ratio", "atr_n")),
    ("Volume and liquidity", ("log_vol_rel", "log_trades_rel", "log_turnover")),
    ("Technical indicators", ("rsi", "macd_n", "bb_pos", "sma_dev")),
    ("Beta and US exposure", ("beta_", "us_exp")),
]


def family(c):
    if c in GLOBAL_FEATS:
        return "Market-wide inputs"
    c = c.removeprefix("xs_")
    for f, names in FAMILY:                                   # exact names first, then prefixes
        if c in names:
            return f
    for f, names in FAMILY:
        if any(c.startswith(n) for n in names):
            return f
    raise KeyError(c)


def importance():
    df, feats, sids, _ = panel()
    tr = df[df["date"] < STAGE2[0]]
    te = df[(df["date"] >= "2025-11-16") & (df["date"] < STAGE2[0]) & df["sid"].isin(sids)]
    ridge = factories()["ridge_res"]().fit(tr, feats)
    # ranks share one scale (sd about 0.29), so |coef| x sd is the size of an input's effect in return units
    w = pd.Series(1e4 * ridge.m.coef_, ridge.cols) * tr[ridge.cols].std()
    lg = factories()["lgbm_bag"]().fit(tr, feats)
    phi = sum(m.predict(te[lg.cols], pred_contrib=True)[:, :-1] for m in lg.ms) / len(lg.ms)
    shap = pd.Series(1e4 * np.abs(phi).mean(0), lg.cols)
    fam = pd.DataFrame({"ridge": w.abs().groupby(family).sum(), "lgbm": shap.groupby(family).sum(),
                        "inputs": pd.Series(1, lg.cols).groupby(family).sum()}).fillna(0)
    fam["ridge_share"], fam["lgbm_share"] = 100 * fam["ridge"] / fam["ridge"].sum(), 100 * fam["lgbm"] / fam["lgbm"].sum()
    fam.sort_values("lgbm_share", ascending=False).to_csv(HERE / "tables" / "importance_family.csv", float_format="%.3f")
    print(fam.sort_values("lgbm_share", ascending=False).round(2).to_string())
    pd.DataFrame({"ridge_bps_per_sd": w, "lgbm_mean_abs_shap_bps": shap}).to_csv(HERE / "tables" / "importance_inputs.csv", float_format="%.3f")
    print("\nridge, effect of +1 sd of rank (bps):\n", w.reindex(w.abs().sort_values(ascending=False).index).head(12).round(2).to_string())
    print("\nLightGBM, mean |SHAP| (bps):\n", shap.sort_values(ascending=False).head(12).round(2).to_string())


def scaling():
    rows = []
    for n in ("ridge_res", "fridge", "lgbm_bag", "mlp_mse"):
        df, feats, sids, _ = panel(PANEL.get(n, "features"))
        tr = df[df["date"] < STAGE2[0]]
        dates = np.sort(tr["date"].unique())
        te = tr[tr["date"] == dates[-1]]
        factories()[n]().fit(tr[tr["date"] >= dates[int(.95 * len(dates))]], feats).predict(te, feats)      # warm-up, not counted
        for share in (0.25, 0.5, 1.0):
            x = tr[tr["date"] >= dates[int((1 - share) * len(dates))]]
            fit, pred = [], []
            for _ in range(5 if n in ("ridge_res", "fridge") else 2):
                t0 = time.perf_counter()
                m = factories()[n]().fit(x, feats)
                t1 = time.perf_counter()
                m.predict(te, feats)
                fit.append(t1 - t0)
                pred.append(1e3 * (time.perf_counter() - t1))
            rows.append(dict(model=n, share=share, rows=len(x), fit_s=np.median(fit), predict_ms=np.median(pred)))
            print({k: v if isinstance(v, str) else round(float(v), 3) for k, v in rows[-1].items()}, "spread", round(max(fit) - min(fit), 3), flush=True)
    pd.DataFrame(rows).to_csv(HERE / "tables" / "scaling.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    dict(importance=importance, scaling=scaling)[sys.argv[1]]()
