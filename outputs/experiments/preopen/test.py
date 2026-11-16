"""Pre-open market signals -> all 1s / all 0s bet: dev fit (2005-19), frozen, one look at the test
windows, plus the descriptive checks. The design is pre-registered in README.md.

Run from the repo root (after fetch.py and fetch.py stocks):
    python outputs/experiments/preopen/test.py
Writes frozen.json, results.json, test_daily.csv in this folder.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.core import paths                      # noqa: E402
from src.core.data import load_info             # noqa: E402
from residual_check import nw_t                 # noqa: E402

D = HERE / "data"
SIG = ["ndx", "sox_x", "vix", "nk_gap", "ks_gap", "tw_5d", "m_prev"]
DEV = ("2005-01-03", "2019-12-31")
TEST = ("2020-01-02", "2026-11-13")
PAIRED = ("2022-01-03", "2026-10-30")
NOV16 = pd.Timestamp("2026-11-16")


def daily(t):
    return pd.read_csv(D / f"daily_{t}.csv", parse_dates=["date"]).set_index("date")


def targets():
    """m from the Yahoo proxy (today's 50, listed ones) and from our data (the score's r)."""
    top50 = [str(s) for s in load_info(paths.LIVE)["Top50@Y"]]
    yoc = pd.DataFrame({s: (lambda d: d.close / d.open - 1)(pd.read_csv(D / f"stock_{s}.csv", parse_dates=["date"]).set_index("date"))
                        for s in top50})
    cols = open(paths.LIVE / "market" / "2330.csv", encoding="utf-8").readline().strip().split(",")
    ours = pd.DataFrame({s: (lambda d: d[cols[1]] / d[cols[2]] - 1)(
        pd.read_csv(paths.LIVE / "market" / f"{s}.csv", parse_dates=[cols[0]]).set_index(cols[0])) for s in top50})
    return yoc, ours.mean(axis=1)


def signals(tw_dates, m_prev_src):
    """The 7 signals for each Taiwan date (README, 'Signals')."""
    ix, sox, vix = daily("IXIC"), daily("SOX"), daily("VIX")
    us = ix.index
    ndx_r = ix.close.pct_change()
    sox_r = sox.close.reindex(us).pct_change()
    vix_r = np.log(vix.close.reindex(us)).diff()
    pos = us.searchsorted(tw_dates) - 1                          # last US date strictly before t
    u = pd.Series(us[np.clip(pos, 0, None)], index=tw_dates)
    new_us = u != u.shift(1)                                     # a new US session since Taiwan's previous one
    out = pd.DataFrame(index=tw_dates)
    out["ndx"] = np.where(new_us, ndx_r.reindex(u).to_numpy(), 0.0)
    out["sox_x"] = np.where(new_us, (sox_r - ndx_r).reindex(u).to_numpy(), 0.0)
    out["vix"] = np.where(new_us, vix_r.reindex(u).to_numpy(), 0.0)
    for name, t in (("nk_gap", "N225"), ("ks_gap", "KS11")):
        a = daily(t)
        gap = a.open / a.close.shift(1) - 1
        out[name] = gap.reindex(tw_dates).fillna(0.0).to_numpy()   # closed on t (or no open) -> 0
    tw = daily("TWII").close.reindex(tw_dates)
    out["tw_5d"] = (tw.shift(1) / tw.shift(6) - 1).to_numpy()
    out["m_prev"] = m_prev_src.reindex(tw_dates).shift(1).to_numpy()
    out["us_date"] = u.to_numpy()
    return out


def main():
    yoc, m_ours = targets()
    twii = daily("TWII").index
    n_ok = yoc.notna().sum(axis=1).reindex(twii).fillna(0)
    tw_dates = twii[(twii >= "2004-03-01") & (n_ok >= 30).to_numpy()]
    m_proxy = yoc.mean(axis=1).reindex(tw_dates)
    # target / m_prev source: the proxy before 2020, our data from 2020 (README clarification)
    m = pd.concat([m_proxy[m_proxy.index < "2020-01-01"], m_ours[(m_ours.index >= "2020-01-01")]]).sort_index()
    m = m[~m.index.duplicated()]
    dates = m.index.intersection(tw_dates.union(m_ours.index)).sort_values()
    X = signals(dates, m)
    X["m"] = m.reindex(dates)
    X = X.dropna(subset=SIG + ["m"])

    # ---------------- dev: fit and freeze ----------------
    dev = X.loc[DEV[0]:DEV[1]]
    lo, hi = dev[SIG].quantile(0.01), dev[SIG].quantile(0.99)
    w = lambda Z: Z[SIG].clip(lo, hi, axis=1)
    mu, sd = w(dev).mean(), w(dev).std()
    z = lambda Z: (w(Z) - mu) / sd
    Zd = z(dev).to_numpy()
    A = np.column_stack([np.ones(len(Zd)), Zd])
    coef, *_ = np.linalg.lstsq(A, dev["m"].to_numpy(), rcond=None)
    resid = dev["m"].to_numpy() - A @ coef
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * resid.var(ddof=A.shape[1]))
    b = coef[1:]
    mh_dev = Zd @ b
    thr = float(np.quantile(np.abs(mh_dev), 0.90))
    r2 = 1 - resid.var() / dev["m"].var()
    frozen = {"dev": DEV, "n_dev": len(dev), "signals": SIG, "winsor_lo": lo.to_dict(), "winsor_hi": hi.to_dict(),
              "mean": mu.to_dict(), "sd": sd.to_dict(), "intercept": float(coef[0]), "b": dict(zip(SIG, b.tolist())),
              "threshold": thr, "dev_r2": float(r2)}
    (HERE / "frozen.json").write_text(json.dumps(frozen, indent=2))
    print(f"dev {dev.index[0].date()}..{dev.index[-1].date()}: {len(dev)} days, R2 {r2:.4f}, threshold |m_hat| > {1e4 * thr:.1f} bps")
    print("  b (bps per 1 sd):", {k: round(1e4 * v, 2) for k, v in zip(SIG, b)})
    print("  t:", {k: round(v, 1) for k, v in zip(SIG, b / se[1:])})
    bd = np.abs(mh_dev) > thr
    zdev = np.sign(mh_dev[bd]) * dev["m"].to_numpy()[bd]
    print(f"  dev bet days (in sample): {bd.sum()}, right {(zdev > 0).mean():.0%}, {1e4 * zdev.mean():+.1f} bps per bet day")

    # ---------------- the one test look ----------------
    T = X.loc[TEST[0]:TEST[1]].copy()
    T = T[T.index != NOV16]
    T["m_hat"] = z(T).to_numpy() @ b
    T["bet"] = np.where(T["m_hat"].abs() > thr, np.sign(T["m_hat"]), 0.0)
    T["pnl"] = T["bet"] * T["m"]
    res = {"frozen": frozen}

    def legs(S, label):
        rows = {}
        for name, k in (("all bets", S.bet != 0), ("all-1s leg", S.bet > 0), ("all-0s leg", S.bet < 0)):
            p = S.loc[k, "pnl"]
            rows[name] = {"days": int(k.sum()), "right": float((p > 0).mean()) if len(p) else np.nan,
                          "bps per bet day": float(1e4 * p.mean()) if len(p) else np.nan,
                          "t": float(p.mean() / p.std() * np.sqrt(len(p))) if len(p) > 2 else np.nan}
        print(f"\n{label}: {len(S)} days, bet on {int((S.bet != 0).sum())} ({(S.bet != 0).mean():.1%})")
        print(pd.DataFrame(rows).T.round(3).to_string())
        return rows

    res["market_test"] = {"all": legs(T, f"market-level test {T.index[0].date()}..{T.index[-1].date()}"),
                          "2020-22": legs(T.loc[:"2022-12-31"], "2020-22"),
                          "2023-26": legs(T.loc["2023-01-01":], "2023-26")}
    res["market_test"]["corr_mhat_m"] = float(T["m_hat"].corr(T["m"]))
    res["market_test"]["corr_by_year"] = T.groupby(T.index.year).apply(lambda g: g["m_hat"].corr(g["m"])).round(3).to_dict()
    print("corr(m_hat, m) test:", round(res["market_test"]["corr_mhat_m"], 3), "| by year", res["market_test"]["corr_by_year"])

    # paired vs the current default (gated_up_cap = 'ones-only')
    dflt = pd.read_csv(paths.OUTPUTS / "experiments" / "cap_vs_g90" / "backtest_daily.csv", parse_dates=["date"]).set_index("date")["ones-only"]
    P = T.loc[PAIRED[0]:PAIRED[1], ["m", "bet", "pnl"]].join(dflt.rename("default"), how="inner")
    P["new"] = np.where(P["bet"] != 0, P["pnl"], P["default"])
    P["diff"] = P["new"] - P["default"]
    g = {"days": len(P), "bet days": int((P.bet != 0).sum()),
         "default bps/day": float(1e4 * P["default"].mean()), "new bps/day": float(1e4 * P["new"].mean()),
         "gain bps/day": float(1e4 * P["diff"].mean()), "gain NW t": nw_t(P["diff"].to_numpy()),
         "gain from 1s bets": float(1e4 * P.loc[P.bet > 0, "diff"].sum() / len(P)),
         "gain from 0s bets": float(1e4 * P.loc[P.bet < 0, "diff"].sum() / len(P)),
         "gain by year": (1e4 * P["diff"].groupby(P.index.year).mean()).round(2).to_dict(),
         "sd default / new (bps)": [float(1e4 * P["default"].std()), float(1e4 * P["new"].std())]}
    for k, col in (("default", "default"), ("new", "new")):
        tot = P[col].rolling(28).sum().dropna()
        g[f"28-session {k}: mean / sd / P(<0)"] = [float(tot.mean()), float(tot.std()), float((tot < 0).mean())]
    tot_d, tot_n = P["default"].rolling(28).sum().dropna(), P["new"].rolling(28).sum().dropna()
    g["28-session P(new beats / loses to default)"] = [float((tot_n > tot_d + 1e-12).mean()), float((tot_n < tot_d - 1e-12).mean())]
    res["paired"] = g
    print(f"\npaired vs default (gated_up_cap) {P.index[0].date()}..{P.index[-1].date()}:")
    for k, v in g.items():
        print(f"  {k}: {np.round(v, 4) if isinstance(v, (float, list)) else v}")

    ok1 = g["gain bps/day"] >= 1 and g["gain NW t"] >= 2
    ok2 = all(res["market_test"][p]["all bets"]["bps per bet day"] > 0 for p in ("2020-22", "2023-26"))
    ok3 = res["market_test"]["all"]["all-0s leg"]["bps per bet day"] > 0
    res["decision"] = {"gain >= 1 bp & t >= 2": bool(ok1), "bet P&L > 0 in both halves": bool(ok2),
                       "all-0s leg > 0": bool(ok3), "adopt": bool(ok1 and ok2 and ok3)}
    print("\nDECISION:", res["decision"])

    # ---------------- Nov 16 (excluded above) ----------------
    # our data may have no Nov 16 row yet: signals on the full calendar (tw_5d needs 6 lags); m from Yahoo
    n16 = signals(dates.union(pd.DatetimeIndex([NOV16])), m).loc[[NOV16]]
    n16["m"] = m_ours.get(NOV16, yoc.mean(axis=1).get(NOV16, np.nan))
    zz = z(n16)
    mh16 = float(zz.to_numpy()[0] @ b)
    res["nov16"] = {"raw": n16[SIG].iloc[0].round(5).to_dict(), "z": zz.iloc[0].round(2).to_dict(),
                    "contribution bps": dict(zip(SIG, (1e4 * zz.iloc[0].to_numpy() * b).round(1).tolist())),
                    "m_hat bps": 1e4 * mh16, "threshold bps": 1e4 * thr,
                    "bet": "all 1s" if mh16 > thr else "all 0s" if mh16 < -thr else "none", "m actual (Yahoo)": float(n16["m"].iloc[0])}
    print("\nNov 16:", json.dumps(res["nov16"], indent=1, default=float))

    # ---------------- descriptive ----------------
    uni = {}
    for s in SIG:
        uni[s] = {"dev corr": float(w(dev)[s].corr(dev["m"])), "test corr": float(w(T)[s].corr(T["m"])),
                  "test 2020-22": float(w(T.loc[:"2022-12-31"])[s].corr(T.loc[:"2022-12-31", "m"])),
                  "test 2023-26": float(w(T.loc["2023-01-01":])[s].corr(T.loc["2023-01-01":, "m"]))}
    res["univariate"] = uni
    print("\nunivariate corr with m (winsorized signals):"); print(pd.DataFrame(uni).T.round(3).to_string())

    # Asian first hour (best case: bar 08:00-09:00 Taiwan time)
    fh = {}
    mm = pd.concat([m_ours, pd.Series({NOV16: yoc.mean(axis=1).get(NOV16, np.nan)})])
    mm = mm[~mm.index.duplicated()]
    for t in ("N225", "KS11"):
        h = pd.read_csv(D / f"hourly_{t}.csv", parse_dates=["start_taipei"])
        h = h[h.start_taipei.dt.strftime("%H:%M") == "08:00"].set_index(h.start_taipei.dt.normalize()[h.start_taipei.dt.strftime("%H:%M") == "08:00"])
        fade = (h.close / h.open - 1).rename("fade")
        prevc = daily(t).close.shift(1).reindex(fade.index)
        gapfade = (h.close / prevc - 1).rename("gap+fade")
        J = pd.concat([fade, gapfade, mm.rename("m")], axis=1, join="inner").dropna()
        Jx = J[J.index != NOV16]
        q = pd.qcut(Jx["fade"], 5, labels=False)
        fh[t] = {"days": len(Jx), "from": str(Jx.index[0].date()), "corr fade": float(Jx["fade"].corr(Jx["m"])),
                 "corr gap+fade": float(Jx["gap+fade"].corr(Jx["m"])),
                 "mean m by fade quintile (bps, low->high)": (1e4 * Jx["m"].groupby(q).mean()).round(1).tolist(),
                 "share m<0 in lowest fade quintile": float((Jx.loc[q == 0, "m"] < 0).mean()),
                 "Nov 16 fade": float(J.loc[NOV16, "fade"]) if NOV16 in J.index else None}
        # does the fade add to the frozen m_hat? (descriptive, same days)
        K = Jx.join(T["m_hat"], how="inner")
        if len(K) > 50:
            A2 = np.column_stack([np.ones(len(K)), K["m_hat"], K["fade"]])
            c2, *_ = np.linalg.lstsq(A2, K["m"].to_numpy(), rcond=None)
            e2 = K["m"].to_numpy() - A2 @ c2
            se2 = np.sqrt(np.diag(np.linalg.inv(A2.T @ A2)) * e2.var(ddof=3))
            fh[t]["fade t beyond m_hat"] = float(c2[2] / se2[2])
    res["asia_first_hour"] = fh
    print("\nAsian first hour (descriptive, best case):", json.dumps(fh, indent=1))

    # TX_OI (descriptive): value dated t-1 is known before t's open
    g_ = pd.read_csv(paths.LIVE / "global" / "global_data.csv", parse_dates=["date"]).set_index("date")["TX_OI"]
    oi = pd.DataFrame({"level": g_.shift(1), "chg": g_.diff().shift(1)}).reindex(T.index)
    oi["z250"] = ((g_ - g_.rolling(250, min_periods=120).mean()) / g_.rolling(250, min_periods=120).std()).shift(1).reindex(T.index)
    O = oi.join(T["m"]).dropna()
    O = O[O.index < "2026-11-12"]                     # Nov 12-13 carried forward (TAIFEX outage)
    dec = pd.qcut(O["z250"], 10, labels=False)
    res["tx_oi"] = {"days": len(O), "corr level": float(O["level"].corr(O["m"])), "corr change": float(O["chg"].corr(O["m"])),
                    "corr z250": float(O["z250"].corr(O["m"])),
                    "mean m by z250 decile (bps, most short->most long)": (1e4 * O["m"].groupby(dec).mean()).round(1).tolist(),
                    "share m<0, most-short decile": float((O.loc[dec == 0, "m"] < 0).mean()),
                    "Nov 16 level (carried forward)": float(g_.iloc[-1]), "record low before Nov 12": float(g_[g_.index < "2026-11-12"].min())}
    print("\nTX_OI (descriptive):", json.dumps(res["tx_oi"], indent=1))

    T.to_csv(HERE / "test_daily.csv")
    (HERE / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
