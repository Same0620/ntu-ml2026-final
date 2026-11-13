"""Turn a method's scores into 0/1 predictions.

Score of a day = mean((2*yhat - 1) * r): each 1 is a long and each 0 a short, open to
close. With m_t the day's average return over the 50 stocks:

    score_t = m_t * (2 * frac_up_t - 1)  +  mean((2*yhat - 1) * (r - m_t))
              \\_ bet on the market ____/    \\_ stock picking _____________/

Rules:
  balanced      top half by score -> 1, bottom half -> 0 (no net position)
  beta_neutral  best-ranked -> 1 until their summed beta is half the day's total,
                so the 1s and 0s have equal market sensitivity (no market bet)
  beta_neutral_cap  beta_neutral, then the count of 1s is kept within CAP = [18, 34] (best-ranked
                stay 1s); stops lopsided days like 11/06/2026 (14 ones on a +3.8% market day)
  ev            1 iff beta * m_hat + score > 0 (uses a market model's m_hat)
  sign          1 iff score > 0 (for methods whose score is the full return)
  gated         a market bet on confident days only: all 1s if m_hat > 0, all 0s if m_hat < 0,
                beta_neutral where m_hat == 0 (use with a gated market model, e.g. us_rev_g90)
  gated_up_cap  only the all-1s leg of gated: all 1s if m_hat > 0, beta_neutral_cap on every other
                day (no all-0s bet; outputs/experiments/cap_vs_g90/README.md)
"""
import numpy as np
import pandas as pd

RULES = ("balanced", "beta_neutral", "beta_neutral_cap", "ev", "sign", "gated", "gated_up_cap")
CAP = (18, 34)   # rule beta_neutral_cap: allowed count of 1s out of 50


def decide(test, s, m_hat, rule, target="r_rel"):
    """test: panel rows to predict; s: method scores (one per row); m_hat: market
    model output by date (only for 'ev'); target: what s estimates. -> 0/1 array.
    r = m + r_rel = beta * m + r_res, so E[r] = m_hat + s or beta * m_hat + s."""
    s = pd.Series(np.asarray(s, dtype=float), index=test.index)
    if rule == "balanced":
        rank = s.groupby(test["date"]).rank(method="first", pct=True)
        return (rank > 0.5).astype(int).to_numpy()
    if rule == "beta_neutral":
        beta = test["beta_mkt_250"].fillna(1.0).clip(0.2, 3.0)
        out = pd.Series(0, index=test.index)
        for _, idx in s.groupby(test["date"]).groups.items():
            order = s.loc[idx].sort_values(ascending=False).index
            cb = beta.loc[order].cumsum()
            out.loc[order[cb.to_numpy() <= cb.iloc[-1] / 2]] = 1
        return out.to_numpy()
    if rule == "beta_neutral_cap":
        out = pd.Series(decide(test, s, m_hat, "beta_neutral", target), index=test.index)
        for _, idx in s.groupby(test["date"]).groups.items():
            k = int(out.loc[idx].sum())
            lo, hi = round(CAP[0] * len(idx) / 50), round(CAP[1] * len(idx) / 50)
            if not lo <= k <= hi:
                order = s.loc[idx].sort_values(ascending=False).index
                out.loc[order] = 0
                out.loc[order[:min(max(k, lo), hi)]] = 1
        return out.to_numpy()
    if rule == "ev":
        beta = test["beta_mkt_250"].fillna(1.0) if target == "r_res" else 1.0
        m = test["date"].map(m_hat).fillna(0.0)     # no market view on a missing date
        return ((beta * m + s) > 0).astype(int).to_numpy()
    if rule == "sign":
        return (s > 0).astype(int).to_numpy()
    if rule == "gated":
        neutral = decide(test, s, m_hat, "beta_neutral", target)
        m = test["date"].map(m_hat).fillna(0.0).to_numpy()   # 0 = the market model has no view today
        return np.where(m > 0, 1, np.where(m < 0, 0, neutral))
    if rule == "gated_up_cap":
        capped = decide(test, s, m_hat, "beta_neutral_cap", target)
        m = test["date"].map(m_hat).fillna(0.0).to_numpy()
        return np.where(m > 0, 1, capped)
    raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")
