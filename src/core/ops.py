"""Operators for factor formulas.

Every operand is a date x stock DataFrame on the Taiwan trading calendar where row t
holds what is known before 09:00 on day t (see core/fields.py). Market-wide series
are broadcast to all stocks. Operators only look backward in time (rolling windows
end at row t, delays are >= 1) or across stocks on the same row, so any formula built
from them is free of lookahead.

Window arguments are whole numbers of trading days (1..500). Rolling operators need
at least half the window (and >= 2 rows) of non-missing values.
"""
import numpy as np
import pandas as pd

EPS = 1e-12
MAX_WINDOW = 500

_GROUPS = {}   # name -> Series(sid -> group label); set by core/factors.py (e.g. "industry")


def set_groups(name, labels):
    _GROUPS[name] = labels


def _w(w):
    w = int(w)
    if not 1 <= w <= MAX_WINDOW:
        raise ValueError(f"window {w} outside 1..{MAX_WINDOW}")
    return w


def _minp(w):
    return max(2, w // 2) if w > 1 else 1


def _df(x, like):
    """Broadcast a scalar to the shape of `like`."""
    if isinstance(x, pd.DataFrame):
        return x
    return pd.DataFrame(float(x), index=like.index, columns=like.columns)


# ------------------------------------------------------------ element-wise
def add(a, b): return a + b
def sub(a, b): return a - b
def mul(a, b): return a * b


def div(a, b):
    """a / b, missing where |b| is ~0."""
    if isinstance(b, pd.DataFrame):
        return a / b.where(b.abs() > EPS)
    return a / b if abs(b) > EPS else a * np.nan


def neg(x): return -x
def abs_(x): return x.abs()
def sign(x): return np.sign(x)
def slog(x): return np.sign(x) * np.log1p(x.abs())        # signed log
def ssqrt(x): return np.sign(x) * np.sqrt(x.abs())         # signed square root
def maximum(a, b): return np.maximum(a, _df(b, a)) if isinstance(a, pd.DataFrame) else np.maximum(_df(a, b), b)
def minimum(a, b): return np.minimum(a, _df(b, a)) if isinstance(a, pd.DataFrame) else np.minimum(_df(a, b), b)


# ------------------------------------------------------------ time series (per stock, backward only)
def delay(x, d):
    d = _w(d)
    return x.shift(d)


def delta(x, d): return x - delay(x, d)
def pct(x, d): return div(x, delay(x, d)) - 1


def ts_mean(x, w): w = _w(w); return x.rolling(w, min_periods=_minp(w)).mean()
def ts_sum(x, w): w = _w(w); return x.rolling(w, min_periods=_minp(w)).sum()
def ts_std(x, w): w = _w(w); return x.rolling(w, min_periods=_minp(w)).std()
def ts_min(x, w): w = _w(w); return x.rolling(w, min_periods=_minp(w)).min()
def ts_max(x, w): w = _w(w); return x.rolling(w, min_periods=_minp(w)).max()


def ts_rank(x, w):
    """Percentile of today's value within the last w values (0..1)."""
    w = _w(w)
    return x.rolling(w, min_periods=_minp(w)).rank(pct=True)


def ts_zscore(x, w): return div(x - ts_mean(x, w), ts_std(x, w))


def _pair_moments(x, y, w):
    """Rolling means, covariance and variances computed on the SAME rows: those where
    both x and y exist (a stock's missing days must not mix with a market series)."""
    w = _w(w)
    mp = _minp(w)
    ok = x.notna() & y.notna()
    xm, ym = x.where(ok), y.where(ok)
    def mean(s):
        return s.rolling(w, min_periods=mp).mean()
    mx, my = mean(xm), mean(ym)
    cov = mean(xm * ym) - mx * my
    vx = (mean(xm * xm) - mx * mx).clip(lower=0)
    vy = (mean(ym * ym) - my * my).clip(lower=0)
    return cov, vx, vy


def ts_cov(x, y, w):
    """Rolling covariance (population) over rows where both exist."""
    return _pair_moments(x, y, w)[0]


def ts_corr(x, y, w):
    cov, vx, vy = _pair_moments(x, y, w)
    return div(cov, np.sqrt(vx * vy)).clip(-1, 1)


def ts_beta(y, x, w):
    """Rolling regression slope of y on x, over rows where both exist."""
    cov, vy, vx = _pair_moments(y, x, w)
    return div(cov, vx)


def decay_linear(x, w):
    """Weighted mean of the last w values, weights w, w-1, ..., 1 (today heaviest);
    needs at least half the window (>= 2) of actual values."""
    w = _w(w)
    num = sum((w - k) * x.shift(k).fillna(0) for k in range(w))
    den = sum((w - k) * x.shift(k).notna() for k in range(w))
    count = sum(x.shift(k).notna().astype(int) for k in range(w))
    return div(num, den.where(count >= _minp(w)))


# ------------------------------------------------------------ cross-section (same day, across stocks)
def _centered_rank(df_or_s, axis=None):
    """Rank scaled to -0.5..+0.5 (lowest..highest), 0 when only one value."""
    r = df_or_s.rank(axis=axis) if axis is not None else df_or_s.rank()
    n = df_or_s.notna().sum(axis=axis) if axis is not None else df_or_s.notna().sum()
    if axis == 1:
        return r.sub(1).div((n - 1).where(n > 1), axis=0).sub(0.5).where(r.notna()).fillna(
            pd.DataFrame(0.0, index=r.index, columns=r.columns).where(r.notna()))
    return ((r - 1) / (n - 1) - 0.5) if n > 1 else r * 0.0


def cs_rank(x): return _centered_rank(x, axis=1)
def cs_demean(x): return x.sub(x.mean(axis=1), axis=0)
def cs_mean(x): return _df(0, x).add(x.mean(axis=1), axis=0)   # the day's average, for every stock
def cs_zscore(x): return div(cs_demean(x), _df(0, x).add(x.std(axis=1), axis=0))


def _by_group(x, how, group="industry"):
    g = _GROUPS[group].reindex(x.columns)
    return x.T.groupby(g.values).transform(how).T


def ind_mean(x): return _by_group(x, "mean")              # industry average, for every member
def ind_demean(x): return x - ind_mean(x)                  # value relative to its industry
def ind_rank(x): return _by_group(x, lambda s: _centered_rank(s))


def fill0(x):
    """Missing -> 0 (for factors defined only for some stocks, e.g. those with an ADR)."""
    return x.fillna(0.0)


OPS = {
    # name: (function, number of factor inputs, number of integer window arguments)
    "fill0": (fill0, 1, 0),
    "add": (add, 2, 0), "sub": (sub, 2, 0), "mul": (mul, 2, 0), "div": (div, 2, 0),
    "neg": (neg, 1, 0), "abs": (abs_, 1, 0), "sign": (sign, 1, 0), "slog": (slog, 1, 0),
    "ssqrt": (ssqrt, 1, 0), "max": (maximum, 2, 0), "min": (minimum, 2, 0),
    "delay": (delay, 1, 1), "delta": (delta, 1, 1), "pct": (pct, 1, 1),
    "ts_mean": (ts_mean, 1, 1), "ts_sum": (ts_sum, 1, 1), "ts_std": (ts_std, 1, 1),
    "ts_min": (ts_min, 1, 1), "ts_max": (ts_max, 1, 1), "ts_rank": (ts_rank, 1, 1),
    "ts_zscore": (ts_zscore, 1, 1), "decay_linear": (decay_linear, 1, 1),
    "ts_cov": (ts_cov, 2, 1), "ts_corr": (ts_corr, 2, 1), "ts_beta": (ts_beta, 2, 1),
    "cs_rank": (cs_rank, 1, 0), "cs_demean": (cs_demean, 1, 0), "cs_mean": (cs_mean, 1, 0),
    "cs_zscore": (cs_zscore, 1, 0),
    "ind_mean": (ind_mean, 1, 0), "ind_demean": (ind_demean, 1, 0), "ind_rank": (ind_rank, 1, 0),
}
