"""Our FactorStore -> the DataBundle shape Phoenix's evaluator expects.

Replaces Phoenix's mining/data.py (parquet loader, adjusted prices, 5-day target):
* fields      store.fields.aligned(fid): date x stock on the Taiwan calendar, 100
              stocks, row t = known before 09:00 on day t
* target      store.r_res of the SAME row (market-adjusted open->close of day t);
              no extra entry lag, horizon 1 day. Default mode "pool_residual": the part
              of r_res that the current stock pool (incl. the fixed effect F0099) does not
              explain that day, i.e. what the admission gate's incremental IC measures;
              mode "r_res" uses r_res itself
* masks       Phoenix's listing rule (traded on each of the previous 5 days) and
              liquidity rule (previous day's traded value >= 20M TWD), applied to the
              aligned fields; Phoenix's limit-up-at-entry exclusion is dropped (our
              score counts every stock every day)
* splits      only the mining period (store.mask["train"]): Phoenix's "train" = its
              first part, Phoenix's "validation" = its last `validation_years` years;
              our validation/test years are never loaded into the evaluator
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.core.factors import WARMUP_END


@dataclass(frozen=True)
class DateRange:
    start: pd.Timestamp
    end: pd.Timestamp

    def mask(self, index):
        return np.asarray((index >= self.start) & (index <= self.end))


@dataclass
class StoreBundle:
    fields: dict
    target_return: pd.DataFrame
    evaluation_mask: pd.DataFrame
    splits: dict
    gate_rows: np.ndarray
    base_z: np.ndarray
    base_v: np.ndarray
    target_z: np.ndarray
    target_v: np.ndarray
    mining: DateRange
    pool_zv: list          # (z, valid) of each stock-pool factor, for the permutation gate
    extra_base: list = ()  # (z, valid) of further baselines (the pool's control model), always regressed out

    def split_mask(self, name):
        dates = self.splits[name].mask(self.target_return.index)
        return self.evaluation_mask & pd.DataFrame(np.broadcast_to(dates[:, None], self.target_return.shape),
                                                   index=self.target_return.index,
                                                   columns=self.target_return.columns)


def inner_splits(store, validation_years=1):
    """Phoenix's train/validation layout inside our mining period (host_adapter._date_layout)."""
    start, end = (pd.Timestamp(x) for x in store.periods["train"])
    idx = store.r.index
    mining = idx[store.mask["train"]]
    start, end = max(start, mining.min()), min(end, mining.max())
    validation_start = (end + pd.Timedelta(days=1)) - pd.DateOffset(years=validation_years)
    train_end = validation_start - pd.Timedelta(days=1)
    return {"train": DateRange(start, pd.Timestamp(train_end)),
            "validation": DateRange(pd.Timestamp(validation_start), end)}, DateRange(start, end)


def pool_residual(store, target, keep, min_stocks=15):
    """r_res minus what the current stock pool explains on the same day.

    Per day: OLS of r_res across stocks on the z-ranked pool factors (incl. the fixed
    effect F0099) and a constant; the residual is the target. Pool factor values are known
    before the open; the fit uses only that day's cross-section (no other day)."""
    regs = [store._zr(fid) for fid in store.pool("stock")] + store.baselines()[1:]   # + control model
    Z = [(z[keep], v[keep]) for z, v in regs]
    y = target.to_numpy(dtype=float)
    out = np.full_like(y, np.nan)
    for t in range(len(y)):
        ok = np.isfinite(y[t])
        cols = [z[t] for z, v in Z if v[t].sum() >= min_stocks]
        for z, v in Z:
            if v[t].sum() >= min_stocks:
                ok &= v[t]
        if ok.sum() < min_stocks:
            continue
        A = np.column_stack([c[ok] for c in cols] + [np.ones(ok.sum())])
        coef, *_ = np.linalg.lstsq(A, y[t, ok], rcond=None)
        out[t, ok] = y[t, ok] - A @ coef
    return pd.DataFrame(out, index=target.index, columns=target.columns)


def build_bundle(store, field_ids, validation_years=1, min_listing=5, min_value=20_000_000,
                 target_mode="pool_residual"):
    splits, mining = inner_splits(store, validation_years)
    # Rows after the mining period are cut off: validation/test rows never reach the
    # evaluator (operators only look back, so the kept rows are unaffected).
    keep = np.asarray(store.r.index <= mining.end)
    idx = store.r.index[keep]

    def rows(frame):
        return frame.reindex(index=store.r.index, columns=store.sids)[keep]

    fields = {fid: rows(store.fields.aligned(fid)) for fid in field_ids}
    close, value = rows(store.fields.aligned("F0004")), rows(store.fields.aligned("F0007"))
    listing = close.notna().astype(np.int8).rolling(min_listing, min_periods=min_listing).sum().eq(min_listing)
    liquid = value.ge(min_value)
    target = rows(store.r_res)
    if target_mode == "pool_residual":
        target = pool_residual(store, target, keep)
    elif target_mode != "r_res":
        raise ValueError(f"unknown target mode {target_mode!r}")
    inside = pd.DataFrame(np.broadcast_to(mining.mask(idx)[:, None], target.shape),
                          index=idx, columns=target.columns)
    evaluation = listing & liquid & target.replace([np.inf, -np.inf], np.nan).notna() & inside
    return StoreBundle(
        fields=fields, target_return=target.where(inside), evaluation_mask=evaluation,
        splits=splits, gate_rows=np.asarray(idx > WARMUP_END),
        base_z=store.bz[keep], base_v=store.bv[keep], target_z=store.tz[keep], target_v=store.tv[keep],
        mining=mining, pool_zv=[(z[keep], v[keep]) for z, v in (store._zr(f) for f in store.pool("stock"))],
        extra_base=[(z[keep], v[keep]) for z, v in store.baselines()[1:]],
    )
