"""Phoenix diagnostics (vendored from ultra_foundry phoenix_tpe_gp/mining/diagnostics.py); only
numeric_summary, used by pool.py event payloads, is kept."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def numeric_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if not len(array):
        return {"count": 0, "min": None, "p25": None, "median": None,
                "mean": None, "p75": None, "p90": None, "p95": None, "max": None}
    return {
        "count": int(len(array)),
        "min": float(array.min()),
        "p25": float(np.quantile(array, .25)),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p75": float(np.quantile(array, .75)),
        "p90": float(np.quantile(array, .90)),
        "p95": float(np.quantile(array, .95)),
        "max": float(array.max()),
    }
