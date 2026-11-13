"""Ridge on the daily ranks of the factor pool's stock factors (data/factors/<pool>/).

Deterministic (no seeds), so comparing two pools with it measures the pools, not training
noise; scripts/compare_miners.py uses it next to the LightGBM bag.
"""
from functools import partial

from src.methods.ridge.method import RidgeMethod


class FactorRidge(RidgeMethod):
    inputs = "factors"


VARIANTS = {"fridge_res": partial(FactorRidge, target="r_res")}            # live pool


def _pool_variant(pool):
    cls = type(f"FactorRidge_{pool}", (FactorRidge,), {"vintage": pool})
    return partial(cls, target="r_res")


VARIANTS["fridge_res_report"] = _pool_variant("report")
from src.core.factors import ROOT as _FACTORS  # noqa: E402
for _d in sorted(_FACTORS.glob("*")) if _FACTORS.exists() else []:
    if (_d / "registry.csv").exists() and _d.name not in ("live", "report"):
        VARIANTS[f"fridge_{_d.name}"] = _pool_variant(_d.name)
