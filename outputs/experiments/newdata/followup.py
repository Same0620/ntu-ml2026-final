"""Follow-up to the new-data test (Nov 15). Run from the repo root after `newdata_check.py test`:

    python outputs/experiments/newdata/followup.py

1. The pre-registered control alarm (notes section 3): "if a control shows E above 0.01 with t
   above 2, the control set is missing a slow stock characteristic and the whole comparison needs
   rethinking". Exact daily E and NW t of the three valuation controls (PB, PE, dividend yield).
2. Robustness (not a new pass/fail test): the P2 composite's excess E when the valuation levels are
   also regressed out, per day, next to F0099 and the control models. If P2 holds, its signal is not
   a valuation characteristic in disguise.
Uses the redundancy slopes b saved by the test (test.json). Writes followup.json.
"""
import json
import sys

sys.path.insert(0, "scripts")
import _setup  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.core.factors import FactorStore, zrank  # noqa: E402
from residual_check import Beyond, nw_t  # noqa: E402
from newdata_check import OUT, YEARS  # noqa: E402

lib = pd.read_csv(OUT / "hypotheses.csv")
res = json.loads((OUT / "test.json").read_text())
b = {int(k): v for k, v in res["redundancy_b"].items()}
store = FactorStore(vintage="report_resid")
idx = store.r.index
rows = np.asarray((idx >= "2021-01-01") & (idx <= "2023-12-31"))
yr = np.asarray(idx[rows].year)


def frames(family_is_control):
    items = [(r.name, r.formula, int(r.sign)) for r in lib.itertuples() if (r.family == "control") == family_is_control]
    return {name: store.compute(formula) * sign for name, formula, sign in items}


def excess(ev, frame):
    _, _, s, r = ev(frame)
    return np.array([r[i] - b[yr[i]] * s[i] for i in range(len(r))]), r


def summary(E):
    out = {"pooled": float(np.nanmean(E)), "pooled_t": nw_t(E)}
    for y in YEARS:
        k = yr == y
        out[str(y)] = float(np.nanmean(E[k]))
        out[f"{y}_t"] = nw_t(E[k])
    return out


ev = Beyond(store, rows)
controls, newdata = frames(True), frames(False)
out = {"controls": {}}
print("1. control alarm: excess E of each valuation control (alarm if E > 0.01 with t > 2)")
for name, f in controls.items():
    E, _ = excess(ev, f)
    s = summary(E)
    out["controls"][name] = s
    alarm = any(s[str(y)] > 0.01 and s[f"{y}_t"] > 2 for y in YEARS) or (s["pooled"] > 0.01 and s["pooled_t"] > 2)
    print(f"  {name:14s} pooled {s['pooled']:+.4f} (t {s['pooled_t']:+.2f}) | "
          + " | ".join(f"{y} {s[str(y)]:+.4f} (t {s[f'{y}_t']:+.2f})" for y in YEARS) + ("  <- ALARM" if alarm else ""))
    s["alarm"] = bool(alarm)
out["alarm"] = any(v["alarm"] for v in out["controls"].values())

# the P2 composite: equal-weight mean of the 46 columns' daily z-ranks (as in newdata_check.test)
Z = np.stack([zrank(f)[0] for f in newdata.values()], axis=2).mean(axis=2)
comp = pd.DataFrame(Z, index=idx, columns=store.r.columns).where(Z != 0)
E0, _ = excess(ev, comp)
ev2 = Beyond(store, rows)
for name in ("ctl_div_yield", "ctl_pe", "ctl_pb"):
    z, _ = zrank(controls[name])
    ev2.B.append((np.nan_to_num(z[rows]), np.ones_like(z[rows], dtype=bool)))   # missing PE -> 0, keeps the sample
E2, _ = excess(ev2, comp)
out["P2_as_tested"], out["P2_valuation_also_out"] = summary(E0), summary(E2)
print("\n2. P2 composite excess E (rule: pooled >= 0.015, t >= 2.5, > 0 every year)")
for label, s in (("as tested", out["P2_as_tested"]), ("valuation levels also regressed out", out["P2_valuation_also_out"])):
    print(f"  {label:36s} pooled {s['pooled']:+.4f} (t {s['pooled_t']:+.2f}) | "
          + " | ".join(f"{y} {s[str(y)]:+.4f}" for y in YEARS))
(OUT / "followup.json").write_text(json.dumps(out, indent=1, default=float))
