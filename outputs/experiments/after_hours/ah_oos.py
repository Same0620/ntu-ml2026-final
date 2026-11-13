"""Out-of-sample: rule fixed on 2024, tested 2025-01..2026-11-12."""
import sys
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from residual_check import nw_t
AH = "outputs/experiments/after_hours/data/"
T = pd.read_csv(AH + "ah_table.csv", parse_dates=["date"]).set_index("date")
# full-sample regression with NW t (descriptive)
for t in ("NQ=F", "TSM", "NVDA"):
    D = T.dropna(subset=[t, "m", "gap"])
    X = np.column_stack([np.ones(len(D)), D[t], D["gap"]]); y = D["m"].to_numpy()
    b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b; n = len(y)
    S = sum((1 - L / 6) * ((X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]) + ((X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])).T) for L in range(1, 6)) + (X * e[:, None]).T @ (X * e[:, None])
    Xi = np.linalg.inv(X.T @ X); se = np.sqrt(np.diag(Xi @ S @ Xi))
    print(f"{t:5s} m ~ after-hours + gap: after-hours {b[1]:+.3f} (t {b[1] / se[1]:+.1f}), gap {b[2]:+.3f} (t {b[2] / se[2]:+.1f})")
print()
tr = T.index < "2025-01-01"; te = ~tr
def evaluate(name, sig):
    """bet all-in in sign(sig) on days with |sig| >= 90th pct of 2024; report test period."""
    s = sig.dropna()
    thr = s[s.index < "2025-01-01"].abs().quantile(0.9)
    bet = s[(s.abs() >= thr) & (s.index >= "2025-01-01")]
    pay = np.sign(bet) * T.loc[bet.index, "m"]
    ex = pay[pay.index < "2026-11-01"]
    n_test = (s.index >= "2025-01-01").sum()
    print(f"  {name:34s} bet days {len(pay):3d}/{n_test}: same way {(pay > 0).mean():.0%}, {1e4 * pay.mean():+5.0f} bps/bet day "
          f"(t {pay.mean() / pay.std() * np.sqrt(len(pay)):+.2f}); without Nov 2026 {1e4 * ex.mean():+5.0f} (t {ex.mean() / ex.std() * np.sqrt(len(ex)):+.2f}, {len(ex)} days)")
    return thr
print("TEST 2025-01..2026-11-12, thresholds and slopes fixed on 2024:")
evaluate("gap fade only (-gap)", -T["gap"])
evaluate("US cash close reversal (-Nasdaq day)", -T["us_cash"])
for t in ("NQ=F", "TSM", "NVDA"):
    D = T.dropna(subset=[t, "gap"])
    k = np.polyfit(D.loc[D.index < "2025-01-01", t], D.loc[D.index < "2025-01-01", "gap"], 1)[0]
    evaluate(f"after-hours {t} only", T[t])
    evaluate(f"{t} unpriced (k={k:.2f} from 2024)", k * T[t] - T["gap"])
# combined: regression fitted on 2024 only
D = T.dropna(subset=["TSM", "NVDA", "gap", "m"])
cols = ["TSM", "NVDA", "gap"]
Xtr = np.column_stack([np.ones(tr[T.index.isin(D.index)].sum())] + [D.loc[D.index < "2025-01-01", c] for c in cols])
b = np.linalg.lstsq(Xtr, D.loc[D.index < "2025-01-01", "m"], rcond=None)[0]
pred = pd.Series(np.column_stack([np.ones(len(D))] + [D[c] for c in cols]) @ b, index=D.index) - b[0]
print(f"  regression on 2024: m ~ {b[1]:+.3f} TSM {b[2]:+.3f} NVDA {b[3]:+.3f} gap")
evaluate("TSM+NVDA+gap regression (2024 fit)", pred)
pred.rename("pred").to_csv(AH + "pred_combined.csv")
