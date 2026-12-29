"""LaTeX table of the decision rules for every ranker (tables/mix_grid_all.csv, mix_grid_contest.csv, decision*.csv; no number typed by hand)."""
import os

import pandas as pd

os.environ["MIX_END"] = "2026-10-31"
from common import HERE, ROOT, daily, nw_t, panel
from mix import RANKERS, load

T = HERE / "tables"
g, c = pd.read_csv(T / "mix_grid_all.csv"), pd.read_csv(T / "mix_grid_contest.csv")
d, dc = pd.read_csv(T / "decision.csv").set_index("rule"), pd.read_csv(T / "decision_contest.csv").set_index("rule")
B, K = g.pivot(index="cut", columns="ranker", values="bps"), c.pivot(index="cut", columns="ranker", values="bps")
C, KC = g[g["ranker"] == "lgbm_bag"].set_index("cut"), c[c["ranker"] == "lgbm_bag"].set_index("cut")
n1 = lambda v: f"${v:.1f}$"                                # noqa: E731
CUTS = [("default", r"\textbf{Beta-neutral with cap (default)}"), ("25/25", "25/25 split"), ("ridge", "Ridge picks the cut"), ("LightGBM", "LightGBM picks the cut"),
        ("network", "Small neural net picks the cut"), ("neighbours", "50 most similar days pick the cut"), ("market model", "LightGBM forecasts the market")]
rec = pd.read_csv(T / "recency_all.csv").set_index(["window", "rule"])
ONLY = [("cut_rawridge", "Count from a raw-return ridge"), ("cut_curve", "Ridge learns the whole curve"), ("binary_mv (lambda 300)", r"Joint signs, $\lambda=300$")]


def tail(sd, worst, diff, t, contest):
    return f" & {sd:.0f} & ${worst:.0f}$ & " + ("--" if diff == 0 else f"${diff:+.1f}$ (${t:.1f}$)") + f" & ${contest:.1f}$"


rows = [name + "".join(" & " + (r"\textbf{%.1f}" % B.loc[k, r] if round(B.loc[k, r], 1) == round(B.to_numpy().max(), 1) else n1(B.loc[k, r])) for r in RANKERS)
        + tail(C.loc[k, "sd"], C.loc[k, "worst"], C.loc[k, "diff"], C.loc[k, "t"], KC.loc[k, "bps"]) for k, name in CUTS]
dash = " & & $%.1f$ & & & & "
rows += [name + dash % d.loc[k, "bps"] + tail(d.loc[k, "sd"], d.loc[k, "worst"], d.loc[k, "vs_default"], d.loc[k, "vs_t"], dc.loc[k, "bps"])[3:] for k, name in ONLY]
r0 = rec.loc[("2023-Oct 26", "cut_recency")]
rows.append("Count from the ridge that follows the market" + dash % r0["bps"] + tail(r0["sd"], r0["worst"], r0["diff"], r0["t"], rec.loc[("contest", "cut_recency"), "bps"])[3:])
day = panel()[3]
p = load("lgbm_bag")
x, ref = daily(p, "gated_up_cap", day).loc["2023":], daily(p).loc["2023":]
st = pd.read_csv(T / "stages.csv")
gate = st[(st["mode"] == "static") & (st["stage"] == "stage2") & (st["rule"] == "gated_up_cap") & (st["name"] == "lgbm_bag")]["bps"].iloc[0]
rows.append("Default + market gate" + dash % x.mean() + tail(x.std(), x.min(), (x - ref).mean(), nw_t(x - ref), gate)[3:])
tex = r"""\begin{tabular}{@{}l rrrrr@{\hspace{12pt}}rrrr@{}}\toprule
& \multicolumn{5}{c}{Backtest 2023--26, who ranks:} & \multicolumn{4}{c}{With C ranking:}\\\cmidrule(lr){2-6}\cmidrule(l){7-10}
Who cuts & A & C & D & Attention & A+C+D & sd & worst day & vs default ($t$) & contest\\\midrule
""" + "\\\\\n".join(rows[:7]) + "\\\\\\midrule\n" + "\\\\\n".join(rows[7:12]) + "\\\\\\bottomrule\n\\end{tabular}\n"
(ROOT / "reports/final_report/table_rules.tex").write_text(tex, encoding="utf-8", newline="\n")
print(tex)
