"""LaTeX table of the second search, straight from the predictions (no number typed by hand)."""
import pandas as pd

from common import CACHE, HERE, ROOT, daily, nw_t

E = CACHE / "preds/explore"
t = pd.read_csv(HERE / "tables/round2.csv").set_index("idea")
LEFT = [("chart", r"Chart images, CNN \cite{jiang2023}"), ("chart_pre", r"\quad first trained on 2009--2019 charts"), ("gru", r"GRU \cite{cho2014} on 60 days of raw series"),
        ("fusion_soft", "GRU + ranks + attention in one net"), ("mirror", "Net forced to be symmetric"), ("sharpe", "Loss: mean/sd of daily scores"),
        ("mlp_pre", "MLP first trained on 2009--2019"), ("multitask", "MLP also predicts gap and size of move"), ("dro_soft", r"Trained for the worst quarter \cite{sagawa2020}"),
        ("rff_8192", r"Ridge on 8,192 random features \cite{kelly2024,rahimi2007}"), ("hier", "Ridge, every stock its own weights"), ("logit", "Weighted classifier: logistic regression"), ("mlp_clfw", r"\quad same, MLP"), ("fusion_clfw", r"\quad same, GRU + ranks + attention")]
RIGHT = [("clfw", "Weighted classifier"), ("extra8", "8 more inputs from after-close data"), ("clfw_extra8", "Both of the above"), ("similar", "Days that resemble today weigh more"),
         ("windows", "Average of 1-year, 2-year and full fits"), ("select40", "Only the 40 most used inputs"), ("extra_trees", r"Random split points \cite{geurts2006}"),
         ("linear_tree", "Linear model in every leaf"), ("kalman", "Kalman-filtered day/night tendency"), ("mirror_lgbm", "Every row also as its mirror image"), ("pairs", "Trees with 4 leaves"), ("stumps", "Trees with 2 leaves (additive)"), ("experts", "Scores of 2009--2019 models as inputs"), ("ranks_lgbm", "Daily ranks as only stock inputs")]
r1 = lambda v: round(v + 1e-9, 1) + 0.0                # no "-0.0"
sg = lambda v: f"{r1(v):+.1f}" if r1(v) else "0.0"
row = lambda k, n: f"{n} & {t.loc[k, 'bps']:.1f} & ${sg(t.loc[k, 'with_C'])}$ (${r1(t.loc[k, 'with_C_t']):.1f}$)"
body = "\\\\\n".join(row(*a) + " & " + row(*b) for a, b in zip(LEFT, RIGHT))
tex = r"""\begin{tabular}{@{}l r r@{\hspace{10pt}}l r r@{}}\toprule
Networks and linear models & alone & with C ($t$) & LightGBM ideas & alone & with C ($t$)\\\midrule
""" + body + "\\\\\\bottomrule\n\\end{tabular}\n"
(ROOT / "reports/final_report/table_second.tex").write_text(tex, encoding="utf-8", newline="\n")
print(tex)
