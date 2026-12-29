"""LaTeX tables of the report that compare all approaches, from tables/team_*.csv (amendment 7).

    REPORT_PANEL=_final python -X utf8 -W ignore team_report.py     -> reports/final_report/table_team.tex, table_roles.tex
"""
import numpy as np
import pandas as pd

from common import CACHE, HERE, ROOT, STAGE2, daily

T = HERE / "tables"
OUT = ROOT / "reports" / "final_report"
M = pd.read_csv(T / "team_main.csv").set_index(["approach", "phase"])


def num(v, nd=1, sign=False):
    if pd.isna(v):
        return "--"
    t = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    if float(t) == 0:
        t = t.replace("-", "").replace("+", "")
    return "$" + t.replace("-", "-") + "$"


# key in tables/team_main.csv (the names used in the code) -> row label with the letter used in the report (README.md has the mapping)
ROWS = [("A", r"A\enspace Ridge"), ("C", r"\textbf{B\enspace LightGBM}"), ("D", r"C\enspace MLP"), None,
        ("E1", r"D1\enspace Committee, per stock"), ("E2", r"D2\enspace pooled, 3 groups"), ("E3", r"D3\enspace pooled, 1 group"),
        ("F", r"E\enspace Daily ridge"), ("F rebuild", r"E*\enspace rebuilt on the pool"), ("G", r"F\enspace Two-layer ensemble"), ("D2", r"G\enspace Bagged MLP"), None,
        ("all 0s", "all 0s")]


def main_table():
    L = [r"\begin{tabular}{@{}l rrrrr@{\hspace{7pt}}rrrrr@{\hspace{7pt}}rr@{\hspace{7pt}}rr@{\hspace{7pt}}c@{}}\toprule",
         r"& \multicolumn{5}{c}{Validation (84 days)} & \multicolumn{5}{c}{Test (29 sessions)} & \multicolumn{2}{c}{Test total $=$} & \multicolumn{2}{c}{Test total on} & 1s a day\\",
         r"\cmidrule(r{7pt}){2-6}\cmidrule(r{7pt}){7-11}\cmidrule(r{7pt}){12-13}\cmidrule(r{7pt}){14-15}",
         r"& total & sd & worst & $>$0 & acc. & total & sd & worst & $>$0 & acc. & market & $+$ picking & 26 calm & 3 crashes & val / test\\\midrule"]
    for r in ROWS:
        if r is None:
            L.append(r"\midrule")
            continue
        k, lab = r
        v, t = M.loc[(k, "val")], M.loc[(k, "test")]
        cells = [lab]
        for x in (v, t):
            cells += [num(x["total_pct"], 2), num(x["sd"], 0), num(x["worst"], 0), num(x["pos_days"], 0), num(x["acc"], 1)]
        cells += [num(t["market_pct"], 1), num(t["picking_pct"], 1), num(t["calm_pct"], 1), num(t["swan_pct"], 1)]
        cells.append("--" if pd.isna(v["n_up"]) else f"{v['n_up']:.0f} / {t['n_up']:.0f}")
        L.append(" & ".join(cells) + r" \\")
    L.append(r"\bottomrule\end{tabular}")
    (OUT / "table_team.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def roles_table():
    g = pd.read_csv(T / "mix_grid_all.csv").query("ranker == 'lgbm_bag'").set_index("cut")
    gc = pd.read_csv(T / "mix_grid_contest.csv").query("ranker == 'lgbm_bag'").set_index("cut")
    rec = pd.read_csv(T / "recency_all.csv").set_index(["window", "rule"])
    ro = pd.read_csv(T / "team_roles.csv").set_index("count_from")
    tot = lambda bps: 29 * bps / 100      # noqa: E731  bps/day over the 29 sessions -> total in %
    left = [("Fixed rule", g.loc["default"], None, gc.loc["default", "bps"]),
            ("25 ones every day", g.loc["25/25"], g.loc["25/25"], gc.loc["25/25", "bps"]),
            ("Ridge predicts the best cut", g.loc["ridge"], g.loc["ridge"], gc.loc["ridge", "bps"]),
            (r"Market forecast $\hat m$, 1 if $\beta\hat m+s>0$", g.loc["market model"], g.loc["market model"], gc.loc["market model", "bps"]),
            ("As many 1s as E* gives", rec.loc[("2023-Oct 26", "cut_recency")], rec.loc[("2023-Oct 26", "cut_recency")], rec.loc[("contest", "cut_recency"), "bps"])]
    from common import nw_t, panel
    day = panel()[3]
    wf = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob("lgbm_bag_20??-??_20??-??.pkl"))]).sort_values(["date", "sid"]).reset_index(drop=True)
    wf = wf[wf["date"] >= "2023-01-01"].reset_index(drop=True)
    d0, d1 = daily(wf), daily(wf, "gated_up_cap", day)
    st = pd.read_pickle(CACHE / "preds/static/lgbm_bag.pkl")
    s2 = st[st["date"].between(*STAGE2)].reset_index(drop=True)
    gate = daily(s2, "gated_up_cap", day, gate=STAGE2[0])
    assert abs(d0.mean() - g.loc["default", "bps"]) < 1e-6
    # the market gate is not a row of the table: the report discusses the seven approaches only (its numbers are still printed below)
    print(f"market gate in the backtest: {d1.mean():.1f} bps/day, worst {d1.min():.0f}, against the fixed rule {(d1 - d0).mean():+.1f} (t {nw_t(d1 - d0):.1f})")
    print(f"market gate in the test: {gate.sum() / 100:.2f}% = {gate.mean():.2f} bps/day (default {daily(s2).sum() / 100:.2f}%); it changed {int((gate != daily(s2)).sum())} days")
    right = [("B itself (fixed rule)", "C"), ("D1", "E1"), ("D2", "E2"), ("E*", "F rebuild"), ("F", "G"), ("G", "D2")]
    for lab, a, d, b in left:                                           # other ways to set the count: on record here, not in the report
        vs = "--" if d is None else f"{d['diff']:+.1f} (t {d['t']:.1f})"
        print(f"  not in the table, {lab}: backtest {a['bps']:.1f}, worst {a['worst']:.0f}, vs fixed {vs}, test total {tot(b):.2f}")
    L = [r"\begin{tabular}{@{}l c rr rr@{}}\toprule",
         r"Count of 1s & 1s a day & \multicolumn{2}{c}{B ranks} & \multicolumn{2}{c}{Approach alone}\\",
         r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
         r"taken from & val. / test & val. & test & val. & test\\\midrule"]
    for lab, k in right:
        r = ro.loc[k]
        n = f"{M.loc[(k, 'val'), 'n_up']:.0f} / {M.loc[(k, 'test'), 'n_up']:.0f}"
        L.append(" & ".join([lab, n, num(r["val"], 2), num(r["test"], 2)] + (["--", "--"] if k == "C" else [num(r["own_val"], 2), num(r["own_test"], 2)])) + r" \\")
    L.append(r"\bottomrule\end{tabular}")
    (OUT / "table_roles.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main_table()
    roles_table()
