"""Figures of the report, from tables/*.csv (written by analyze.py and explain.py) -> figures/*.pdf."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import HERE, STAGE1, STAGE2, panel, swan_days

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
COL = {"lgbm_bag": "#257de0", "fridge": "#f47230", "mlp_mse": "#00b894", "ridge_res": "#f2a600"}
NAME = {"lgbm_bag": "C  LightGBM bag", "fridge": "B  Mined factors", "mlp_mse": "D  Neural net", "ridge_res": "A  Ridge"}
mpl.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": GRID, "axes.linewidth": .8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK2, "axes.titlesize": 8.5,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "text.color": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
                     "legend.frameon": False, "lines.solid_capstyle": "round"})
T = HERE / "tables"


def spread(ys, gap):
    """Label heights: the end values pushed apart until they are `gap` from each other."""
    o = np.argsort(ys)
    y = np.array(ys, float)[o]
    for _ in range(200):
        for i in range(len(y) - 1):
            d = gap - (y[i + 1] - y[i])
            if d > 0:
                y[i] -= d / 2
                y[i + 1] += d / 2
    out = np.empty(len(y))
    out[o] = y
    return out


def ends(ax, lines, x, gap):
    for (lab, v, c), y in zip(lines, spread([v for _, v, _ in lines], gap)):
        ax.annotate(f"{lab}  {v:+.1f}%", (x, v), (10, y), textcoords=("offset points", "data"), va="center", fontsize=7,
                    color=INK, annotation_clip=False, arrowprops=dict(arrowstyle="-", color=c, lw=.8, shrinkA=0, shrinkB=0, relpos=(0, .5)))


def fig_cumulative():
    w = pd.read_csv(T / "wf_daily.csv", index_col=0, parse_dates=True).loc["2024-01-01":]
    s = pd.read_csv(T / "stages_daily.csv", header=[0, 1, 2, 3], index_col=0, parse_dates=True)
    f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.0), gridspec_kw=dict(wspace=.72, left=.04, right=.838, top=.9, bottom=.11))
    L = []
    for n in COL:
        c = w[n].cumsum() / 100
        a.plot(c.index, c, color=COL[n], lw=1.6)
        L.append((NAME[n], c.iloc[-1], COL[n]))
    ends(a, L, w.index[-1], 8)
    a.set_title("(a) Backtest, Jan 2024 to Oct 2026 (%)")
    a.xaxis.set_major_locator(mdates.MonthLocator((1,)))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    day = panel()[3]
    m = 100 * day["m"].loc[STAGE2[0]:STAGE2[1]]
    L = []
    c = (-m).cumsum()
    b.plot(range(len(c)), c, color=INK2, lw=1.2, ls=(0, (5, 3)))
    L.append(("all 0s", c.iloc[-1], INK2))
    for n in COL:
        c = s[("static", "stage2", n, "beta_neutral_cap")].loc[STAGE2[0]:STAGE2[1]].cumsum() / 100
        assert len(c.dropna()) == 29
        b.plot(range(len(c)), c, color=COL[n], lw=1.6)
        L.append((NAME[n], c.iloc[-1], COL[n]))
    ends(b, L, len(m) - 1, 1.75)
    b.axhline(0, color=INK2, lw=.6)
    k = [0, 7, 14, 21, 28]
    b.set_xticks(k, [m.index[i].strftime("%b %d") for i in k])
    b.set_title("(b) Contest, one fit before Nov 16 (%)")
    f.savefig(HERE / "figures/cumulative.pdf")
    f.savefig(HERE / "figures/cumulative.png", dpi=170)


def fig_swans():
    day = panel()[3]
    m = day["m"].dropna()
    prev = m.shift(1).rolling(250, min_periods=20)
    sig = 1.4826 * prev.apply(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))), raw=True)
    flag = swan_days(day["m"], 4)
    m, sig = m.loc[:STAGE2[1]], sig.loc[:STAGE2[1]]
    flag = flag[flag <= STAGE2[1]]
    f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.05), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.72, left=.055, right=.985, top=.9, bottom=.15))
    a.fill_between(m.index, -400 * sig, 400 * sig, color="#ececec", lw=0)
    a.vlines(m.index, 0, 100 * m, color="#b5b5b5", lw=.45)
    a.vlines(flag, 0, 100 * m.loc[flag], color="#ec4647", lw=1)
    a.plot(flag, 100 * m.loc[flag], "o", color="#ec4647", ms=3.6, mec="white", mew=.5)
    for d, txt, dx, va in (("2020-03-13", "COVID", 8, "center"), ("2025-04-11", "US tariffs", -46, "center"), ("2024-08-05", "Aug 2024", -38, "center"),
                           ("2026-11-16", "Nov 16", -34, "center")):
        a.annotate(txt, (pd.Timestamp(d), 100 * m.loc[d]), (dx, 0), textcoords="offset points", fontsize=7, va=va)
    a.set_title("(a) Average open-to-close move of the 50 stocks (%)")
    a.text(.01, .02, f"grey band: ±4 robust sd;  red: {len(flag)} flagged days", transform=a.transAxes, fontsize=7, color=INK2)
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.set_ylim(-6.6, 6)
    p = pd.read_csv(T / "swans_pairs.csv").set_index("test")
    rows = [("ridge_res_drop3 - ridge_res", "A  Ridge, k = 3"), ("ridge_res_drop4 - ridge_res", "A  Ridge, k = 4"),
            ("ridge_res_drop5 - ridge_res", "A  Ridge, k = 5"), ("lgbm_bag_drop3 - lgbm_bag", "C  LightGBM, k = 3"),
            ("lgbm_bag_drop4 - lgbm_bag", "C  LightGBM, k = 4"), ("lgbm_bag_drop5 - lgbm_bag", "C  LightGBM, k = 5"),
            ("mlp_mse_drop4 - mlp_mse", "D  MLP, k = 4"), ("ridge_raw_drop4 - ridge_raw (sign rule)", "A  raw target, cut at 0"),
            ("lgbm_raw_drop4 - lgbm_raw (sign rule)", "C  raw target, cut at 0")]
    for i, (k, lab) in enumerate(rows):
        d, t = p.loc[k, "diff"], p.loc[k, "nw_t"]
        se = abs(d / t) if t else 0
        c = {"A": COL["ridge_res"], "C": COL["lgbm_bag"], "D": COL["mlp_mse"]}[lab[0]]
        b.plot([d - 1.96 * se, d + 1.96 * se], [i, i], color=c, lw=1.6)
        b.plot(d, i, "o", color=c, ms=5, mec="white", mew=.6)
    b.axvline(0, color=INK2, lw=.8)
    b.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.set_xlabel("bps/day, dropped minus kept (95% interval)")
    b.set_title("(b) Effect of dropping flagged days from training", x=-.62)
    f.savefig(HERE / "figures/swans.pdf")
    f.savefig(HERE / "figures/swans.png", dpi=170)


def fig_explain():
    q = pd.read_csv(T / "importance_family.csv", index_col=0).sort_values("lgbm_share")
    assert abs(q["ridge_share"].sum() - 100) < .1 and abs(q["lgbm_share"].sum() - 100) < .1
    z = pd.read_csv(T / "scaling.csv")
    f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.0), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.33, left=.215, right=.83, top=.9, bottom=.16))
    y = np.arange(len(q))
    a.barh(y + .19, q["lgbm_share"], .34, color=COL["lgbm_bag"], label="C  (mean |SHAP|)")
    a.barh(y - .19, q["ridge_share"], .34, color=COL["ridge_res"], label="A  (|coefficient| x sd)")
    a.set_yticks(y, q.index, color=INK)
    a.grid(axis="y", visible=False)
    a.set_xlabel("% of the model's total")
    a.legend(loc="lower right", fontsize=7, handlelength=1, borderaxespad=.1)
    a.set_title("(a) What the models use", x=-.52)
    L = []
    for n in COL:
        d = z[z["model"] == n]
        b.plot(d["rows"] / 1000, d["fit_s"], "-o", color=COL[n], lw=1.6, ms=4.5, mec="white", mew=.6)
        L.append((n, d["fit_s"].iloc[-1]))
    b.set_xscale("log")
    b.set_yscale("log")
    for (n, v), ly in zip(L, spread([np.log10(v) for _, v in L], .19)):
        b.annotate(f"{NAME[n]}  {v:.{2 if v < 1 else 1}f} s", (z["rows"].max() / 1000, v), (8, 10 ** ly), textcoords=("offset points", "data"),
                   va="center", fontsize=7, annotation_clip=False)
    b.set_xticks([40, 80, 160], ["40k", "80k", "160k"])
    b.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.set_xlabel("training rows")
    b.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
    b.set_title("(b) Seconds per fit")
    f.savefig(HERE / "figures/explain.pdf")
    f.savefig(HERE / "figures/explain.png", dpi=170)


def fig_ideas():
    e = pd.read_csv(T / "explore.csv").set_index("idea")
    c = pd.read_csv(T / "confirm.csv").set_index("idea")
    rows = [("peers_us_state", "Peers + US drivers + state ridge start"), ("regime_state", "Ridge: state-dependent and similar-day weights"),
            ("state", "Ridge: state-dependent weights"), ("peers", "Peer graph (5 closest stocks)"), ("on_state", "Trees start from state ridge"),
            ("regime", "Ridge: similar-day weights"), ("us_spill", "Own US drivers per stock"), ("peers_us", "Peers + US drivers"),
            ("peers_random", "Control: 5 random stocks"), ("peers_industry", "Control: same industry"), ("pretrain", "Pretrain on 2009-2019"),
            ("smooth", "Smoothed target (5 days)"), ("denoise", "Target without 3 common factors")]
    f, a = plt.subplots(figsize=(7.1, 2.05))
    f.subplots_adjust(left=.36, right=.985, top=.91, bottom=.165)
    for i, (k, lab) in enumerate(rows):
        d, t = e.loc[k, "diff"], e.loc[k, "t"]
        se = abs(d / t)
        a.plot([d - 1.96 * se, d + 1.96 * se], [i, i], color="#257de0", lw=1.5)
        a.plot(d, i, "o", color="#257de0", ms=5, mec="white", mew=.6, label="explored on 2022-2024" if i == 0 else None)
        if k in c.index:
            d, t = c.loc[k, "diff"], c.loc[k, "t"]
            se = abs(d / t)
            a.plot([d - 1.96 * se, d + 1.96 * se], [i + .24, i + .24], color="#f47230", lw=1.5)
            a.plot(d, i + .24, "D", color="#f47230", ms=4.4, mec="white", mew=.6, label="confirmation, 2025 to Oct 2026 (one look)" if i == 0 else None)
    a.axvline(0, color=INK2, lw=.8)
    a.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
    a.set_ylim(len(rows) - .4, -.6)
    a.grid(axis="y", visible=False)
    a.set_xlabel("bps/day against the same model without the idea (95% interval)")
    a.legend(loc="lower right", bbox_to_anchor=(1.0, .995), ncol=2, fontsize=7, borderaxespad=.1, columnspacing=1.2)
    a.set_title("New ideas: gain in exploration, and what was left of it", x=-.555)
    f.savefig(HERE / "figures/ideas.pdf")
    f.savefig(HERE / "figures/ideas.png", dpi=170)


# ---- all eight approaches (amendment 7). Colours follow the approach, in the fixed order of the palette ----
TEAM = {"C": "#257de0", "B": "#f47230", "D": "#00b894", "A": "#f2a600", "E": "#ee7fac", "F": "#008a17", "G": "#6a4ce2", "H": "#ec4647"}
SRC = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E1", "F": "F", "G": "G", "H": "D2"}      # column in tables/team_daily.csv


def fig_team():
    d = pd.read_csv(T / "team_daily.csv", index_col=0, parse_dates=True)
    main = pd.read_csv(T / "team_main.csv").set_index(["approach", "phase"])
    f = plt.figure(figsize=(7.1, 1.95))
    a = f.add_axes([.035, .11, .235, .78]); b = f.add_axes([.375, .11, .2, .78]); c = f.add_axes([.72, .11, .27, .78])
    for ax, (lo, hi), gap, title in ((a, STAGE1, 1.7, "(a) Validation: running total (%)"), (b, STAGE2, 2.05, "(b) Test: running total (%)")):
        x = d.loc[lo:hi]
        L = []
        z = x["all 0s"].cumsum() / 100
        ax.plot(range(len(z)), z, color=INK2, lw=1.1, ls=(0, (5, 3)))
        L.append(("all 0s", z.iloc[-1], INK2))
        for k in "ABCDEFGH":
            col = SRC[k] if not (k == "F" and ax is a) else "F rebuild"          # the author's replay of F exists per day for the test only
            z = x[col].cumsum() / 100
            assert z.notna().all(), (k, col)
            ax.plot(range(len(z)), z, color=TEAM[k], lw=1.5, ls="-" if col != "F rebuild" else (0, (2, 1.5)))
            L.append((k + ("*" if col == "F rebuild" else ""), z.iloc[-1], TEAM[k]))
        for (lab, v, col), y in zip(L, spread([v for _, v, _ in L], gap)):
            ax.annotate(f"{lab}  {v:+.1f}", (len(x) - 1, v), (9, y), textcoords=("offset points", "data"), va="center", fontsize=7, color=INK,
                        annotation_clip=False, arrowprops=dict(arrowstyle="-", color=col, lw=.8, shrinkA=0, shrinkB=0, relpos=(0, .5)))
        ax.axhline(0, color=INK2, lw=.6)
        k = [0, 28, 56, 83] if ax is a else [0, 14, 28]
        ax.set_xticks(k, [x.index[i].strftime("%b %d").replace(" 0", " ") for i in k])
        ax.set_title(title)
        for s in swan_days(panel()[3]["m"], 4):
            if s in x.index:
                ax.axvline(x.index.get_loc(s), color="#ec4647", lw=.6, alpha=.35, zorder=0)
    rows = list("ABCDEFGH") + ["all 0s"]
    for i, k in enumerate(rows):
        col = TEAM.get(k, INK2)
        for j, (ph, dy) in enumerate((("val", -.17), ("test", .17))):
            r = main.loc[(SRC.get(k, k), ph)]
            c.plot([r["bps"] - r["sd"], r["bps"] + r["sd"]], [i + dy, i + dy], color=col, lw=1.6, alpha=1 if j else .55)
            c.plot(r["bps"], i + dy, "o", ms=4.6, mfc=col if j else "white", mec=col, mew=1.1, zorder=3)
    c.axvline(0, color=INK2, lw=.8)
    c.set_yticks(range(len(rows)), rows, color=INK)
    c.set_ylim(len(rows) - .45, -.55)
    c.grid(axis="y", visible=False)
    c.set_xlim(-150, 275)
    c.plot([], [], "o", ms=4.6, mfc="white", mec=INK2, mew=1.1, label="validation")
    c.plot([], [], "o", ms=4.6, mfc=INK2, mec=INK2, label="test")
    c.legend(loc="upper right", fontsize=7, handletextpad=.2, borderaxespad=.1)
    c.set_title("(c) Daily score: mean ± 1 sd (bps)", x=-.1)
    f.savefig(HERE / "figures/team.pdf")
    f.savefig(HERE / "figures/team.png", dpi=170)


def fig_stocks():
    from scipy.stats import spearmanr
    s = pd.read_csv(T / "team_stock.csv", header=[0, 1], index_col=0).xs("acc", axis=1, level=1)
    L = pd.read_csv(T / "team_stock_long.csv", header=[0, 1], index_col=0)
    f = plt.figure(figsize=(7.1, 1.75))
    a = f.add_axes([.04, .18, .335, .71]); b = f.add_axes([.47, .18, .2, .71]); c = f.add_axes([.785, .18, .205, .71])
    cols = [("A", "A"), ("B", "B"), ("C", "C"), ("D", "D"), ("E1", "E"), ("F rebuild", "F*"), ("G", "G"), ("D2", "H"), ("all 0s", "all 0s")]
    rng = np.random.default_rng(0)
    half = 100 * 1.96 * .5 / np.sqrt(113)
    a.axhspan(50 - half, 50 + half, color="#ececec", lw=0)
    for i, (k, lab) in enumerate(cols):
        col = TEAM.get(lab[0], INK2)
        a.plot(i + rng.uniform(-.24, .24, len(s)), s[k], "o", ms=2.6, color=col, alpha=.55, mec="none")
        a.plot([i - .32, i + .32], [s[k].mean()] * 2, color=INK, lw=1.3)
    a.set_xticks(range(len(cols)), [l for _, l in cols], color=INK)
    a.grid(axis="x", visible=False)
    a.set_ylim(35, 70)
    a.set_title("(a) Correct answers per stock, 113 days (%)")
    x, y = L[("E2", "acc")], L[("E1", "acc")]
    lo, hi = 39, 62
    b.plot([lo, hi], [lo, hi], color=INK2, lw=.8)
    b.plot(x, y, "o", ms=3.4, color=TEAM["E"], mec="white", mew=.4)
    for sid in (y - x).nlargest(1).index.tolist() + (y - x).nsmallest(2).index.tolist():
        b.annotate(str(sid), (x[sid], y[sid]), (4, -1), textcoords="offset points", fontsize=6.5, va="center")
    b.set_xlim(lo, hi); b.set_ylim(lo, hi)
    b.set_xlabel("one model for all 50 (E2)"); b.set_ylabel("own model (E1)")
    b.set_title("(b) Correct, 1,083 days (%)", x=-.27)
    g1, g2 = L[("E1", "score1")] - L[("E2", "score1")], L[("E1", "score2")] - L[("E2", "score2")]
    rho, pv = spearmanr(g1, g2)
    print(f"own minus pooled, score gain per stock: first half vs second half, Spearman {rho:+.2f} (p {pv:.2f}); accuracy higher for {(y > x).sum()} of 50, "
          f"score higher for {((L[('E1', 'score')] - L[('E2', 'score')]) > 0).sum()}; in both halves {((g1 > 0) & (g2 > 0)).sum()}")
    c.axhline(0, color=INK2, lw=.8); c.axvline(0, color=INK2, lw=.8)
    c.plot(g1, g2, "o", ms=3.4, color=TEAM["E"], mec="white", mew=.4)
    c.set_xlabel("2022 and 2023"); c.set_ylabel("2024 to Oct 2026")
    c.text(.03, .04, f"rank corr. {rho:+.2f}", transform=c.transAxes, fontsize=7, ha="left")
    c.set_title("(c) Own-model gain (bps/day)", x=-.27)
    f.savefig(HERE / "figures/stocks.pdf")
    f.savefig(HERE / "figures/stocks.png", dpi=170)


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ("cumulative", "swans", "explain", "ideas", "team", "stocks"):
        globals()[f"fig_{n}"]()
