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
# The report is set in Latin Modern, so the figures use Computer Modern (cmr10, and cmb10 for the bold panel titles), which matplotlib ships.
mpl.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "font.size": 9, "axes.edgecolor": GRID, "axes.linewidth": .8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK2, "axes.titlesize": 9.5,
                     "axes.titlelocation": "left", "axes.titleweight": "normal", "text.color": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
                     "legend.frameon": False, "lines.solid_capstyle": "round"})
T = HERE / "tables"
TITLE = dict(fontfamily="cmb10")                                    # panel titles in the bold face of the report's captions


def num(v, nd=1):
    """A signed number set as math, so that a minus sign has its proper length."""
    return f"${v:+.{nd}f}$"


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


# ---- all seven approaches (amendment 7). Keys are the letters of the report; the colour stays with the approach ----
TEAM = {"B": "#257de0", "C": "#00b894", "A": "#f2a600", "D": "#ee7fac", "E": "#008a17", "F": "#6a4ce2", "G": "#ec4647"}
SRC = {"A": "A", "B": "C", "C": "D", "D": "E1", "E": "F", "F": "G", "G": "D2"}      # letter in the report -> column in tables/team_daily.csv


def fig_team():
    """Running totals of both phases with three lines named and the rest in grey, and the test total in its two parts."""
    d = pd.read_csv(T / "team_daily.csv", index_col=0, parse_dates=True)
    main = pd.read_csv(T / "team_main.csv").set_index(["approach", "phase"])
    m = panel()[3]["m"]
    sw = swan_days(m, 4)
    f = plt.figure(figsize=(7.1, 2.35))
    a = f.add_axes([.03, .1, .17, .74]); b = f.add_axes([.4, .1, .17, .74]); c = f.add_axes([.8, .16, .19, .68])
    names = {"B": "B LightGBM", "E": "E daily ridge"}
    for ax, (lo, hi), gap, title, note in ((a, STAGE1, 2.2, "(a) Validation: running total (%)", "grey bands: 2 jumps, 1 crash"),
                                           (b, STAGE2, 2.6, "(b) Test: running total (%)", "grey bands: 3 crashes")):
        x = d.loc[lo:hi]
        for s_ in sw:                                                    # black swans as grey bands
            if s_ in x.index:
                i = x.index.get_loc(s_)
                ax.axvspan(i - .5, i + .5, color="#d6d6d6", lw=0, zorder=0)
        ax.annotate(note, (0, 1), (0, 3), xycoords="axes fraction", textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=INK2,
                    annotation_clip=False)
        for k in "ACDFG":                                                # the other approaches, unnamed
            z = x[SRC[k]].cumsum() / 100
            ax.plot(range(len(z)), z, color="#b4b4b4", lw=.8, zorder=1)
        L = []
        z = x["all 0s"].cumsum() / 100
        ax.plot(range(len(z)), z, color=INK, lw=1.2, ls=(0, (4, 2.5)), zorder=2)
        L.append(("all 0s", z.iloc[-1], INK))
        for k in "EB":
            col = SRC[k] if not (k == "E" and ax is a) else "F rebuild"  # daily scores of the original daily ridge exist for the test only
            z = x[col].cumsum() / 100
            assert z.notna().all(), (k, col)
            ax.plot(range(len(z)), z, color=TEAM[k], lw=1.9, zorder=3)
            L.append((names[k].replace("E ", "E* ") if col == "F rebuild" else names[k], z.iloc[-1], TEAM[k]))
        for (lab, v, col), y in zip(L, spread([v for _, v, _ in L], gap)):
            ax.annotate(f"{lab}  {num(v)}", (len(x) - 1, v), (9, y), textcoords=("offset points", "data"), va="center", fontsize=8, color=INK,
                        annotation_clip=False, arrowprops=dict(arrowstyle="-", color=col, lw=.8, shrinkA=0, shrinkB=0, relpos=(0, .5)))
        ax.axhline(0, color=INK2, lw=.6)
        k = [0, 41, 83] if ax is a else [0, 14, 28]
        ax.set_xticks(k, [x.index[i].strftime("%b %d").replace(" 0", " ") for i in k])
        ax.set_title(title, pad=14, **TITLE)
    rows = [("A", "A"), ("B", "C"), ("C", "D"), ("D1", "E1"), ("D2", "E2"), ("E*", "F rebuild"), ("F", "G"), ("G", "D2"), ("all 0s", "all 0s")]
    PICK, MKT = "#555555", "#f47230"
    for i, (lab, k) in enumerate(rows):
        r = main.loc[(k, "test")]
        c.barh(i - .19, r["picking_pct"], height=.34, color=PICK, lw=0)
        c.barh(i + .19, r["market_pct"], height=.34, color=MKT, lw=0)
    c.axvline(0, color=INK2, lw=.8)
    c.set_yticks(range(len(rows)), [l for l, _ in rows], color=INK)
    c.set_ylim(len(rows) - .45, -.55)
    c.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    c.legend(handles=[Patch(color=PICK, label="stock picking"), Patch(color=MKT, label="market bet")], loc="lower left", bbox_to_anchor=(-.2, .995), ncol=2,
             fontsize=7.5, handlelength=.9, handletextpad=.4, columnspacing=1, borderaxespad=0, borderpad=0)
    c.set_title("(c) Test total in two parts", x=-.2, pad=14, **TITLE)
    c.set_xlabel("points", labelpad=1)
    f.savefig(HERE / "figures/team.pdf")
    f.savefig(HERE / "figures/team.png", dpi=170)


def fig_stocks():
    """Per-stock accuracy of the LightGBM against what coin flips give, on few and on many days, and the gain of an own model in two periods."""
    from scipy.stats import spearmanr
    s = pd.read_csv(T / "team_stock.csv", header=[0, 1], index_col=0).xs("acc", axis=1, level=1)
    L = pd.read_csv(T / "team_stock_long.csv", header=[0, 1], index_col=0)
    f = plt.figure(figsize=(7.1, 1.95))
    a = f.add_axes([.065, .16, .23, .68]); b = f.add_axes([.375, .16, .23, .68]); c = f.add_axes([.755, .26, .235, .58])
    NAMES = {"2412": "Chunghwa Telecom", "3008": "Largan"}
    for ax, y, n, title in ((a, s["C"], 113, "(a) 113 scored days"), (b, L[("C", "acc")], 1083, "(b) 1,083 backtest days")):
        half = 100 * 1.96 * .5 / np.sqrt(n)
        ax.axhspan(50 - half, 50 + half, color="#d6d6d6", lw=0, zorder=0)
        v = y.sort_values()
        ax.plot(range(1, len(v) + 1), v.to_numpy(), "o", ms=3.2, color=TEAM["B"], mec="white", mew=.3, zorder=3)
        ax.axhline(50, color=INK2, lw=.6, zorder=1)
        ax.set_ylim(36, 66); ax.set_xlim(-1, 52)
        ax.set_xticks([]); ax.grid(axis="x", visible=False)
        ax.set_xlabel("the 50 stocks, sorted")
        ax.set_ylabel("correct answers of B (%)", labelpad=2)
        ax.set_title(title, x=-.2, **TITLE)
        if ax is b:
            for i, ha, dx in ((0, "left", 5), (len(v) - 1, "right", -5)):
                sid = str(v.index[i])
                ax.annotate(NAMES.get(sid, sid), (i + 1, v.iloc[i]), (dx, 0), textcoords="offset points", fontsize=7.5, va="center", ha=ha)
        else:
            ax.text(.5, .04, "grey: what coin flips give", transform=ax.transAxes, fontsize=7.5, ha="center", color=INK2)
    g1, g2 = L[("E1", "score1")] - L[("E2", "score1")], L[("E1", "score2")] - L[("E2", "score2")]
    rho, pv = spearmanr(g1, g2)
    x, y = L[("E2", "acc")], L[("E1", "acc")]
    print(f"own minus pooled, score gain per stock: first half vs second half, Spearman {rho:+.2f} (p {pv:.2f}); accuracy higher for {(y > x).sum()} of 50, "
          f"score higher for {((L[('E1', 'score')] - L[('E2', 'score')]) > 0).sum()}; in both halves {((g1 > 0) & (g2 > 0)).sum()}")
    c.axhline(0, color=INK2, lw=.8); c.axvline(0, color=INK2, lw=.8)
    c.plot(g1, g2, "o", ms=3.4, color=TEAM["D"], mec="white", mew=.4)
    c.set_xlabel("gain in 2022-23 (bps/day)"); c.set_ylabel("gain in 2024-26", labelpad=1)      # plain hyphens: cmr10 has no en dash
    c.text(.03, .05, f"rank corr. {num(rho, 2)}", transform=c.transAxes, fontsize=8, ha="left", bbox=dict(fc="white", ec="none", pad=1.5))
    c.set_title("(c) Own model minus pooled", x=-.27, **TITLE)
    f.savefig(HERE / "figures/stocks.pdf")
    f.savefig(HERE / "figures/stocks.png", dpi=170)


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ("cumulative", "swans", "explain", "ideas", "team", "stocks"):
        globals()[f"fig_{n}"]()
