"""Recompute the numbers quoted in the report from the cached predictions and look for each of them in the LaTeX source.

    REPORT_PANEL=_final python check_report.py
"""
import re
import sys

import numpy as np
import pandas as pd

from common import CACHE, HERE, ROOT, STAGE1, STAGE2, daily, nw_t, panel, swan_days
from src.core import paths
from src.core.evaluation import daily_ic

TEX = {f: (ROOT / f"reports/final_report/{f}.tex").read_text(encoding="utf-8") for f in ("main", "body_methods", "body_results", "body_end", "table_team", "table_roles")}
ALL = re.sub(r"\\textbf\{([^{}]*)\}|\$|\{,\}|\\bps\{\}", lambda m: m.group(1) or "", " ".join(TEX.values())).replace("\\mathbf{", "").replace("^\\dagger", "")
_, _, _, day = panel()
m = 1e4 * day["m"]
bad = 0


def g(n):
    return pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob(f"{n}_20??-??_20??-??.pkl"))]).sort_values(["date", "sid"]).reset_index(drop=True)


def old(f):
    return pd.read_pickle(paths.BACKTESTS / f"{f}.pkl")


# Paragraphs that left the report on 2026-12-30: black swans left out of training ({p:drop}) and the 49 further ideas ({p:ideas}).
NOT_IN_REPORT = ("{p:drop", "{p:ideas")


def want(label, value, nd=1, sign=False, ctx=None, opt=False):
    """The value, rounded, must appear in the text (ctx: only in the line that contains ctx, or for a paragraph label {p:..} in that paragraph)."""
    global bad
    if ctx is not None and ctx.startswith(NOT_IN_REPORT):               # still computed, so the numbers stay on record in the log
        print(f"--  {label:58s} {value:+.3f}   (paragraph not in the report)")
        return
    t = f"{value:+.{nd}f}" if sign else f"{value:.{nd}f}"
    t = t.replace("-0.0", "0.0") if float(t) == 0 else t
    sep = "\n\n" if ctx is not None and ctx.startswith("{p:") else "\n"   # a paragraph label covers the paragraph and the list that follows it
    hay = ALL if ctx is None else " ".join(x for x in ALL.split(sep) if ctx in x)
    ok = re.search(rf"(?<![\d.]){re.escape(t)}(?![\d])", hay) is not None
    if opt and not ok:                                                  # a number the text no longer quotes (opt=True): kept on record only
        print(f"--  {label:58s} {value:+.3f}   (not quoted in the report)")
        return
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {label:58s} {value:+.3f} -> {t}")


def pair(label, a, b, nd=1, ctx=None, sign=True):
    x = (a - b).dropna()
    want(label, x.mean(), nd, sign, ctx)
    want(label + " (t)", nw_t(x), 1, False, ctx)


P = {"A": g("ridge_res"), "B": old("factors_report/fridge_res_report"), "C": g("lgbm_bag"), "D": g("mlp_mse")}
key = {"A": "ridge_res", "B": "fridge", "C": "lgbm_bag", "D": "mlp_mse"}
D = {k: daily(p) for k, p in P.items()}
# The keys are the names used in the code. The report letters are A = A, C -> B, D -> C, E -> D, F -> E, G -> F, D2 -> G (README.md).
# "B" in the code is the ridge on the mined formulas, which the report mentions under factor mining only.
ROW = {"A": "A\\enspace Ridge", "C": "B\\enspace LightGBM", "D": "C\\enspace MLP"}
CARD = {"A": "0.13 s, once", "C": "20 s, once", "D": "1.9 s, once"}
TM = pd.read_csv(HERE / "tables/team_main.csv").set_index(["approach", "phase"])
for k, d in D.items():                                              # criteria table: backtest; results table: our own scoring code against team.py
    if k == "B":
        c = "{p:mineres}"
        assert d.index.min().year == 2024
        want("formula ridge, 2024 on", d.mean(), ctx=c); want("its t", nw_t(d), ctx=c); want("ridge on ranks, 2024 on", D["A"].loc["2024":].mean(), ctx=c)
        continue
    want(k + " backtest", d.mean(), ctx=CARD[k]); want(k + " t", nw_t(d), ctx=CARD[k])
    q = pd.read_pickle(CACHE / f"preds/static/{key[k]}.pkl")
    for ph, lab in (("val", "stage1"), ("test", "stage2")):
        z = daily(q[q.month == lab].reset_index(drop=True))
        want(f"{k} {ph} total", z.sum() / 100, 2, ctx=ROW[k]); want(f"{k} {ph} sd", z.std(), 0, ctx=ROW[k]); want(f"{k} {ph} worst", z.min(), 0, ctx=ROW[k])
        assert abs(z.sum() / 100 - TM.loc[(k, ph), "total_pct"]) < 1e-9, k
        want(f"{k} {ph} mean/sd", z.mean() / z.std(), 2, ctx=CARD[k])
    r = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/daily").glob(f"{key[k]}_??.pkl"))]).reset_index(drop=True)
    want(k + " test, refit daily", daily(r).sum() / 100, 2, ctx="{p:acc}")
C = D["C"]
want("C months > 0", 100 * (C.groupby(C.index.to_period("M")).mean() > 0).mean(), 0, ctx="Best long record")
for k in ("A", "D"):
    pair("C - " + k, C, D[k], ctx="Best long record", sign=False)

A = D["A"]; B = D["B"]; MSE = D["D"]                                # variants
# Section 2 gives no numbers for the variants. It says that none was significantly better than the plain version, which is asserted here.
VAR = [("ridge_raw", daily(g("ridge_raw")), A), ("ridge_rel", daily(g("ridge_rel")), A), ("xgboost", daily(old("fresh_us/xgb_res_bag")), C),
       ("catboost", daily(old("fresh_us/cat_res_bag")), C)]
VAR += [(n, daily(g(n)), C) for n in ("lgbm_recent", "lgbm_on_ridge", "lgbm_mono")] + [(n, daily(g(n)), MSE) for n in ("mlp_soft", "attn_mse", "attn_soft")]
for n, d, base in VAR:
    x = (d.reindex(base.index).dropna() - base).dropna()
    print(f"    variant {n:14s} {x.mean():+.2f} bps/day against its plain version (t {nw_t(x):+.1f}, {len(x)} days)")
    assert nw_t(x) < 1.96, n
_d = daily(old("both_report/lgbm_plus_report_bag"))
pair("mined formulas added to LightGBM", _d.reindex(C.index).dropna(), C, ctx="{p:mineres}")
_x = (C - daily(g("mlp_soft"))).dropna(); want("C - MLP soft", _x.mean(), ctx="not settled", opt=True); want("C - MLP soft (t)", nw_t(_x), ctx="not settled", opt=True)
_x = (daily(g("lgbm_raw"), "sign") - C).dropna(); want("lgbm_raw, sign rule - C", _x.mean(), sign=True, opt=True); want("lgbm_raw, sign rule - C (t)", nw_t(_x), opt=True)
DROP = [(daily(g(f"{n}_drop4")) - base).dropna() for n, base in (("ridge_res", A), ("lgbm_bag", C), ("mlp_mse", MSE))]   # black swans left out of training
_sw = day["m"].loc[swan_days(day["m"], 4)]                         # Section 0: the black swans and the market of each phase
c = "{p:days}"                                                  # the block of Section 0 that defines the kinds of days
want("number of black swans", len(_sw), 0, ctx=c); want("crashes", (_sw < 0).sum(), 0, ctx=c); want("jumps", (_sw > 0).sum(), 0, ctx=c)
for _lab, (_a, _b), _n in (("validation", STAGE1, (1, 2)), ("test", STAGE2, (3, 0))):
    _x = _sw.loc[_a:_b]
    assert ((_x < 0).sum(), (_x > 0).sum()) == _n, (_lab, _x)       # one crash and two jumps in validation, three crashes in the test
    want(f"market, mean of {_lab} in bps", day["m"].loc[_a:_b].mean() * 1e4, 0, True, ctx=c)
# ---- further ideas ----
E, F = CACHE / "preds/explore", CACHE / "preds/confirm"
ex = lambda n: pd.read_pickle(E / f"{n}.pkl")
cat = lambda pat: pd.concat([pd.read_pickle(f) for f in sorted(F.glob(pat))]).sort_values(["date", "sid"]).reset_index(drop=True)
B5 = [daily(ex(n)) for n in ("base", "base_23", "base_45", "base_67", "base_89")]
ref = sum(B5) / 5
W = "{p:ideas"
pair("rff - ridge, exploration", daily(ex("rff_8192") if (E / "rff_8192.pkl").exists() else ex("rff")), daily(ex("ridge_q")), ctx=W)
r = daily(cat("rff_20*.pkl"))
pair("rff - ridge, confirmation", r, daily(g("ridge_res")).reindex(r.index), ctx=W)
X1 = [daily(ex("logit")) - daily(ex("ridge_q")), daily(ex("clfw")) - ref, daily(ex("mlp_clfw")) - daily(ex("mlp"))]
X2 = [daily(cat("logit_20*.pkl")) - daily(g("ridge_res")).reindex(r.index), daily(cat("clfw_20*.pkl")) - C.reindex(r.index), daily(cat("mlp_clfw_20*.pkl")) - daily(cat("mlp_20*.pkl"))]
for lab, X in (("exploration", X1), ("confirmation", X2)):
    x = sum(X) / 3
    want(f"weighted classifier {lab} pooled", x.mean(), 2 if lab == "exploration" else 1, sign=True, ctx=W)
    want("its t", nw_t(x), ctx=W)
for n in ("old_only", "gru_old", "chart_old", "mlp_oldonly"):
    if (E / f"{n}.pkl").exists():
        want(f"{n} alone", daily(ex(n)).mean(), ctx=W)
S0, S4 = (pd.read_pickle(CACHE / f"preds/static/{n}.pkl") for n in ("lgbm_bag", "lgbm_bag_drop4"))
for lab, st in (("stage 1", STAGE1), ("stage 2", STAGE2)):
    x0, x4 = (daily(p[p["date"].between(*st)]) for p in (S0, S4))
    want(f"C without black swans, {lab}", x4.mean(), ctx="{p:drop}")
    want(f"C with them, {lab}", x0.mean(), ctx="{p:drop}")
    want("its t", nw_t(x4 - x0), ctx="{p:drop}")
for n in ("ridge", "lgbm", "mlp"):
    K = pd.read_csv(HERE / f"tables/curve_{n}.csv").set_index("share")["diff"]
    for s_ in (.25, .125):
        want(f"learning curve {n} {s_}", -K[s_], ctx="{p:scale}")
_K = {n: pd.read_csv(HERE / f"tables/curve_{n}.csv").set_index("share") for n in ("ridge", "lgbm")}
print("    learning curve, columns:", list(_K["ridge"].columns))
import json as _json                                                # training on more stocks (scripts/breadth_test.py, LightGBM, 2022-01..2023-12)
for _f, _lab in (("result.json", "100 instead of 50 stocks"), ("result_wide.json", "600 instead of 100 stocks")):
    _r = _json.load(open(paths.ROOT / "outputs/experiments/breadth" / _f))
    assert _r["method"] == "lgbm_res_bag" and _r["months"] == "2022-01..2023-12", _r
    want(_lab, _r["bps_diff"], sign=True, ctx="{p:scale}"); want(_lab + " (t)", abs(_r["bps_diff_t"]), ctx="{p:scale}")

# ---- the eight approaches side by side (amendment 7), from tables/team_*.csv ----
T = HERE / "tables"
TD = pd.read_csv(T / "team_daily.csv", index_col=0, parse_dates=True)
val, tst = TD.loc[STAGE1[0]:STAGE1[1]], TD.loc[STAGE2[0]:STAGE2[1]]
tm = lambda k, ph, c: TM.loc[(k, ph), c]      # noqa: E731
OURS, SIGN = ("A", "C", "D"), ("E1", "E2", "E3", "F", "G", "D2")
cj = pd.read_csv(CACHE / "team/metrics.csv")                         # the totals from each approach's own code
print(cj.head(8).to_string())
c = "Its totals equal"
for k, v_, t_ in (("E1 answered days", .102881, .016197), ("G", .132214, .063956), ("D2", -.016819, .124883), ("all 0s", -.017129, .187366)):
    assert abs(tm(k, "val", "total_pct") / 100 - v_) < 5e-7 and abs(tm(k, "test", "total_pct") / 100 - t_) < 5e-7, k   # "equal to six decimals"
c = "{p:acc}"
x = tst["F"] - tst["C daily"]; want("F - C daily, test", x.mean(), ctx=c); want("its t", nw_t(x), ctx=c)
x = tst["E1"] - tst["C"]; want("E1 - C, test", abs(x.mean()), ctx=c); want("its t", nw_t(x), ctx=c)
_t = {k: abs(nw_t((tst[k] - tst["C daily" if k == "F" else "C"]).dropna())) for k in ("A", "D", "D2", "G", "E1", "E2", "E3", "F", "F rebuild", "all 0s")}
assert sorted(k for k, v_ in _t.items() if v_ > 1.9) == ["E1", "F"] and max(v_ for k, v_ in _t.items() if k not in ("E1", "F")) < 1.6, _t   # "only two stand out"
want("largest |t| against C, validation", max(abs(nw_t((val[k] - val["C"]).dropna())) for k in ("A", "B", "D", "D2", "G", "E1", "E2", "E3", "F rebuild", "all 0s")), ctx=c)
want("all 0s accuracy val", tm("all 0s", "val", "acc"), ctx=c, opt=True); want("all 0s accuracy test", tm("all 0s", "test", "acc"), ctx=c)
assert tm("all 0s", "test", "acc") > max(tm(k, "test", "acc") for k in OURS + SIGN)
want("F test", tm("F", "test", "total_pct"), ctx=c); want("H test", tm("D2", "test", "total_pct"), ctx=c); want("all 0s test", tm("all 0s", "test", "total_pct"), ctx=c)
c = "{p:swing}"
for lab, ks, ph in (("A-D", OURS, None), ("E-H val", SIGN, "val"), ("E-H test", SIGN, "test")):
    v = [tm(k, p_, "sd") for k in ks for p_ in (("val", "test") if ph is None else (ph,))]
    want(f"sd {lab} lowest", min(v), 0, ctx=c, opt=ph is not None); want(f"sd {lab} highest", max(v), 0, ctx=c)
want("sd all 0s val", tm("all 0s", "val", "sd"), 0); want("sd all 0s test", tm("all 0s", "test", "sd"), 0)
for lab, ks in (("A-D", OURS), ("E-H", ("E1", "E2", "E3", "F rebuild", "G", "D2", "F"))):
    v = [-tm(k, p_, "worst") for k in ks for p_ in ("val", "test") if not pd.isna(tm(k, p_, "worst"))]
    want(f"worst day {lab}, mildest", min(v), 0, ctx=c, opt=lab == "E-H"); want(f"worst day {lab}, hardest", max(v), 0, ctx=c, opt=lab == "E-H")
for k in ("E1", "F", "G", "D2"):
    for p_ in ("val", "test"):
        want(f"mean/sd {k} {p_} (criteria table)", tm(k, p_, "ratio"), 2, ctx={"E1": "300 models, once", "F": "0.24 s, 29 times", "G": "41 s, 29 times", "D2": "16 s, 29 times"}[k])
v = [tm(k, p_, "ratio") for k in OURS for p_ in ("val", "test")]
want("mean/sd A-C lowest", min(v), 2, ctx=c); want("highest", max(v), 2, ctx=c)
assert all(min(tm(k, "val", "ratio"), tm(k, "test", "ratio")) < min(v) for k in ("E1", "F", "G", "D2"))   # each of D-G falls below in a phase
co = pd.read_csv(T / "team_corr.csv", index_col=0)
v = [co.loc[a, b] for a in OURS for b in OURS if a < b]
want("correlation within A-D, lowest", min(v), 2, ctx=c); want("highest", max(v), 2, ctx=c)
want("H with E2", co.loc["D2", "E2"], 2, ctx=c); want("H with G", co.loc["D2", "G"], 2, ctx=c); want("H with D", co.loc["D2", "D"], 2, ctx=c)
c = "{p:split}"
v = [tm(k, "test", "picking_pct") for k in OURS]; want("picking A-D low", min(v), sign=True, ctx=c); want("high", max(v), sign=True, ctx=c)
v = [tm(k, "test", "picking_pct") for k in ("E1", "E2", "E3", "F rebuild", "G", "D2")]; want("picking others low", min(v), sign=True, ctx=c); want("high", max(v), sign=True, ctx=c)
v = [-tm(k, "test", "market_pct") for k in OURS]; want("market A-D low", min(v), ctx=c); want("high", max(v), ctx=c)
v = [tm(k, "test", "market_pct") for k in ("E2", "F rebuild", "G", "D2")]; want("market E2 F* G H low", min(v), ctx=c); want("high", max(v), ctx=c)
v = [tm(k, "test", "n_up") for k in ("E2", "F rebuild", "G", "D2")]; want("ones low", min(v), 0, ctx=c); want("ones high", max(v), 0, ctx=c)
v = [tm(k, "test", "n_up") for k in OURS]; want("ones A-D low", min(v), 0, ctx=c); want("ones A-D high", max(v), 0, ctx=c)
want("F* market, val", tm("F rebuild", "val", "market_pct"), ctx=c); want("H market, val", tm("D2", "val", "market_pct"), ctx=c)
want("largest other market part, val", max(abs(tm(k, "val", "market_pct")) for k in ("A", "B", "C", "D", "E1", "E2", "E3", "G")), ctx=c)
for k in ("G", "D", "E1", "C", "A"):
    want(f"picking {k}, val", tm(k, "val", "picking_pct"), ctx=c)
SI = pd.read_csv(T / "stages_ideas.csv")
for st, ks in (("stage2", [key[k] for k in OURS]), ("stage1", [key[k] for k in OURS])):
    v = SI[(SI.stage == st) & SI.model.isin(list(ks))]["picking"]
    want(f"picking per day {st} low", v.min(), 0, ctx=c, opt=True); want("high", v.max(), 0, ctx=c, opt=True)
c = "{p:swan"                                                      # without the brace: also the paragraph that continues it, {p:swan2}
sw = [d for d in swan_days(day["m"], 4) if STAGE2[0] <= str(d.date()) <= STAGE2[1]]
for d in sw:
    want(f"market fall {d.date()}", -100 * day["m"].loc[d], ctx=c)
for k in ("all 0s", "F", "E2", "D2", "G"):
    want(f"{k} swans test", tm(k, "test", "swan_pct"), ctx=c); want(f"{k} total test", tm(k, "test", "total_pct"), ctx=c)
want("G calm", -tm("G", "test", "calm_pct"), ctx=c)
v = [tm(k, "test", "swan_pct") for k in OURS]; want("A-D swans low", min(v), ctx=c); want("high", max(v), ctx=c)
v = [tm(k, "val", "swan_pct") for k in OURS]; want("A-D val swans low", min(v), ctx=c); want("high", max(v), ctx=c)
v = [-tm(k, "val", "swan_pct") for k in ("all 0s", "E2", "D2", "F rebuild")]; want("sign-rule models, val swans, smallest loss", min(v), ctx=c); want("largest", max(v), ctx=c)
for k in ("F", "all 0s", "D", "C"):
    want(f"{k} calm test", tm(k, "test", "calm_pct"), ctx=c)
want("D2 (report G) calm test", tm("D2", "test", "calm_pct"), ctx=c)
assert max(tm("D2", "test", "calm_pct"), tm("G", "test", "calm_pct")) < min(tm("C", "test", "calm_pct"), tm("D", "test", "calm_pct"))   # G and F behind B and C on calm days
for k in ("F", "E2", "D2", "G", "all 0s"):                         # "about half of the test total, or more"
    assert tm(k, "test", "swan_pct") / tm(k, "test", "total_pct") > .45, k
RE = pd.read_pickle(CACHE / "mix/recency.pkl")
rs = (1e4 * (2 * (RE["s"] > 0) - 1) * RE["r"]).groupby(RE["date"]).mean().loc["2023":"2026-10"]
rm = (1e4 * RE.groupby("date")["r"].mean() * (2 * (RE["s"] > 0).groupby(RE["date"]).mean() - 1)).loc["2023":"2026-10"]
want("F*, 2023-26", rs.mean(), ctx=c); want("F*, 2023-26, market part", rm.mean(), ctx=c)
cc = C.loc["2023":]; want("C, 2023-26", cc.mean(), ctx=c); want("F* - C (t)", nw_t(rs - cc), ctx=c)
hi = pd.read_csv(CACHE / "team/F/history.csv", encoding="utf-8-sig")
h = hi[(hi.model == "D") & (hi["lambda"] == 2) & (hi.rho == .01)].iloc[0]
want("F, author's 872 days", 100 * h["mean_ar_pct"], ctx=c)
c = "{p:drop}"
SWN = pd.read_csv(T / "team_swans.csv").set_index(["model", "window"])
e_ = "yearly refits 2022-01..2026-10"
want("E1 without swans", SWN.loc[("E1", e_), "diff"], 2, True, ctx=c); want("its t", SWN.loc[("E1", e_), "t"], ctx=c)
_d = [x.mean() for x in DROP] + [SWN.loc[k, "diff"] for k in (("E2", e_), ("E3", e_), ("F rebuild", "2023-01..2026-10"))]
_t = [nw_t(x) for x in DROP] + [SWN.loc[k, "t"] for k in (("E2", e_), ("E3", e_), ("F rebuild", "2023-01..2026-10"))]
assert max(abs(x) for x in _d) < 1, _d                             # "change by less than 1 bps/day either way"
want("the other six, largest |t|", max(abs(x) for x in _t), ctx=c)
c = "{p:roles}"
RO = pd.read_csv(T / "team_roles.csv").set_index("count_from")
want("C with the count of F*, val", RO.loc["F rebuild", "val"], sign=True, ctx=c); want("test", RO.loc["F rebuild", "test"], sign=True, ctx=c)
both = (RO["val"] + RO["test"]).loc[["G", "D2", "E1", "E2", "F rebuild"]]
want("fixed rule, both phases", RO.loc["C", "val"] + RO.loc["C", "test"], ctx=c); want("borrowed counts, lowest", both.min(), ctx=c); want("highest", both.max(), ctx=c)
assert both.idxmin() == "D2" and both.idxmax() == "E2"
RP = pd.read_csv(T / "rules_pairs.csv").set_index("test")
want("market gate, full backtest", RP.loc["gated_up_cap - beta_neutral_cap", "diff"], ctx=c, opt=True); want("its t", RP.loc["gated_up_cap - beta_neutral_cap", "nw_t"], ctx=c, opt=True)
s2 = S0[S0["date"].between(*STAGE2)].reset_index(drop=True)
want("market gate, test total", daily(s2, "gated_up_cap", day, gate=STAGE2[0]).sum() / 100, 2, ctx=c, opt=True); want("fixed rule, test total", daily(s2).sum() / 100, 2, sign=True, ctx=c, opt=True)
c = "{p:stock}"
ST = pd.read_csv(T / "team_stock.csv", header=[0, 1], index_col=0).xs("acc", axis=1, level=1)
models = ["A", "C", "D", "D2", "E1", "E2", "E3", "F rebuild", "G"]
want("lowest accuracy of a stock", ST[models].min().min(), 0, ctx=c, opt=True); want("highest", ST[models + ["all 0s"]].max().max(), 0, ctx=c, opt=True)
want("noise sd, 113 days", 50 / np.sqrt(113), ctx=c); want("sd across stocks, lowest", ST[models].std().min(), ctx=c, opt=True); want("highest", ST[models].std().max(), ctx=c, opt=True)
best = ST[models].idxmax(axis=1).value_counts()
want("E2 best for", best["E2"], 0, ctx=c, opt=True); want("E1", best["E1"], 0, ctx=c, opt=True); want("F*", best["F rebuild"], 0, ctx=c, opt=True); want("C", best["C"], 0, ctx=c, opt=True)
from scipy.stats import spearmanr
want("E2 vs all 0s", spearmanr(ST["E2"], ST["all 0s"])[0], 2, ctx=c, opt=True)
LS = pd.read_csv(T / "team_stock_long.csv", header=[0, 1], index_col=0)
want("noise sd, 1,083 days", 50 / np.sqrt(1083), ctx=c)
want("C lowest", LS[("C", "acc")].min(), ctx=c); want("C highest", LS[("C", "acc")].max(), ctx=c); want("C sd", LS[("C", "acc")].std(), ctx=c, opt=True)
assert str(LS[("C", "acc")].idxmin()) == "2412" and str(LS[("C", "acc")].idxmax()) == "3008"
want("C accuracy, halves", spearmanr(LS[("C", "acc1")], LS[("C", "acc2")])[0], 2, True, ctx=c)
top = LS[("C", "score")].sort_values()
assert [str(i) for i in top.index[-3:]] == ["6669", "3017", "3661"] and str(top.index[0]) == "2330"
for v_ in top.iloc[-3:]:
    want("C best stocks", v_, ctx=c, opt=True)
want("C on TSMC", top.iloc[0], ctx=c, opt=True)
EW = pd.read_csv(T / "team_e_wf.csv", index_col=0, parse_dates=True)
pair("E1 - E2", EW["E1"], EW["E2"], ctx=c, sign=False); want("E1 - E3", (EW["E1"] - EW["E3"]).mean(), ctx=c, opt=True)
want("E1 higher than E2 on", ((LS[("E1", "score")] - LS[("E2", "score")]) > 0).sum(), 0, ctx=c, opt=True)
SP = pd.read_csv(T / "team_stock_splits.csv").set_index(["split", "against"])
want("written-down test", SP.loc[("2024-01-01", "E2"), "rho"], 2, True, ctx=c); want("its p", SP.loc[("2024-01-01", "E2"), "p_two_sided"], 2, ctx=c)
want("split mid-2024", SP.loc[("2024-07-01", "E2"), "rho"], 2, True, ctx=c); want("split 2025", SP.loc[("2025-01-01", "E2"), "rho"], 2, True, ctx=c)
want("against C", SP.loc[("2024-01-01", "C"), "rho"], 2, ctx=c)
want("E1 higher than C on", ((LS[("E1", "score")] - LS[("C", "score")]) > 0).sum(), 0, ctx=c)
c = "300 models, once"
want("E1 backtest", EW["E1"].mean(), ctx=c); want("its t", nw_t(EW["E1"]), ctx=c)
want("C on those days", C.reindex(EW.index).mean(), ctx="The five criteria")
want("F* backtest", rs.mean(), ctx="0.24 s, 29 times"); want("its t", nw_t(rs), ctx="0.24 s, 29 times")
TT = pd.read_csv(T / "team_time.csv").set_index("part")["seconds"]
want("G fit time", TT["G total"], 0, ctx="41 s, 29 times"); want("H fit time", TT["H: 10 MLPs, 12 epochs, 70% of days each"], 0, ctx="16 s, 29 times")
c = "Best long record"
x = EW["E1"] - C.reindex(EW.index); want("C - E1", -x.mean(), ctx=c); want("its t", -nw_t(x), ctx=c)
x = rs - cc; want("C - F*", -x.mean(), ctx=c); want("its t", -nw_t(x), ctx=c)
want("C behind all 0s in the test", tm("all 0s", "test", "total_pct") - tm("C", "test", "total_pct"), ctx="No view of the market")
se = lambda k, ph, n: tm(k, ph, "se") * n / 100      # noqa: E731
v1 = [se(k, "val", 84) for k in OURS + ("E1", "F", "G", "D2")]; v2 = [se(k, "test", 29) for k in OURS + ("E1", "F", "G", "D2")]
print("   standard error of a total: validation", round(min(v1), 1), "to", round(max(v1), 1), "| test", round(min(v2), 1), "to", round(max(v2), 1))
want("perfect, val", tm("perfect", "val", "total_pct"), 2, ctx="Perfect foresight"); want("perfect, test", tm("perfect", "test", "total_pct"), 2, ctx="Perfect foresight")
want("E1 on its 80 days", tm("E1 answered days", "val", "total_pct"), 2, ctx="Perfect foresight")

# ---- extremes explained from the design of the approaches (PLAN.md, 04:10 and 04:20 Dec 30): read-outs of stored values, no refit ----
c = "{p:split}"
LV = 100 * pd.read_pickle(CACHE / "mix/recency_level.pkl")           # the intercept of E* each morning, in bps
lt, lvv = LV.loc[STAGE2[0]:STAGE2[1]], LV.loc[STAGE1[0]:STAGE1[1]]
assert len(lt) == 29 and (lt < 0).all()
want("intercept of E*, test mean", lt.mean(), 0, True, ctx=c); want("validation mean", lvv.mean(), 0, True, ctx=c)
print(f"    intercept of E*: validation mean {lvv.mean():+.1f} bps, below zero on {(lvv < 0).sum()} of {len(lvv)} days, test mean {lt.mean():+.1f} bps")
want("E* ones a day, test", tm("F rebuild", "test", "n_up"), 0, ctx=c); want("E* ones a day, validation", tm("F rebuild", "val", "n_up"), 0, ctx=c)
FAM = pd.read_csv(T / "importance_family.csv", index_col=0)
top3 = ["Recent returns, momentum", "Institutional flows, holdings", "Long-run day/night tendency"]
assert list(FAM["ridge_share"].sort_values(ascending=False).index[:3]) == top3 and list(FAM["lgbm_share"].sort_values(ascending=False).index[:3]) == top3
want("three families, share of A's weights", FAM.loc[top3, "ridge_share"].sum(), 0, ctx=c); want("share of B's SHAP values", FAM.loc[top3, "lgbm_share"].sum(), 0, ctx=c)
IN = pd.read_csv(T / "importance_inputs.csv", index_col=0)
assert IN["ridge_bps_per_sd"].abs().idxmax() == "xs_trust_net_1" and IN["lgbm_mean_abs_shap_bps"].idxmax() == "trust_net_1"   # the largest single input in both
want("largest weight of A", IN.loc["xs_trust_net_1", "ridge_bps_per_sd"], sign=True, ctx=c)
assert all(tm(k, "test", "market_pct") < 0 for k in OURS) and all(tm(k, "test", "market_pct") > 0 for k in ("E1", "E2", "E3", "F rebuild", "G", "D2"))   # only A-C lose on the market
want("E2 test total", tm("E2", "test", "total_pct"), ctx="{p:acc}")
assert tm("D", "val", "total_pct") == max(tm(k, "val", "total_pct") for k in OURS + ("E1", "E2", "E3", "F", "G", "D2"))   # C is first in validation
c = "{p:swing}"
v = [tm(k, p_, "n_up") for k in OURS for p_ in ("val", "test")]; want("ones a day A-C, both phases, low", min(v), 0, ctx=c); want("high", max(v), 0, ctx=c)
both_ = pd.concat([val, tst])
r0 = {k: np.corrcoef(both_[k], both_["all 0s"])[0, 1] for k in ("A", "C", "D", "E1", "E2", "E3", "F rebuild", "G", "D2")}
want("A-C with all 0s, highest correlation", max(r0[k] for k in OURS), 2, ctx=c); want("D2 with all 0s", r0["E2"], 2, ctx=c)
assert min(r0[k] for k in ("E1", "E2", "E3", "F rebuild", "G", "D2")) > .5, r0
want("sd D2 val", tm("E2", "val", "sd"), 0, ctx=c); want("sd D2 test", tm("E2", "test", "sd"), 0, ctx=c)
want("sd all 0s val", tm("all 0s", "val", "sd"), 0, ctx=c); want("sd all 0s test", tm("all 0s", "test", "sd"), 0, ctx=c)
want("D2 ones a day, val", tm("E2", "val", "n_up"), 0, ctx=c); want("D2 ones a day, test", tm("E2", "test", "n_up"), 0, ctx=c)
SID = {str(x) for x in panel()[2]}
_g = pd.read_csv(CACHE / "team/neural_network.csv", dtype={"id": str}, parse_dates=["date"])
n_g = _g[_g["id"].isin(SID)].groupby("date")["pred"].sum()
_e = RE[RE["sid"].astype(str).isin(SID)]
n_e = (_e["s"] > 0).groupby(_e["date"]).sum()
same = lambda n: int(((n.loc[STAGE2[0]:STAGE2[1]] <= 5) | (n.loc[STAGE2[0]:STAGE2[1]] >= 45)).sum())      # noqa: E731
want("test days with nearly equal answers, G", same(n_g), 0, ctx=c); want("E*", same(n_e), 0, ctx=c)
mb = 1e4 * day["m"]
for k, lab, n_, ones_, when in (("E2", "D2", None, None, "2026-11-23"), ("F rebuild", "E*", n_e, 0, "2026-12-03"), ("D2", "G", n_g, 3, "2026-12-16")):
    i = tst[k].idxmin()
    assert i == pd.Timestamp(when), (lab, i)
    want(f"worst test day of {lab}, loss", -tst.loc[i, k], 0, ctx=c); want("market move that day", mb[i], 0, ctx=c)
    assert n_ is None or int(n_[i]) == ones_, (lab, i, n_[i])
c = "{p:swan"
want("intercept of E*, morning of the first crash", lt.iloc[0], 0, True, ctx=c)
aft = lt.loc["2026-11-21":]
want("after the third crash, highest", aft.max(), 0, True, ctx=c); want("lowest", aft.min(), 0, True, ctx=c)
want("market-wide inputs in B's SHAP values", FAM.loc["Market-wide inputs", "lgbm_share"], ctx=c); assert FAM.loc["Market-wide inputs", "ridge"] == 0
want("B with the count of D2, val", RO.loc["E2", "val"], sign=True, ctx="{p:roles}"); want("test", RO.loc["E2", "test"], sign=True, ctx="{p:roles}")
_rec = pd.read_csv(T / "recency_all.csv").set_index(["window", "rule"]).loc[("2023-Oct 26", "cut_recency")]
want("B with the count of E*, backtest loss", -_rec["diff"], ctx="{p:roles}"); want("its t", _rec["t"], ctx="{p:roles}")

print("\nplaceholders left:", re.findall(r"@[A-Z]+@", ALL))
print("numbers not found:", bad)
sys.exit(bad > 0)
