"""All approaches of the team, scored from their 0/1 answers on the same days with one scoring code (PLAN.md, amendment 7).

    REPORT_PANEL=_final python team.py          -> tables/team_*.csv and a printed summary

Inputs in cache/team/ (not in git): E_v1..3.pkl from team_e.py; neural_network.csv and two_layer_ensemble.csv from
github.com/Cjien/ML_FinalProject (predictions/); F/ from github.com/Yangray0124/html_fp (results/E7.7/grid29/by_day.csv, ranking.csv,
results/E7.7/validation/validation.csv, history.csv, report/team_metrics.csv).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import CACHE, HERE, STAGE1, STAGE2, decide, nw_t, panel, swan_days

T = CACHE / "team"
df, feats, sids, day = panel()
R = df[df["sid"].isin(sids)][["date", "sid", "r", "y", "beta_mkt_250"]].copy()
R["sid"] = R["sid"].astype(str)
R = R.set_index(["date", "sid"]).sort_index()
SWAN = swan_days(day["m"], 4)
PH = {"val": STAGE1, "test": STAGE2}
_d = R.index.get_level_values("date")
GRID = R.index[((_d >= STAGE1[0]) & (_d <= STAGE1[1])) | ((_d >= STAGE2[0]) & (_d <= STAGE2[1]))]      # every scored stock-day of the two phases
E_RULES = {1: ("hard", "max_abs", "soft"), 2: ("hard", "max_abs", "soft"), 3: ("soft", "hard_and", "hard_or")}


def phase_of(d):
    d = pd.DatetimeIndex(d)
    return np.where((d >= STAGE1[0]) & (d <= STAGE1[1]), "val", np.where((d >= STAGE2[0]) & (d <= STAGE2[1]), "test", "other"))


def ours(name, mode="static"):
    """0/1 answers of one of our models under the default rule; one fit per phase or refitted every morning (test only)."""
    files = sorted((CACHE / "preds" / mode).glob(f"{name}.pkl" if mode == "static" else f"{name}_??.pkl"))
    p = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    p["sid"] = p["sid"].astype(str)
    out = []
    for _, q in p.groupby("month"):
        q = q.reset_index(drop=True)
        out.append(q[["date", "sid", "s"]].assign(yhat=np.asarray(decide(q, q["s"], None, "beta_neutral_cap", "r_res")).astype(int)))
    return pd.concat(out, ignore_index=True)


def cjien(file):
    p = pd.read_csv(T / file, dtype={"id": str}, parse_dates=["date"]).rename(columns={"id": "sid", "pred": "yhat"})
    return p[p["period"].isin(["validation", "test"])][["date", "sid", "yhat"]].reset_index(drop=True)


def e_version(v):
    return pd.read_pickle(T / f"E_v{v}.pkl")


def attach(a):
    """Join answers with our returns; every scored stock-day must have exactly one answer."""
    a = a.copy()
    a["date"] = pd.to_datetime(a["date"])
    a = a.set_index(["date", "sid"])
    assert not a.index.duplicated().any()
    a = a.join(R, how="left", rsuffix="_own")
    assert a["r"].notna().all(), a[a["r"].isna()].head()
    return a.reset_index()


def daily_parts(a):
    """Per day: score, market bet and stock picking (equation 1), all in bps; count of 1s; share of correct answers."""
    sign = 2 * a["yhat"] - 1
    g = a.groupby("date")
    n = g.size()
    score = 1e4 * (sign * a["r"]).groupby(a["date"]).sum() / 50           # the contest divides by 50
    m = 1e4 * g["r"].sum() / 50
    up = g["yhat"].sum()
    market = (2 * up / 50 - 1) * m
    acc = (a["yhat"] == (a["r"] > 0).astype(int)).groupby(a["date"]).mean()
    return pd.DataFrame(dict(score=score, market=market, picking=score - market, n_up=up, acc=acc, n=n))


def summary(name, d, schedule):
    rows = []
    for ph, (lo, hi) in PH.items():
        x = d.loc[lo:hi]
        if not len(x):
            continue
        s = x["score"]
        sw = s.index.isin(SWAN)
        rows.append(dict(approach=name, schedule=schedule, phase=ph, days=len(s), total_pct=s.sum() / 100, bps=s.mean(), sd=s.std(),
                         se=s.std() / np.sqrt(len(s)), t=nw_t(s), worst=s.min(), best=s.max(), pos_days=100 * (s > 0).mean(),
                         acc=100 * (x["acc"] * x["n"]).sum() / x["n"].sum(), market_pct=x["market"].sum() / 100,
                         picking_pct=x["picking"].sum() / 100, n_up=x["n_up"].mean(), calm_pct=s[~sw].sum() / 100,
                         swan_pct=s[sw].sum() / 100, calm_bps=s[~sw].mean(), ratio=s.mean() / s.std(), missing=int(50 * len(s) - x["n"].sum())))
    return rows


def main():
    (HERE / "tables").mkdir(exist_ok=True)
    A = {}                                                    # name -> (answers, schedule)
    for key, n in (("A", "ridge_res"), ("B", "fridge"), ("C", "lgbm_bag"), ("D", "mlp_mse")):
        A[key] = (ours(n), "one fit")
        A[key + " daily"] = (ours(n, "daily"), "daily")
    A["D2"] = (cjien("neural_network.csv"), "daily in test")
    A["G"] = (cjien("two_layer_ensemble.csv"), "daily in test")
    E = {v: e_version(v) for v in (1, 2, 3)}
    # E: the vote rule with the highest validation total, as the author chose
    e_pick = {}
    for v, e in E.items():
        tot = {}
        for r in E_RULES[v]:
            q = attach(e[e["fold"] == "val"][["date", "sid"]].assign(yhat=e.loc[e["fold"] == "val", f"y_pred_{r}"].astype(int)))
            tot[r] = daily_parts(q)["score"].sum() / 100
        e_pick[v] = max(tot, key=tot.get)
        print(f"E v{v}: validation totals by vote rule (%):", {k: round(x, 2) for k, x in tot.items()}, "->", e_pick[v])
        for r in E_RULES[v]:
            q = e[e["fold"].isin(["val", "test"])]
            a = q[["date", "sid"]].assign(yhat=q[f"y_pred_{r}"].astype(int)).set_index(["date", "sid"])["yhat"]
            a = a.reindex(GRID).fillna(0).astype(int).reset_index()          # no answer -> 0, the contest's default for a missing file
            A[f"E{v}" + ("" if r == e_pick[v] else f" {r}")] = (a, "one fit")
            if r == e_pick[v]:
                A[f"E{v} answered days"] = (q[["date", "sid"]].assign(yhat=q[f"y_pred_{r}"].astype(int)).reset_index(drop=True), "one fit")
    rec = pd.read_pickle(CACHE / "mix" / "recency.pkl")
    rec["sid"] = rec["sid"].astype(str)
    rec = rec[rec["date"].between(STAGE1[0], STAGE2[1])]
    A["F rebuild"] = (rec[["date", "sid"]].assign(yhat=(rec["s"] > 0).astype(int)).reset_index(drop=True), "daily")

    rows, D, ANS = [], {}, {}
    for k, (a, sched) in A.items():
        a = a[phase_of(a["date"]) != "other"]
        a = attach(a)
        ANS[k] = a
        D[k] = daily_parts(a)
        rows += summary(k, D[k], sched)
    # baselines
    base = attach(R.reset_index()[["date", "sid"]].assign(yhat=0))
    base = base[phase_of(base["date"]) != "other"]
    for k, v in (("all 0s", 0), ("all 1s", 1), ("perfect", None)):
        b = base.assign(yhat=v if v is not None else (base["r"] > 0).astype(int))
        ANS[k], D[k] = b, daily_parts(b)
        rows += summary(k, D[k], "-")

    # F from the author's own daily scores (percent -> bps): test phase by day, validation as a summary
    byday = pd.read_csv(T / "F" / "by_day.csv", encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    val = pd.read_csv(T / "F" / "validation.csv")
    rank = pd.read_csv(T / "F" / "ranking.csv", encoding="utf-8-sig")
    hist = pd.read_csv(T / "F" / "history.csv")
    for label, (mdl, lam, rho) in {"F": ("D", 2, .01), "F no night": ("C", 2, .01), "F original C": ("C", 1, .1), "F original D": ("D", 1, .1)}.items():
        col = [c for c in byday.columns if c.split() == [mdl, f"lambda={lam:g}", f"rho={rho:g}"]]
        s = 100 * byday[col[0]]
        sw = s.index.isin(SWAN)
        vr = val[(val.model == mdl) & np.isclose(val["lambda"], lam) & np.isclose(val.rho, rho)].iloc[0]
        rk = rank[(rank.model == mdl) & np.isclose(rank["lambda"], lam) & np.isclose(rank.rho, rho)].iloc[0]
        hr = hist[(hist.model == mdl) & np.isclose(hist["lambda"], lam) & np.isclose(hist.rho, rho)].iloc[0]
        D[label] = pd.DataFrame(dict(score=s))
        rows.append(dict(approach=label, schedule="daily", phase="test", days=len(s), total_pct=s.sum() / 100, bps=s.mean(), sd=s.std(),
                         se=s.std() / np.sqrt(len(s)), t=nw_t(s), worst=s.min(), best=s.max(), pos_days=100 * (s > 0).mean(), acc=rk["accuracy_pct"],
                         calm_pct=s[~sw].sum() / 100, swan_pct=s[sw].sum() / 100, calm_bps=s[~sw].mean(), ratio=s.mean() / s.std()))
        rows.append(dict(approach=label, schedule="daily", phase="val", days=int(vr["days"]), total_pct=vr["total_ar_pct"], bps=100 * vr["mean_ar_pct"],
                         sd=100 * vr["daily_sd_pct"], se=100 * vr["daily_sd_pct"] / np.sqrt(vr["days"]), pos_days=100 * vr["positive_days"] / vr["days"],
                         acc=vr["accuracy_pct"], ratio=vr["mean_ar_pct"] / vr["daily_sd_pct"]))
        print(f"{label}: author's 872-day history 2023-01..2026-08: {100 * hr['mean_ar_pct']:.2f} bps/day, total {hr['total_ar_pct']:.2f}%")
    S = pd.DataFrame(rows)
    S.to_csv(HERE / "tables" / "team_main.csv", index=False)
    pd.set_option("display.width", 250)
    for ph in ("val", "test"):
        print(f"\n== {ph}")
        print(S[S.phase == ph].drop(columns=["phase", "se", "best", "ratio"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    pd.DataFrame({k: d["score"] for k, d in D.items()}).to_csv(HERE / "tables" / "team_daily.csv", float_format="%.3f")
    pd.DataFrame({k: d["n_up"] for k, d in D.items() if "n_up" in d}).to_csv(HERE / "tables" / "team_nup.csv")

    # checks against the authors' own numbers
    print("\nchecks (ours vs the authors' numbers, totals):")
    for k, ph, theirs in (("D2", "val", -0.016819), ("D2", "test", 0.124883), ("G", "val", 0.132214), ("G", "test", 0.063956),
                          ("all 0s", "val", -0.017129), ("all 0s", "test", 0.187366), ("E1", "val", 0.102881), ("E1", "test", 0.016197)):
        x = S[(S.approach == k) & (S.phase == ph)]["total_pct"].iloc[0] / 100
        print(f"  {k:7s} {ph:5s} ours {x:+.6f}  theirs {theirs:+.6f}")

    # paired differences against C (one fit), both phases together and each alone
    print("\npaired against C (bps/day, Newey-West t):")
    for k in D:
        if k in ("C", "perfect") or k.startswith("F"):
            continue
        for ph, (lo, hi) in PH.items():
            x = (D[k]["score"] - D["C"]["score"]).loc[lo:hi].dropna()
            if len(x) > 5:
                print(f"  {k:12s} {ph:5s} {x.mean():+7.2f} (t {nw_t(x):+.2f}, {len(x)} days)")
    for label in ("F", "F original C"):
        x = (D[label]["score"] - D["C daily"]["score"]).dropna()
        print(f"  {label:12s} test  {x.mean():+7.2f} (t {nw_t(x):+.2f}, {len(x)} days) against C refitted daily")

    # correlation of daily scores (how different are the approaches?) and of the stock-picking parts
    keys = [k for k in ("A", "B", "C", "D", "D2", "E1", "E2", "E3", "F rebuild", "G") if k in D]
    both = pd.DataFrame({k: D[k]["score"] for k in keys})
    pick = pd.DataFrame({k: D[k]["picking"] for k in keys})
    print("\ncorrelation of daily scores, 113 days:\n", both.corr().round(2).to_string())
    print("\ncorrelation of daily stock-picking parts, 113 days:\n", pick.corr().round(2).to_string())
    both.corr().to_csv(HERE / "tables" / "team_corr.csv", float_format="%.3f")
    pick.corr().to_csv(HERE / "tables" / "team_corr_picking.csv", float_format="%.3f")
    wide = pd.DataFrame({k: ANS[k].set_index(["date", "sid"])["yhat"] for k in keys}).dropna()
    agree = pd.DataFrame({a: {b: (wide[a] == wide[b]).mean() for b in keys} for a in keys})
    print("\nshare of identical answers:\n", agree.round(2).to_string())
    agree.to_csv(HERE / "tables" / "team_agree.csv", float_format="%.3f")

    # roles: C ranks, another approach supplies the number of 1s
    c = ANS["C"].sort_values(["date", "s"], ascending=[True, False])
    c["rank"] = c.groupby("date").cumcount()
    print("\nC ranks, the count of 1s comes from another approach (totals in %, validation / test):")
    rr = []
    for k in ("C", "G", "D2", "E1", "E2", "E3", "F rebuild", "A", "D"):
        n = D[k]["n_up"]
        q = c.assign(yhat=(c["rank"] < c["date"].map(n)).astype(int))
        d = daily_parts(q)["score"]
        own = D[k]["score"]
        rr.append(dict(count_from=k, val=d.loc[STAGE1[0]:STAGE1[1]].sum() / 100, test=d.loc[STAGE2[0]:STAGE2[1]].sum() / 100,
                       own_val=own.loc[STAGE1[0]:STAGE1[1]].sum() / 100, own_test=own.loc[STAGE2[0]:STAGE2[1]].sum() / 100,
                       n_val=n.loc[STAGE1[0]:STAGE1[1]].mean(), n_test=n.loc[STAGE2[0]:STAGE2[1]].mean(),
                       n_sd_val=n.loc[STAGE1[0]:STAGE1[1]].std(), n_sd_test=n.loc[STAGE2[0]:STAGE2[1]].std()))
    rr = pd.DataFrame(rr)
    rr.to_csv(HERE / "tables" / "team_roles.csv", index=False)
    print(rr.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # per stock, 113 days: share of correct answers and total contribution (percent of score) per approach
    st = {}
    for k in keys + ["all 0s"]:
        a = ANS[k]
        ok = (a["yhat"] == (a["r"] > 0).astype(int))
        st[(k, "acc")] = 100 * ok.groupby(a["sid"]).mean()
        st[(k, "total")] = 100 * ((2 * a["yhat"] - 1) * a["r"]).groupby(a["sid"]).sum() / 50
        st[(k, "edge")] = 1e4 * ((2 * a["yhat"] - 1) * (a["r"] - a.groupby("date")["r"].transform("mean"))).groupby(a["sid"]).mean()
    st = pd.DataFrame(st)
    st.to_csv(HERE / "tables" / "team_stock.csv", float_format="%.3f")
    acc = st.xs("acc", axis=1, level=1)
    print("\nper stock, share of correct answers (%), 113 days: mean, sd across stocks, min, max")
    print(acc.agg(["mean", "std", "min", "max"]).round(1).to_string())
    print("\nrank correlation across the 50 stocks of the per-stock accuracy, between approaches:\n", acc.corr(method="spearman").round(2).to_string())
    names = df.drop_duplicates("sid").set_index("sid")
    top = acc.assign(spread=acc[keys].max(axis=1) - acc[keys].min(axis=1), best=acc[keys].idxmax(axis=1), mean=acc[keys].mean(axis=1))
    print("\nstocks by average accuracy over the approaches (top 6, bottom 6):")
    print(pd.concat([top.sort_values("mean").tail(6), top.sort_values("mean").head(6)]).round(1).to_string())
    print("\nhow often is each approach the best for a stock:", top["best"].value_counts().to_dict())

    # E per stock against E pooled, yearly refits 2022 .. 2026-10 (the longer test of "better alone")
    W = {}
    for v in (1, 2, 3):
        e = E[v][E[v]["fold"].str.startswith("wf")]
        W[v] = attach(e[["date", "sid"]].assign(yhat=e[f"y_pred_{e_pick[v]}"].astype(int)).reset_index(drop=True))
    print("\nE, yearly refits 2022-01 .. 2026-10:")
    wd = {v: daily_parts(W[v]) for v in W}
    for v in W:
        s = wd[v]["score"]
        print(f"  v{v} ({e_pick[v]}): {s.mean():.2f} bps/day (t {nw_t(s):.1f}), sd {s.std():.0f}, {len(s)} days, market part {wd[v]['market'].mean():+.2f}, "
              f"picking {wd[v]['picking'].mean():+.2f}, 1s {wd[v]['n_up'].mean():.1f}; by year {s.groupby(s.index.year).mean().round(1).to_dict()}")
    ours_wf = pd.read_csv(HERE / "tables" / "wf_daily.csv", index_col=0, parse_dates=True).reindex(wd[1].index)
    print("  our backtest on the same days: " + ", ".join(f"{k} {ours_wf[k].mean():.2f}" for k in ("ridge_res", "lgbm_bag", "mlp_mse")))
    for v in W:
        x = (wd[v]["score"] - ours_wf["lgbm_bag"]).dropna()
        print(f"  v{v} - C: {x.mean():+.2f} (t {nw_t(x):+.2f}, {len(x)} days)")
    a0 = -1e4 * day["m"].reindex(wd[1].index)
    print(f"  all 0s on these days: {a0.mean():.2f} bps/day")
    for a, b in ((1, 2), (1, 3), (2, 3)):
        x = (wd[a]["score"] - wd[b]["score"]).dropna()
        print(f"  v{a} - v{b}: {x.mean():+.2f} (t {nw_t(x):+.2f})")
    pd.DataFrame({f"E{v}": wd[v]["score"] for v in W}).to_csv(HERE / "tables" / "team_e_wf.csv", float_format="%.3f")
    g = {}
    for v in (1, 2):
        w = W[v]
        w["c"] = (2 * w["yhat"] - 1) * w["r"] * 1e4
        w["ok"] = (w["yhat"] == (w["r"] > 0).astype(int)).astype(float)
        w["half"] = np.where(w["date"] < "2024-01-01", "h1", "h2")
        g[v] = w
    gain = (g[1].groupby(["sid", "half"])["c"].mean() - g[2].groupby(["sid", "half"])["c"].mean()).unstack()
    gacc = 100 * (g[1].groupby(["sid", "half"])["ok"].mean() - g[2].groupby(["sid", "half"])["ok"].mean()).unstack()
    rho, p = spearmanr(gain["h1"], gain["h2"])
    rho2, p2 = spearmanr(gacc["h1"], gacc["h2"])
    print(f"  own model minus pooled model, per stock: score gain 2022-23 vs 2024-26, Spearman {rho:+.2f} (two-sided p {p:.2f}); "
          f"accuracy gain {rho2:+.2f} (p {p2:.2f})")
    allg = g[1].groupby("sid")["c"].mean() - g[2].groupby("sid")["c"].mean()
    alla = 100 * (g[1].groupby("sid")["ok"].mean() - g[2].groupby("sid")["ok"].mean())
    print(f"  stocks where the own model scores higher: {(allg > 0).sum()} of 50; accuracy higher: {(alla > 0).sum()} of 50; "
          f"sd of the accuracy gain across stocks {alla.std():.2f} points; expected from noise alone about {100 * np.sqrt(2 * .25 / g[1].groupby('sid').size().mean()):.2f}")
    pd.DataFrame(dict(gain_h1=gain["h1"], gain_h2=gain["h2"], acc_h1=gacc["h1"], acc_h2=gacc["h2"], gain=allg, acc=alla,
                      acc_own=100 * g[1].groupby("sid")["ok"].mean(), acc_pooled=100 * g[2].groupby("sid")["ok"].mean())).to_csv(
        HERE / "tables" / "team_e_stock.csv", float_format="%.3f")


def long_stock():
    """Per stock over the long window: C (monthly refits, default rule) and E per stock / pooled (yearly refits), same days."""
    files = sorted((CACHE / "preds" / "wf").glob("lgbm_bag_20??-??_20??-??.pkl"))
    p = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    p["sid"] = p["sid"].astype(str)
    p["yhat"] = np.asarray(decide(p, p["s"], None, "beta_neutral_cap", "r_res")).astype(int)
    out, KEEPX = {}, {}
    X = {"C": p[["date", "sid", "yhat", "r"]]}
    for v, rule in ((1, "max_abs"), (2, "hard"), (3, "soft")):
        e = pd.read_pickle(T / f"E_v{v}.pkl")
        e = e[e["fold"].str.startswith("wf")]
        X[f"E{v}"] = attach(e[["date", "sid"]].assign(yhat=e[f"y_pred_{rule}"].astype(int)).reset_index(drop=True))[["date", "sid", "yhat", "r"]]
    days = set(X["E1"]["date"])
    X["all 0s"] = X["C"].assign(yhat=0)
    for k, a in X.items():
        a = a[a["date"].isin(days)].copy()
        a["ok"] = (a["yhat"] == (a["r"] > 0).astype(int)).astype(float)
        a["c"] = 1e4 * (2 * a["yhat"] - 1) * a["r"]
        a["edge"] = 1e4 * (2 * a["yhat"] - 1) * (a["r"] - a.groupby("date")["r"].transform("mean"))
        a["h"] = np.where(a["date"] < "2024-01-01", 1, 2)          # the split written down in amendment 7: 2022-23 against 2024-26
        KEEPX[k] = a
        g = a.groupby("sid")
        out[(k, "acc")], out[(k, "score")], out[(k, "edge")] = 100 * g["ok"].mean(), g["c"].mean(), g["edge"].mean()
        for h in (1, 2):
            gh = a[a["h"] == h].groupby("sid")
            out[(k, f"acc{h}")], out[(k, f"edge{h}")], out[(k, f"score{h}")] = 100 * gh["ok"].mean(), gh["edge"].mean(), gh["c"].mean()
    L = pd.DataFrame(out)
    vol = 1e4 * X["C"][X["C"]["date"].isin(days)].groupby("sid")["r"].std()
    L[("stock", "sd_r")] = vol
    L[("stock", "down")] = 100 * (X["C"][X["C"]["date"].isin(days)].assign(d=lambda z: (z["r"] <= 0)).groupby("sid")["d"].mean())
    L.to_csv(HERE / "tables" / "team_stock_long.csv", float_format="%.3f")
    n = len(days)
    print(f"\nper stock over {n} days (2022-01 .. 2026-10), noise sd of an accuracy about {50 / np.sqrt(n):.1f} points")
    for k in ("C", "E1", "E2", "E3", "all 0s"):
        r1, p1 = spearmanr(L[(k, "acc1")], L[(k, "acc2")])
        r2, p2 = spearmanr(L[(k, "edge1")], L[(k, "edge2")])
        print(f"  {k:6s} accuracy mean {L[(k, 'acc')].mean():.1f}, sd across stocks {L[(k, 'acc')].std():.1f}, min {L[(k, 'acc')].min():.1f}, max {L[(k, 'acc')].max():.1f}; "
              f"score/stock mean {L[(k, 'score')].mean():.1f} bps; edge sd {L[(k, 'edge')].std():.1f}; halves: accuracy rho {r1:+.2f} (p {p1:.3f}), edge rho {r2:+.2f} (p {p2:.3f})")
    for k in ("C", "E1"):
        print(f"  {k}: stock score vs the stock's sd of r: Spearman {spearmanr(L[(k, 'score')], vol)[0]:+.2f}; accuracy vs share of down days {spearmanr(L[(k, 'acc')], L[('stock', 'down')])[0]:+.2f}")
    d = L[("E1", "score")] - L[("C", "score")]
    da = L[("E1", "acc")] - L[("C", "acc")]
    d1, d2 = L[("E1", "score1")] - L[("C", "score1")], L[("E1", "score2")] - L[("C", "score2")]
    print(f"  E1 minus C per stock: score higher for {(d > 0).sum()} of 50 stocks, accuracy higher for {(da > 0).sum()}; higher in both halves (score): {((d1 > 0) & (d2 > 0)).sum()}; "
          f"halves rho {spearmanr(d1, d2)[0]:+.2f} (p {spearmanr(d1, d2)[1]:.2f})")
    rows = []
    for split in ("2023-01-01", "2024-01-01", "2024-07-01", "2025-01-01"):          # how much the answer depends on where the window is cut
        for b in ("E2", "E3", "C"):
            g = [KEEPX["E1"][(KEEPX["E1"]["date"] >= split) == h].groupby("sid")["c"].mean() - KEEPX[b][(KEEPX[b]["date"] >= split) == h].groupby("sid")["c"].mean() for h in (False, True)]
            rho, pv = spearmanr(g[0], g[1])
            rows.append(dict(split=split, against=b, rho=rho, p_two_sided=pv, both_halves=int(((g[0] > 0) & (g[1] > 0)).sum())))
    sp = pd.DataFrame(rows)
    sp.to_csv(HERE / "tables" / "team_stock_splits.csv", index=False)
    print("  own model (E1) minus another model, per stock, score gain before and after a split date: rank correlation")
    print(sp.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    a1, a2 = KEEPX["E1"], KEEPX["E2"]
    gain = a1.groupby("sid")["c"].mean() - a2.groupby("sid")["c"].mean()
    drift = (a1.groupby("sid")["yhat"].mean() - a2.groupby("sid")["yhat"].mean()) * 1e4 * a1.groupby("sid")["r"].mean()
    print(f"  E1 - E2 gain per stock against (difference in the share of 1s) x (the stock's mean return): Spearman {spearmanr(gain, drift)[0]:+.2f}; "
          f"share of 1s: E1 {100 * a1['yhat'].mean():.0f}%, E2 {100 * a2['yhat'].mean():.0f}%, E3 {100 * KEEPX['E3']['yhat'].mean():.0f}%, C {100 * KEEPX['C']['yhat'].mean():.0f}%")
    e12 = L[("E1", "score")] - L[("E2", "score")]
    print(f"  E1 minus E2 per stock: score higher for {(e12 > 0).sum()} of 50; picking edge higher for {((L[('E1', 'edge')] - L[('E2', 'edge')]) > 0).sum()}")
    print("  best and worst stocks for C by accuracy:", L[("C", "acc")].sort_values().round(1).head(3).to_dict(), L[("C", "acc")].sort_values().round(1).tail(3).to_dict())
    print("  best and worst stocks for C by score (bps/day of that stock):", L[("C", "score")].sort_values().round(1).head(3).to_dict(), L[("C", "score")].sort_values().round(1).tail(3).to_dict())
    print("  best and worst for E1 by score:", L[("E1", "score")].sort_values().round(1).head(3).to_dict(), L[("E1", "score")].sort_values().round(1).tail(3).to_dict())
    # does the per-stock model's edge come from the stock's own long-run tendency? correlation of the share of 1s per stock with the stock's mean r_res proxy
    e = X["E1"][X["E1"]["date"].isin(days)]
    up = e.groupby("sid")["yhat"].mean()
    mr = 1e4 * (e["r"] - e.groupby("date")["r"].transform("mean")).groupby(e["sid"]).mean()
    print(f"  E1: share of 1s per stock ranges {100 * up.min():.0f}% to {100 * up.max():.0f}%; Spearman with the stock's average relative return {spearmanr(up, mr)[0]:+.2f}")
    cu = X["C"][X["C"]["date"].isin(days)].groupby("sid")["yhat"].mean()
    print(f"  C: share of 1s per stock ranges {100 * cu.min():.0f}% to {100 * cu.max():.0f}%; Spearman with the stock's average relative return {spearmanr(cu, mr)[0]:+.2f}")


def swan_test():
    """E and F trained without the black-swan days (k = 4), paired against keeping them (amendment 7, addendum)."""
    rows = []
    for v, rule in ((1, "max_abs"), (2, "hard"), (3, "soft")):
        keep, drop = pd.read_pickle(T / f"E_v{v}.pkl"), pd.read_pickle(T / f"E_v{v}_drop4.pkl")
        for label, sel in (("yearly refits 2022-01..2026-10", lambda e: e["fold"].str.startswith("wf")), ("validation", lambda e: e["fold"] == "val"),
                           ("test", lambda e: e["fold"] == "test")):
            d = {}
            for k, e in (("keep", keep), ("drop", drop)):
                e = e[sel(e)]
                d[k] = daily_parts(attach(e[["date", "sid"]].assign(yhat=e[f"y_pred_{rule}"].astype(int)).reset_index(drop=True)))
            x = (d["drop"]["score"] - d["keep"]["score"]).dropna()
            rows.append(dict(model=f"E{v}", window=label, days=len(x), keep=d["keep"]["score"].mean(), drop=d["drop"]["score"].mean(), diff=x.mean(), t=nw_t(x),
                             keep_total=d["keep"]["score"].sum() / 100, drop_total=d["drop"]["score"].sum() / 100,
                             market_keep=d["keep"]["market"].mean(), market_drop=d["drop"]["market"].mean(), ones_keep=d["keep"]["n_up"].mean(), ones_drop=d["drop"]["n_up"].mean()))
    d = {}
    for k, f in (("keep", "recency"), ("drop", "recency_drop4")):
        r = pd.read_pickle(CACHE / "mix" / f"{f}.pkl")
        r["sid"] = r["sid"].astype(str)
        r = r[r["date"] >= "2023-01-01"]
        d[k] = daily_parts(attach(r[["date", "sid"]].assign(yhat=(r["s"] > 0).astype(int)).reset_index(drop=True)))
    for label, (lo, hi) in (("2023-01..2026-10", ("2023-01-01", "2026-10-31")), ("validation", STAGE1), ("test", STAGE2)):
        a, b = d["keep"].loc[lo:hi], d["drop"].loc[lo:hi]
        x = (b["score"] - a["score"]).dropna()
        rows.append(dict(model="F rebuild", window=label, days=len(x), keep=a["score"].mean(), drop=b["score"].mean(), diff=x.mean(), t=nw_t(x), keep_total=a["score"].sum() / 100,
                         drop_total=b["score"].sum() / 100, market_keep=a["market"].mean(), market_drop=b["market"].mean(), ones_keep=a["n_up"].mean(), ones_drop=b["n_up"].mean()))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "tables" / "team_swans.csv", index=False)
    print("\ntrained without black-swan days (bps/day; totals in %):")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    lv = pd.concat([pd.read_pickle(CACHE / "mix" / "recency_level.pkl").rename("keep"), pd.read_pickle(CACHE / "mix" / "recency_level_drop4.pkl").rename("drop")], axis=1)
    print("F rebuild, level (weighted mean of past returns, % per day) around the crash:")
    print(lv.loc["2026-11-12":"2026-11-27"].round(3).T.to_string())
    print("  share of test days with a negative level: keep", round(100 * (lv.loc[STAGE2[0]:STAGE2[1], "keep"] < 0).mean()), "% drop", round(100 * (lv.loc[STAGE2[0]:STAGE2[1], "drop"] < 0).mean()), "%")


def combined():
    d = pd.read_csv(HERE / "tables" / "team_daily.csv", index_col=0, parse_dates=True)
    print("\nboth phases together (113 days): total %, mean/sd, t")
    for k in d.columns:
        s = d[k].dropna()
        if len(s) == 113:
            print(f"  {k:18s} {s.sum() / 100:7.2f}  sd {s.std():6.1f}  mean/sd {s.mean() / s.std():+.3f}  t {nw_t(s):+.2f}  worst {s.min():7.1f}  days>0 {100 * (s > 0).mean():.0f}%")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        long_stock()
        combined()
        swan_test()
    else:
        main()
