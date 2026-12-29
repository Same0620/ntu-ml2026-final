"""Mixing models by role (PLAN.md, amendment 5).
    python mix.py grid <ranker>            any model ranks, any model cuts -> cache/mix/<ranker>.pkl (0/1 per rule); 2023-01 .. 2024-12
    python mix.py stack                    pipelines on finished scores    -> cache/mix/stack.pkl
    python mix.py jobs <name> [...]        new LightGBM fits, quick setup  -> cache/preds/explore/<name>.pkl
    python mix.py full|confirm <name> lo hi  the same in the full setup on months lo..hi
    python mix.py table                    scoreboard -> tables/mix_*.csv
MIX_END=2026-10-31 extends grid, stack and table to the end of the walk-forward (only after the confirmation decision);
MIX_END=contest (with REPORT_PANEL=_final): second stage fitted once on the walk-forward days, scores of the one fit before Nov 16."""
import os
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor

from common import CACHE, HERE, KEEP, ROOT, STAGE2, daily, nw_t, panel
from src.core.decisions import decide
from src.core.method import rank_features, training_target
from src.methods.lightgbm.method import PARAMS

warnings.filterwarnings("ignore")
END = os.environ.get("MIX_END", "2024-12-31")
CONTEST = END == "contest"
if CONTEST:
    END = "2026-12-31"
TAG = "" if END == "2024-12-31" else "_contest" if CONTEST else "_all"
OUT = CACHE / "mix"
OUT.mkdir(exist_ok=True)
SIX = ["ridge_res", "lgbm_bag", "mlp_mse", "mlp_soft", "attn_mse", "attn_soft"]
RANKERS = ["ridge_res", "lgbm_bag", "mlp_mse", "attn_soft", "avg"]
DAY = dict(n_estimators=100, num_leaves=4, learning_rate=.03, min_child_samples=50, colsample_bytree=.5, subsample=.7, subsample_freq=1, verbose=-1, n_jobs=2)


def load(name):
    files = sorted((CACHE / "preds/wf").glob(f"{name}_20??-??_20??-??.pkl"))
    p = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    if CONTEST:
        q = pd.read_pickle(CACHE / f"preds/static/{name}.pkl")
        p = pd.concat([p, q[q["month"] == "stage2"]], ignore_index=True)
    return p[p["date"] <= END].sort_values(["date", "sid"]).reset_index(drop=True)


def zday(p, s):
    g = pd.Series(np.asarray(s, float), p.index).groupby(p["date"])
    return (g.transform(lambda x: (x - x.mean()) / x.std())).to_numpy()


def ranker(name):
    if name != "avg":
        return load(name)
    P = [load(n) for n in ("ridge_res", "lgbm_bag", "mlp_mse")]
    assert all((P[0][["date", "sid"]] == q[["date", "sid"]]).all().all() for q in P)
    return P[1].assign(s=sum(zday(q, q["s"]) for q in P) / 3)


def scaler(X):
    mu, sd = X.mean(), X.std() + 1e-12
    return lambda Z: ((Z - mu) / sd).clip(-5, 5).fillna(0).to_numpy()


def lgbm_day(X, y, Z, seeds=5):
    return sum(lgb.LGBMRegressor(**DAY, random_state=k).fit(X, y).predict(Z) for k in range(seeds)) / seeds


def net_day(X, y, Z, seeds=10):
    mu, sd = y.mean(), y.std()
    return mu + sd * sum(MLPRegressor((16,), alpha=10, max_iter=300, random_state=k).fit(X, (y - mu) / sd).predict(Z) for k in range(seeds)) / seeds


def knn_day(X, y, Z, k=50):
    d = ((Z[:, None, :] - X[None, :, :]) ** 2).sum(2)
    return y[np.argsort(d, axis=1)[:, :k]].mean(1)


def blocks():
    """(first day, last day) of every test block; the second stage trains on all days before the first."""
    if CONTEST:
        return [tuple(map(pd.Timestamp, STAGE2))]
    return [(mo.start_time, mo.end_time) for mo in pd.period_range("2023-01", pd.Period(END, "M"), freq="M")]


def market_model(day):
    """LightGBM forecast of the average move of the 50 stocks, refitted monthly on all earlier days since 2020."""
    m = day["m"]
    X = day.drop(columns="m").assign(sd20=m.shift(1).rolling(20).std(), mean5=m.shift(1).rolling(5).mean())
    out = []
    for lo, hi in blocks():
        tr, te = (X.index < lo) & m.notna().to_numpy(), (X.index >= lo) & (X.index <= hi)
        y = m[tr]
        lim = 4 * 1.4826 * np.median(np.abs(y - y.median()))
        out.append(pd.Series(lgbm_day(X[tr], y.clip(-lim, lim).to_numpy(), X[te]), X.index[te]))
    return pd.concat(out)


def grid(name):
    from decision import curves, day, day_inputs, top_share
    p = ranker(name)
    X, best = day_inputs(p), curves(p).to_numpy().argmax(1) / 50
    share = {k: [] for k in ("ridge", "LightGBM", "network", "neighbours")}
    slope = {}
    for lo, hi in blocks():
        tr, te = X.index < lo, (X.index >= lo) & (X.index <= hi)
        f = scaler(X[tr])
        A, B, y = f(X[tr]), f(X[te]), best[tr]
        got = dict(ridge=Ridge(alpha=tr.sum()).fit(A, y).predict(B), LightGBM=lgbm_day(A, y, B), network=net_day(A, y, B), neighbours=knn_day(A, y, B))
        for k, v in got.items():
            share[k].append(pd.Series(np.clip(v, 0, 1), X.index[te]))
        old = p[p["date"] < lo]
        rr = old["r"] - old["beta_mkt_250"].fillna(1) * old["date"].map(day["m"])
        slope[lo] = max((old["s"] * rr).sum() / (old["s"] ** 2).sum(), 0)
    share = {k: pd.concat(v) for k, v in share.items()}
    share["average"] = sum(share.values()) / 4
    q = p[p["date"] >= blocks()[0][0]].reset_index(drop=True)
    Y = {"default": decide(q, q["s"], None, "beta_neutral_cap", "r_res"), "25/25": decide(q, q["s"], None, "balanced", "r_res")}
    Y |= {k: top_share(q, v).to_numpy() for k, v in share.items()}
    c = pd.Series(slope).sort_index().reindex(q["date"], method="ffill").to_numpy()
    Y["market model"] = decide(q, c * q["s"], market_model(day), "ev", "r_res")
    o = pd.DataFrame(Y).assign(date=q["date"], sid=q["sid"], r=q["r"])
    o.to_pickle(OUT / f"grid_{name}{TAG}.pkl")
    print(name, "done", {k: round(np.corrcoef(v.reindex(X.index[X.index >= blocks()[0][0]]), best[X.index >= blocks()[0][0]])[0, 1], 3) for k, v in share.items()}, flush=True)


def gate(Z, G, r, di, tr, te, seeds=5):
    """softmax gate on day inputs G (days x inputs) over experts Z (rows x experts); di: day number of each row."""
    import torch
    out = 0
    n = di.max() + 1
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)   # noqa: E731
    Zt, Gt, rt, d = T(Z), T(G), T(r / np.std(r[tr])), torch.tensor(di)
    a, b = torch.tensor(np.flatnonzero(tr)), torch.tensor(np.flatnonzero(te))

    def score(net, i):
        s = (torch.softmax(net(Gt[d[i]]), 1) * Zt[i]).sum(1)
        k = torch.zeros(n).index_add_(0, d[i], torch.ones(len(i)))
        sd = (torch.zeros(n).index_add_(0, d[i], s ** 2) / k.clamp(min=1)).sqrt()
        return s / sd[d[i]].clamp(min=1e-6)
    for k in range(seeds):
        torch.manual_seed(k)
        net = torch.nn.Linear(G.shape[1], Z.shape[1])
        torch.nn.init.normal_(net.weight, std=.01), torch.nn.init.zeros_(net.bias)
        opt = torch.optim.AdamW(net.parameters(), 1e-2, weight_decay=1.0)
        for _ in range(200):
            opt.zero_grad()
            (-(torch.tanh(score(net, a)) * rt[a]).mean()).backward()
            opt.step()
        with torch.no_grad():
            out = out + score(net, b).numpy() / seeds
    return out


def stack():
    from decision import day_inputs
    P = {n: load(n) for n in SIX}
    b = P["lgbm_bag"]
    df, feats, sids, day = panel()
    x = b[["date", "sid"]].merge(df[["date", "sid", "r_res"]], how="left")
    y = x["r_res"].fillna(0).clip(*x["r_res"].quantile([.005, .995])).to_numpy()
    Z = np.column_stack([zday(p, p["s"]) for p in P.values()])
    G = day_inputs(b)
    glob = [c for c in day.columns if c != "m"]
    L = np.column_stack([Z, Z.std(1), b["beta_mkt_250"], day[glob].reindex(b["date"]).to_numpy()])
    di = G.index.get_indexer(b["date"])
    ind = b["sid"].map(pd.read_csv(ROOT / "data/live/meta/stocks.csv", dtype=str).set_index("sid")["industry_code"].rename(index=type(b["sid"].iloc[0])))
    group = np.where(ind.isin([str(i) for i in range(24, 32)]), "electronics", np.where(ind == "17", "finance", "other"))
    print(pd.Series(group[-50:]).value_counts().to_dict())
    yhat = {n: decide(p, p["s"], None, "beta_neutral_cap", "r_res") for n, p in P.items()}
    gain = pd.DataFrame({n: (2 * v - 1) * y for n, v in yhat.items()})
    S = {k: np.full(len(b), np.nan) for k in ("stack_ridge", "stack_lgbm", "gate", "industry")}
    picks = {}
    for lo, hi in blocks():
        tr, te = (b["date"] < lo).to_numpy(), ((b["date"] >= lo) & (b["date"] <= hi)).to_numpy()
        S["stack_ridge"][te] = Ridge(alpha=3000).fit(Z[tr], y[tr]).predict(Z[te])
        S["stack_lgbm"][te] = sum(lgb.LGBMRegressor(**{**PARAMS, "n_estimators": 100, "random_state": k}).fit(L[tr], y[tr]).predict(L[te]) for k in range(5)) / 5
        S["gate"][te] = gate(Z, scaler(G[G.index < lo])(G), y, di, tr, te)
        best = gain[tr].groupby(group[tr]).mean().idxmax(axis=1)
        picks[str(lo.date())] = best.to_dict()
        for g, n in best.items():
            i = te & (group == g)
            S["industry"][i] = Z[i, SIX.index(n)]
    print(pd.DataFrame(picks).T.apply(lambda c: c.value_counts().to_dict()).to_dict())
    keep = (b["date"] >= blocks()[0][0]).to_numpy()
    q = b[keep].reset_index(drop=True)
    Y = {"C": yhat["lgbm_bag"][keep]} | {k: decide(q, v[keep], None, "beta_neutral_cap", "r_res") for k, v in S.items()}
    Y["vote"] = ((yhat["ridge_res"] + yhat["lgbm_bag"] + yhat["mlp_mse"]) >= 2).astype(int)[keep]
    rk = q.groupby("date")["s"].rank(ascending=False, method="first").to_numpy()
    n = q.groupby("date")["s"].transform("size").to_numpy()
    nets = Z[keep][:, 2:].mean(1)
    Y["cascade"] = decide(q, np.where(rk <= 15, 100 - rk, np.where(rk > n - 15, -100 - rk, nets)), None, "beta_neutral_cap", "r_res")
    pd.DataFrame(Y).assign(date=q["date"], sid=q["sid"], r=q["r"]).to_pickle(OUT / f"stack{TAG}.pkl")


def jobs(names, periods=None, seeds=(0, 1, 2, 3), df=None):
    """Pairs of first-stage models; every part is a LightGBM with the settings of C (one part is logistic)."""
    full, feats, sids, _ = panel()
    df = full[full["date"] < "2025-01-01"].copy() if df is None else df
    gap = df.sort_values("date").groupby("sid")["r_gap"].shift(-1)                      # r_gap in row t is yesterday's; the shift gives today's
    df["gap"] = gap.reindex(df.index)
    gm = df.groupby("date")["gap"].transform("mean")
    df["gap_res"] = df["gap"] - df["beta_mkt_250"].fillna(1) * gm
    df["sum_res"] = df["gap_res"] + df["r_res"]
    rk, out = rank_features(feats), {n: [] for n in names}
    from explore import QUARTERS
    for q in (QUARTERS if periods is None else periods):
        tr = df[df["date"] < q.start_time]
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        d, y = training_target(tr, "r_res")
        y = np.asarray(y)
        reg = lambda t, D=d: sum(lgb.LGBMRegressor(**{**PARAMS, "random_state": k}).fit(D[feats], t).predict(te[feats]) for k in seeds) / len(seeds)   # noqa: E731
        clf = lambda t: sum(lgb.LGBMClassifier(**{**PARAMS, "objective": "binary", "random_state": k}).fit(d[feats], t).predict_proba(te[feats])[:, 1] for k in seeds) / len(seeds)   # noqa: E731
        S = {}
        if {"dir_size", "ridge_dir_size"} & set(names):
            size = reg(np.abs(y)).clip(1e-4)
        if "dir_size" in names:
            S["dir_only"] = 2 * clf(y > 0) - 1
            S["dir_size"] = S["dir_only"] * size
        if "ridge_dir_size" in names:
            m = LogisticRegression(C=4 / 3e3, max_iter=500).fit(d[rk].fillna(0), y > 0)
            S["ridge_dir_only"] = 2 * m.predict_proba(te[rk].fillna(0))[:, 1] - 1
            S["ridge_dir_size"] = S["ridge_dir_only"] * size
        if "winlose" in names:
            pct = pd.Series(y, d.index).groupby(d["date"]).rank(pct=True).to_numpy()
            S["winlose"] = clf(pct > .8) - clf(pct <= .2)
        if "two_legs" in names:
            e = tr[tr["gap_res"].notna() & tr["r_res"].notna()]
            c = lambda t: t.clip(*t.quantile([.005, .995])).to_numpy()   # noqa: E731
            S["two_legs"] = reg(c(e["sum_res"]), e) - reg(c(e["gap_res"]), e)
        for k, v in S.items():
            out.setdefault(k, []).append(te[KEEP].assign(s=v, month=str(q)))
        print(q, *names, flush=True)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items() if v}


def score(o, cols):
    return pd.DataFrame({c: (1e4 * (2 * o[c] - 1) * o["r"]).groupby(o["date"]).mean() for c in cols})


def line(x, ref):
    d = x - ref
    return dict(bps=x.mean(), sd=x.std(), worst=x.min(), diff=d.mean(), t=nw_t(d) if d.abs().max() > 0 else 0, **{f"y{a}": b for a, b in d.groupby(d.index.year).mean().items()})


def table():
    fmt = dict(index=False, float_format=lambda v: f"{v:.2f}")
    G = {n: pd.read_pickle(OUT / f"grid_{n}{TAG}.pkl") for n in RANKERS}
    cuts = [c for c in G["lgbm_bag"] if c not in ("date", "sid", "r")]
    D = {n: score(o, cuts) for n, o in G.items()}
    ref = D["lgbm_bag"]["default"]
    t = pd.DataFrame([dict(ranker=n, cut=c, ones=G[n].groupby("date")[c].sum().mean(), **line(D[n][c], ref)) for n in RANKERS for c in cuts])
    t.to_csv(HERE / f"tables/mix_grid{TAG}.csv", index=False)
    print("== score, bps/day\n", t.pivot(index="cut", columns="ranker", values="bps").loc[cuts, RANKERS].round(1).to_string())
    print("== t against C with the default rule\n", t.pivot(index="cut", columns="ranker", values="t").loc[cuts, RANKERS].round(1).to_string())
    m = pd.DataFrame([dict(cut=c, **line(sum(D[n][c] for n in RANKERS) / 5, sum(D[n]["default"] for n in RANKERS) / 5)) for c in cuts])
    k = pd.DataFrame([dict(ranker=n, **line(D[n].mean(axis=1), D["lgbm_bag"].mean(axis=1))) for n in RANKERS])
    print("== each cut, averaged over the rankers, against the default cut\n", m.to_string(**fmt), "\n== each ranker, averaged over the cuts, against C\n", k.to_string(**fmt))
    m.to_csv(HERE / f"tables/mix_cuts{TAG}.csv", index=False)
    o = pd.read_pickle(OUT / f"stack{TAG}.pkl")
    S = score(o, [c for c in o if c not in ("date", "sid", "r")])
    assert np.allclose(S["C"], ref)
    s = pd.DataFrame([dict(pipeline=c, ones=o.groupby("date")[c].sum().mean(), **line(S[c], ref)) for c in S])
    s.to_csv(HERE / f"tables/mix_stack{TAG}.csv", index=False)
    print("== pipelines on finished scores\n", s.to_string(**fmt))
    E = CACHE / "preds/explore"
    a, b = pd.read_pickle(E / "base.pkl"), pd.read_pickle(E / "base_23.pkl")
    base = a.assign(s=(a["s"] + b["s"]) / 2)
    from src.core.evaluation import daily_ic
    rows = [dict(pipeline="base, seeds 0-3", ic=daily_ic(base), **line(daily(base), daily(base)))]
    rows += [dict(pipeline=n, ic=daily_ic(p), **line(daily(p), daily(base))) for n in ("dir_only", "dir_size", "ridge_dir_only", "ridge_dir_size", "winlose", "two_legs") if (E / f"{n}.pkl").exists() for p in [pd.read_pickle(E / f"{n}.pkl")]]
    j = pd.DataFrame(rows)
    j.to_csv(HERE / "tables/mix_jobs.csv", index=False)
    print("== models with different jobs, 2022-2024\n", j.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "grid":
        [grid(n) for n in args]
    elif cmd == "stack":
        stack()
    elif cmd == "jobs":
        for k, v in jobs(args).items():
            v.to_pickle(CACHE / f"preds/explore/{k}.pkl")
    elif cmd in ("full", "confirm"):                       # python mix.py full <name> 2022-01 2022-12: monthly refits, 5 seeds
        n, lo, hi = args
        assert cmd == "confirm" or hi <= "2024-12"
        f = panel()[0]
        v = jobs([n], pd.period_range(lo, hi, freq="M"), (0, 1, 2, 3, 4), f[f["date"] <= pd.Period(hi, "M").end_time].copy())[n]
        v.to_pickle(CACHE / f"preds/{cmd}/{n}_{lo}.pkl")
    else:
        table()
