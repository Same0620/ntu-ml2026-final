"""Three models trained only on 2009-2019 as inputs of LightGBM (PLAN.md, amendment 4).   python experts.py nets | trees"""
import sys

import numpy as np
import pandas as pd
import torch

from common import CACHE, daily, nw_t, panel

E = CACHE / "preds/explore"


def nets():
    from gpu2 import CNN, DEV, GRU, SEQ, Data, draw, fit, old_charts
    D = Data("2024-12-31")
    a, yo = old_charts()
    off = torch.arange(-59, 1, device=DEV)
    fin = torch.isfinite(yo)
    q = torch.quantile(yo[fin][torch.randperm(int(fin.sum()), device=DEV)[:1_000_000]], torch.tensor([.005, .995], device=DEV))
    yc = yo.clamp(q[0], q[1]).nan_to_num(0)
    out = {}
    # GRU: price and volume series of the old decade, flows at the middle rank; scored with flows at the middle rank too
    o_, h_, l_, c_, v_ = (a[..., k].cpu().numpy() for k in range(5))
    lag = lambda x: pd.DataFrame(x).shift(1)
    ser = [lag(c_ / o_ - 1), lag(o_ / pd.DataFrame(c_).shift(1).to_numpy() - 1), lag((h_ - l_) / o_), lag((c_ - l_) / np.where(h_ > l_, h_ - l_, np.nan)),
           lag(np.log(v_ / pd.DataFrame(v_).rolling(20, min_periods=10).mean().to_numpy()))]
    z = np.stack([x.replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True).sub(.5).fillna(0).to_numpy(np.float32) for x in ser], -1)
    QO = torch.tensor(np.concatenate([z, np.zeros((*z.shape[:2], len(SEQ) - 5), np.float32)], -1), device=DEV)
    zn = (D.df.groupby("date")[SEQ].rank(pct=True) - .5).fillna(0)
    zn[SEQ[5:]] = 0
    QN = D.cube(zn)
    ok = fin.clone()
    ok[:60] = False

    def seq(net, Q, i):
        w = Q[(i[:, None] + off).clamp_min(0)]
        n, L, S, K = w.shape
        return net(w.permute(0, 2, 1, 3).reshape(n * S, L, K)).view(n, S)

    def loss(net, i):
        m = ok[i]
        return (m * (seq(net, QO, i) - yc[i]) ** 2).sum() / m.sum().clamp_min(1)

    s = 0
    for sd in (0, 1):
        torch.manual_seed(sd)
        net = fit(GRU(len(SEQ)).to(DEV), loss, (ok.sum(1) >= 20).nonzero().squeeze(1), sd)
        with torch.no_grad():
            s = s + torch.cat([seq(net, QN, i) for i in torch.arange(len(D.dates), device=DEV).split(32)]) / 2
    s[:60] = torch.nan
    out["ex_gru"] = s
    print("gru done", flush=True)
    # chart CNN
    w = a.unfold(0, 20, 1).permute(0, 1, 3, 2)
    oo = torch.zeros_like(fin)
    oo[20:] = torch.isfinite(w[:-1]).all(-1).all(-1)
    oo &= fin
    W = D.ohlcv().unfold(0, 20, 1).permute(0, 1, 3, 2)
    has = torch.zeros_like(D.has)
    has[20:] = torch.isfinite(W[:-1]).all(-1).all(-1)

    def closs(net, i):
        d, k = oo[i].nonzero(as_tuple=True)
        return ((net(draw(w[i[d] - 20, k])) - yc[i[d], k]) ** 2).mean()

    s = torch.full(D.has.shape, torch.nan, device=DEV)
    tot = torch.zeros(int(has.sum()), device=DEV)
    d, k = has.nonzero(as_tuple=True)
    for sd in (0, 1):
        torch.manual_seed(sd)
        net = fit(CNN().to(DEV), closs, oo.any(1).nonzero().squeeze(1), sd, epochs=12, patience=3, batch=8)
        with torch.no_grad():
            tot += torch.cat([net(draw(W[x - 20, y])).float() for x, y in zip(d.split(1024), k.split(1024))]) / 2
    s[d, k] = tot
    out["ex_chart"] = s
    x = pd.concat({n: pd.DataFrame(v.cpu().numpy(), D.dates, D.stocks).stack(future_stack=True) for n, v in out.items()}, axis=1)
    x.index.names = ["date", "sid"]
    x.reset_index().to_pickle(CACHE / "experts_nets.pkl")
    print("charts done", flush=True)


def trees():
    from cpu2 import boost
    from explore import QUARTERS, pretrained
    from src.core.evaluation import daily_ic
    df, feats, sids, _ = panel()
    df = df[df["date"] < "2025-01-01"].merge(pd.read_pickle(CACHE / "experts_nets.pkl"), on=["date", "sid"], how="left")
    df["ex_lgbm"] = pretrained()(df)
    new = ["ex_gru", "ex_chart", "ex_lgbm"]
    df = pd.concat([df, (df.groupby("date")[new].rank(pct=True) - .5).add_prefix("xs_")], axis=1)
    new += [f"xs_{c}" for c in new]
    t = df[df["date"].between("2022-01-01", "2024-12-31") & df["sid"].isin(sids) & df["r"].notna()]
    for c in new[:3]:                                    # each expert alone, never having seen a day after 2019
        p = t[["date", "sid", "r", "y", "beta_mkt_250"]].assign(s=t[c].fillna(0)).reset_index(drop=True)
        d = daily(p)
        print(f"{c} alone: {d.mean():.2f} (t {nw_t(d):.1f}), IC {daily_ic(p):.3f}", flush=True)
    print("correlation of the experts' daily ranks:\n", df[new[3:]].corr().round(2).to_string())
    p = boost(df, feats + new, sids, QUARTERS, (0, 1))
    p.to_pickle(E / "experts.pkl")
    ref = sum(daily(pd.read_pickle(E / f"{n}.pkl")) for n in ("base", "base_23", "base_45", "base_67", "base_89")) / 5
    x = daily(p) - ref
    print(f"experts {daily(p).mean():.2f}, IC {daily_ic(p):.3f}; vs the average seed pair {x.mean():+.2f} (t {nw_t(x):.2f})", x.groupby(x.index.year).mean().round(2).to_dict())


if __name__ == "__main__":
    {"nets": nets, "trees": trees}[sys.argv[1]]()
