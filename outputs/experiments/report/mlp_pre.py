"""D trained first on 2009-2019, then on our own years. 2022-2024, quarterly refits, 3 seeds.   python mlp_pre.py"""
import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import CACHE, KEEP, daily, nw_t, panel
from explore import QUARTERS, old_panel
from src.core.evaluation import daily_ic
from src.core.features import GLOBAL_FEATS
from src.core.method import rank_features, training_target

DEV = "cuda"


def train(net, X, Y, dates, seed, from_state):
    """AdamW, last 10% of dates for early stopping, patience 4 (as src/methods/mlp); from_state: the start counts as epoch 0"""
    days = np.sort(np.unique(dates))
    tr = torch.tensor(dates < days[int(.9 * len(days))], device=DEV)
    Xt, Yt, Xv, Yv = X[tr], Y[tr], X[~tr], Y[~tr]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device=DEV).manual_seed(seed)

    def val():
        net.eval()
        with torch.no_grad():
            return ((net(Xv).squeeze(1) - Yv) ** 2).mean().item()

    best, keep, bad = (val() if from_state else np.inf), copy.deepcopy(net.state_dict()), 0
    for _ in range(40):
        net.train()
        for i in torch.randperm(len(Xt), device=DEV, generator=g).split(4096):
            loss = ((net(Xt[i]).squeeze(1) - Yt[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = val()
        if v < best - 1e-6:
            best, keep, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(keep)
    return net.eval()


def main():
    df, feats, sids, _ = panel()
    df = df[df["date"] < "2025-01-01"]
    rk, gl = rank_features(feats), [f for f in GLOBAL_FEATS if f in feats]
    old, cols = old_panel()
    print("ranks known in the old decade:", sum(c in old.columns and old[c].notna().any() for c in rk), "of", len(rk), flush=True)
    d, y = training_target(old, "r_res")
    X = torch.tensor(np.hstack([d.reindex(columns=rk).fillna(0).to_numpy(np.float32), np.zeros((len(d), len(gl)), np.float32)]), device=DEV)
    Y = torch.tensor(100 * np.asarray(y), dtype=torch.float32, device=DEV)

    def new(seed):
        torch.manual_seed(seed)
        k = len(rk) + len(gl)
        return nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1)).to(DEV)

    pre = [train(new(s), X, Y, d["date"].to_numpy(), s, False) for s in range(3)]
    out = {"mlp_scratch": [], "mlp_pre": [], "mlp_oldonly": []}
    for q in QUARTERS:
        d, y = training_target(df[df["date"] < q.start_time], "r_res")
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        mu, sd = d[gl].mean(), d[gl].std() + 1e-12
        f = lambda z: torch.tensor(np.hstack([z[rk].fillna(0).to_numpy(np.float32), ((z[gl] - mu) / sd).fillna(0).clip(-5, 5).to_numpy(np.float32)]), device=DEV)
        X, Z, Y, day = f(d), f(te), torch.tensor(100 * np.asarray(y), dtype=torch.float32, device=DEV), d["date"].to_numpy()
        Z0 = Z.clone()
        Z0[:, len(rk):] = 0
        for n, nets, z in (("mlp_scratch", [train(new(s), X, Y, day, s, False) for s in range(3)], Z),
                           ("mlp_pre", [train(copy.deepcopy(pre[s]), X, Y, day, s, True) for s in range(3)], Z), ("mlp_oldonly", pre, Z0)):
            with torch.no_grad():
                out[n].append(te[KEEP].assign(s=sum(m(z).squeeze(1) for m in nets).cpu().numpy() / 300, month=str(q)))
    P = {n: pd.concat(v, ignore_index=True) for n, v in out.items()}
    for n, p in P.items():
        p.to_pickle(CACHE / f"preds/explore/{n}.pkl")
        x = daily(p) - daily(P["mlp_scratch"])
        print(f"{n}: {daily(p).mean():.2f} (t {nw_t(daily(p)):.1f}), IC {daily_ic(p):.3f}", "" if n == "mlp_scratch" else f"minus scratch {x.mean():+.2f} (t {nw_t(x):.2f}) {x.groupby(x.index.year).mean().round(2).to_dict()}")


if __name__ == "__main__":
    main()
