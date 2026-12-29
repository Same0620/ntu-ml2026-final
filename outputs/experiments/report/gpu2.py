"""Second search, network ideas (PLAN.md, amendment 4).   python gpu2.py <idea> [...] [--from 2022-01-01 --to 2024-12-31 --freq Q]"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import CACHE, KEEP, daily, nw_t, panel
from src.core import paths
from src.core.data import load_stock
from src.core.features import GLOBAL_FEATS
from src.core.method import rank_features

DEV = "cuda"
torch.cuda.set_per_process_memory_fraction(.5)      # leave room for the desktop and a second job
SEQ = ["r_intra", "r_gap", "range", "close_pos", "log_vol_rel", "foreign_net_1", "trust_net_1", "dealer_self_net_1", "dealer_hedge_net_1"]


class Data:
    def __init__(self, hi):
        df, feats, sids, _ = panel()
        self.df = df = df[df["date"] <= hi].reset_index(drop=True)
        self.sids, self.rc, self.gc = sids, rank_features(feats), [f for f in GLOBAL_FEATS if f in feats]
        self.dates, self.stocks = pd.DatetimeIndex(np.sort(df["date"].unique())), sorted(df["sid"].unique())
        self.di, self.si = self.dates.get_indexer(df["date"]), pd.Index(self.stocks).get_indexer(df["sid"])
        self.R = self.cube(df[self.rc].fillna(0))
        self.has = self.cube(np.ones((len(df), 1)))[..., 0] > 0
        self.y = self.cube(df[["r_res"]].fillna(np.nan), np.nan)[..., 0]
        self.G = torch.tensor(df.groupby("date")[self.gc].first().to_numpy(np.float32), device=DEV)
        gap = self.cube(df[["r_gap"]], np.nan)[..., 0]                 # row t holds the gap of day t-1
        self.gap = torch.cat([gap[1:], torch.full_like(gap[:1], np.nan)])   # -> the gap of day t itself

    def cube(self, x, fill=0.0):
        x = np.asarray(x, np.float32)
        a = np.full((len(self.dates), len(self.stocks), x.shape[1]), fill, np.float32)
        a[self.di, self.si] = x
        return torch.tensor(a, device=DEV)

    def ohlcv(self):
        """date x stock x (open, high, low, close, volume) of the day itself, plus the 20-day average close."""
        a = np.full((len(self.dates), len(self.stocks), 6), np.nan, np.float32)
        for j, s in enumerate(self.stocks):
            d = load_stock(paths.data_dir(), s).set_index("date")
            x = d[["open", "high", "low", "close", "volume"]].assign(ma=d["close"].rolling(20, min_periods=5).mean())
            a[:, j] = x.reindex(self.dates).to_numpy(np.float32)
        return torch.tensor(a, device=DEV)


def draw(P):
    """P: batch x 20 days x (open, high, low, close, volume, average) -> batch x 1 x 64 x 60 images (Jiang, Kelly, Xiu style)."""
    lo, hi = P[..., 2].amin(1), P[..., 1].amax(1)
    z = ((P[..., [0, 1, 2, 3, 5]] - lo[:, None, None]) / (hi - lo).clamp_min(1e-6)[:, None, None] * 50).round().clamp(0, 50)
    r = torch.arange(51, device=P.device).view(1, 51, 1)
    o, h, l, c, a = (z[:, None, :, k] for k in range(5))
    ma = r == a
    left, mid, right = (r == o) | ma, ((r >= l) & (r <= h)) | ma, (r == c) | ma
    top = torch.stack([left, mid, right], -1).flatten(2)               # batch x 51 x 60
    v = (P[..., 4] / P[..., 4].amax(1, keepdim=True).clamp_min(1) * 12).round()[:, None, :]
    q = torch.arange(1, 13, device=P.device).view(1, 12, 1) <= v
    vol = torch.stack([torch.zeros_like(q), q, torch.zeros_like(q)], -1).flatten(2)
    gap = torch.zeros(len(P), 1, 60, dtype=torch.bool, device=P.device)
    return torch.cat([vol, gap, top], 1).flip(1)[:, None].float()


class CNN(nn.Module):
    def __init__(s, w=32):
        super().__init__()
        def block(i, o, **k):
            return [nn.Conv2d(i, o, (5, 3), padding=(2, 1), **k), nn.BatchNorm2d(o), nn.LeakyReLU(.01), nn.MaxPool2d((2, 1) if i == 1 else 2)]
        s.f = nn.Sequential(*block(1, w, stride=(2, 1)), *block(w, 2 * w), *block(2 * w, 4 * w), nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten(),
                            nn.Dropout(.5), nn.Linear(4 * w * 20, 1))

    def forward(s, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return s.f(x).squeeze(-1).float()


class GRU(nn.Module):
    def __init__(s, k, h=64):
        super().__init__()
        s.g, s.o = nn.GRU(k, h, batch_first=True), nn.Sequential(nn.Dropout(.2), nn.Linear(h, 1))

    def forward(s, x):
        return s.o(s.g(x)[0][:, -1]).squeeze(-1)


class Fusion(nn.Module):
    def __init__(s, kseq, k, h=64):
        super().__init__()
        s.g, s.p = nn.GRU(kseq, h, batch_first=True), nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Dropout(.2))
        s.a = nn.TransformerEncoderLayer(2 * h, 4, 2 * h, .2, batch_first=True, norm_first=True)
        s.o = nn.Linear(2 * h, 1)

    def forward(s, q, x, m):                                         # q: days*stocks x 60 x series;  x: days x stocks x inputs
        z = torch.cat([s.g(q)[0][:, -1].view(*x.shape[:2], -1), s.p(x)], -1)
        return s.o(s.a(z, src_key_padding_mask=~m)).squeeze(-1)


def mlp(k, out=1):
    return nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, out))


class Mirror(nn.Module):
    """Odd in the ranks: swapping strong and weak flips the sign of the score."""
    def __init__(s, kr, kg):
        super().__init__()
        s.h, s.kr = mlp(kr + kg), kr

    def forward(s, x):
        flip = torch.cat([-x[..., :s.kr], x[..., s.kr:]], -1)
        return (s.h(x) - s.h(flip)).squeeze(-1)


def soft_scores(s, y, m):
    w = m.float()
    n = w.sum(1, keepdim=True).clamp_min(1)
    mu = (w * s).sum(1, keepdim=True) / n
    sd = ((w * (s - mu) ** 2).sum(1, keepdim=True) / n + 1e-8).sqrt()
    return (w * torch.tanh((s - mu) / sd) * y).sum(1) / n.squeeze(1)


def fit(net, loss, days, seed, lr=1e-3, epochs=40, patience=4, batch=32):
    """Same recipe as approach D: AdamW, batches of whole days, early stopping on the last 10% of the days."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    cut = int(.9 * len(days))
    tr, va = days[:cut], days[cut:]
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for i in tr[torch.randperm(cut, generator=g).to(DEV)].split(batch):
            if len(i) < min(8, batch):
                continue
            opt.zero_grad()
            loss(net, i).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = np.mean([loss(net, i).item() for i in va.split(batch) if len(i) >= min(8, batch)])
        if v < best - 1e-6:
            best, bad, state = v, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return net.eval()


def old_charts():
    """2009-2019: windows of the Yahoo prices and their market-adjusted open-to-close returns."""
    P, Y = [], []
    fr = {f.stem: pd.read_csv(f, parse_dates=["date"]).set_index("date") for f in sorted((CACHE / "old").glob("*.csv"))}
    idx = pd.DatetimeIndex(sorted(set().union(*[d.index for d in fr.values()])))
    idx = idx[(idx >= "2008-06-01") & (idx < "2020-01-01")]
    a = np.full((len(idx), len(fr), 6), np.nan, np.float32)
    for j, d in enumerate(fr.values()):
        a[:, j] = d[["open", "high", "low", "close", "volume"]].assign(ma=d["close"].rolling(20, min_periods=5).mean()).reindex(idx).to_numpy(np.float32)
    r = a[..., 3] / a[..., 0] - 1
    r[np.abs(r) > .12] = np.nan
    return torch.tensor(a, device=DEV), torch.tensor(100 * (r - np.nanmean(r, 1, keepdims=True)), device=DEV)


def run(name, lo, hi, freq="Q", seeds=None):
    t0 = time.time()
    D = Data(hi)
    chart, seq = name.startswith("chart"), name.startswith(("gru", "fusion"))
    seeds = seeds or ((0, 1) if chart or seq else (0, 1, 2))
    if chart:
        P = D.ohlcv()
        W = P.unfold(0, 20, 1).permute(0, 1, 3, 2)                     # window k covers days k .. k+19 -> used on day k+20
        ok = torch.zeros_like(D.has)
        ok[20:] = torch.isfinite(W[:-1]).all(-1).all(-1)
    if seq:
        z = D.df.groupby("date")[SEQ].rank(pct=True) - .5
        Q = D.cube(z.fillna(0))
        off = torch.arange(-59, 1, device=DEV)                         # row t holds day t-1, so rows t-59..t end at day t-1
    pre = None
    if name == "chart_pre":
        a, yo = old_charts()
        w = a.unfold(0, 20, 1).permute(0, 1, 3, 2)
        oo = torch.zeros(yo.shape, dtype=torch.bool, device=DEV)
        oo[20:] = torch.isfinite(w[:-1]).all(-1).all(-1)
        oo &= torch.isfinite(yo)
        q = torch.quantile(yo[oo][torch.randperm(int(oo.sum()), device=DEV)[:1_000_000]], torch.tensor([.005, .995], device=DEV))
        yc = yo.clamp(q[0], q[1])
        def lo_(net, i):
            m = oo[i]
            d, s = m.nonzero(as_tuple=True)
            return ((net(draw(w[i[d] - 20, s])) - yc[i[d], s]) ** 2).mean()
        days = oo.any(1).nonzero().squeeze(1)
        pre = {}
        for sd in seeds:
            torch.manual_seed(sd)
            pre[sd] = {k: v.clone() for k, v in fit(CNN().to(DEV), lo_, days, sd, epochs=12, patience=3, batch=8).state_dict().items()}
        print(f"pretrained on {int(oo.sum())} charts, {time.time() - t0:.0f}s", flush=True)
    if name == "gru_pre":
        a, yo = old_charts()
        o_, h_, l_, c_, v_ = (a[..., k].cpu().numpy() for k in range(5))
        lag = lambda x: pd.DataFrame(x).shift(1)                       # row t holds day t-1, as in our panel
        rng = np.where(h_ > l_, h_ - l_, np.nan)
        ser = [lag(c_ / o_ - 1), lag(o_ / pd.DataFrame(c_).shift(1).to_numpy() - 1), lag((h_ - l_) / o_), lag((c_ - l_) / rng),
               lag(np.log(v_ / pd.DataFrame(v_).rolling(20, min_periods=10).mean().to_numpy()))]
        z = np.stack([x.replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True).sub(.5).fillna(0).to_numpy(np.float32) for x in ser], -1)
        QO = torch.tensor(np.concatenate([z, np.zeros((*z.shape[:2], len(SEQ) - 5), np.float32)], -1), device=DEV)
        oo = torch.isfinite(yo)
        oo[:60] = False
        q = torch.quantile(yo[oo][torch.randperm(int(oo.sum()), device=DEV)[:1_000_000]], torch.tensor([.005, .995], device=DEV))
        yc = yo.clamp(q[0], q[1]).nan_to_num(0)
        def lo_(net, i):
            w = QO[i[:, None] + off]
            n, L, S, K = w.shape
            o, m = net(w.permute(0, 2, 1, 3).reshape(n * S, L, K)).view(n, S), oo[i]
            return (m * (o - yc[i]) ** 2).sum() / m.sum().clamp_min(1)
        days = (oo.sum(1) >= 20).nonzero().squeeze(1)
        pre = {}
        for sd in seeds:
            torch.manual_seed(sd)
            pre[sd] = {k: v.clone() for k, v in fit(GRU(len(SEQ)).to(DEV), lo_, days, sd, epochs=40, patience=4).state_dict().items()}
        print(f"pretrained on {int(oo.sum())} stock-days, {time.time() - t0:.0f}s", flush=True)
    out = []
    for per in pd.period_range(lo, hi, freq=freq):
        a = int(D.dates.searchsorted(per.start_time))
        te = np.where((D.dates >= per.start_time) & (D.dates <= per.end_time))[0]
        if len(te) == 0:
            continue
        fin = torch.isfinite(D.y[:a])
        clip = torch.tensor(np.quantile(D.y[:a][fin].cpu().numpy(), [.005, .995]), device=DEV, dtype=torch.float32)
        Y = 100 * D.y.clamp(clip[0], clip[1]).nan_to_num(0)
        M = torch.isfinite(D.y) & D.has
        mu, sd_ = D.G[:a].nanmean(0), torch.tensor(np.nanstd(D.G[:a].cpu().numpy(), 0) + 1e-12, device=DEV)
        g = ((D.G - mu) / sd_).nan_to_num(0).clamp(-5, 5)
        X = lambda i: torch.cat([D.R[i], g[i][:, None].expand(-1, D.R.shape[1], -1)], -1)
        if chart:
            M = M & ok
            def fw(net, i, m):
                d, s = m.nonzero(as_tuple=True)
                o = torch.zeros(m.shape, device=DEV)
                o[d, s] = net(draw(W[i[d] - 20, s])).float()
                return o
        elif seq:
            def fw(net, i, m):
                w = Q[(i[:, None] + off).clamp_min(0)]                 # days x 60 x stocks x series
                n, L, S, K = w.shape
                if name.startswith("fusion"):
                    return net(w.permute(0, 2, 1, 3).reshape(n * S, L, K), X(i), D.has[i])
                return net(w.permute(0, 2, 1, 3).reshape(n * S, L, K)).view(n, S)
        else:
            def fw(net, i, m):
                o = net(X(i))
                return o if o.dim() == 2 else (o[..., 0] if o.shape[-1] == 1 else o)
        if name == "multitask":
            gp = 100 * (D.gap - D.gap.nanmean(1, keepdim=True))
            gm = torch.isfinite(gp) & M
            gm[a - 1:] = False
            gp = gp.nan_to_num(0).clamp(-3, 3)
            def loss(net, i):
                o, m = fw(net, i, None), M[i].float()
                l1 = (m * (o[..., 0] - Y[i]) ** 2).sum() / m.sum()
                l2 = (gm[i] * (o[..., 1] - gp[i]) ** 2).sum() / gm[i].sum().clamp_min(1)
                l3 = (m * (o[..., 2] - Y[i].abs()) ** 2).sum() / m.sum()
                return l1 + .5 * l2 + .5 * l3
        elif name == "dro_soft":
            quarter = torch.tensor(D.dates.year * 4 + D.dates.quarter, device=DEV)
            quarter = quarter - quarter.min()
            box = {}
            def loss(net, i):
                q = soft_scores(fw(net, i, M[i]), Y[i], M[i])
                if not net.training:
                    return -q.mean()                                 # early stopping on the plain average
                w = box.setdefault(id(net), torch.ones(int(quarter.max()) + 1, device=DEV))
                g_, k = quarter[i], torch.zeros(len(w), device=DEV)
                n_ = k.index_add(0, g_, torch.ones_like(q))
                l_ = k.index_add(0, g_, -q) / n_.clamp_min(1)
                w.mul_(torch.exp(.1 * l_.detach() * (n_ > 0)))
                w.div_(w.mean())
                on = n_ > 0
                return (w[on] * l_[on]).sum() / w[on].sum()
        elif name.endswith("clfw"):                                      # cross-entropy on the sign, weighted by the size of the move
            def loss(net, i):
                m = M[i]
                e = nn.functional.binary_cross_entropy_with_logits(fw(net, i, m), (Y[i] > 0).float(), reduction="none")
                w = m * Y[i].abs()
                return (w * e).sum() / w.sum().clamp_min(1e-6)
        elif name.endswith("soft"):
            loss = lambda net, i: -soft_scores(fw(net, i, M[i]), Y[i], M[i]).mean()
        elif name == "sharpe":
            def loss(net, i):
                q = soft_scores(fw(net, i, M[i]), Y[i], M[i])
                return -q.mean() / (q.std() + 1e-6)
        else:
            def loss(net, i):
                m = M[i]
                return (m * (fw(net, i, m) - Y[i]) ** 2).sum() / m.sum().clamp_min(1)
        start = 60 if seq else 20
        days = torch.arange(start, a, device=DEV)
        days = days[M[days].sum(1) >= 20]
        s = 0
        for sd in seeds:
            torch.manual_seed(sd)
            kr, kg = D.R.shape[2], D.G.shape[1]
            net = (CNN() if chart else Fusion(len(SEQ), kr + kg) if name.startswith("fusion") else GRU(len(SEQ)) if seq else Mirror(kr, kg) if name.startswith("mirror")
                   else mlp(kr + kg, 3 if name == "multitask" else 1)).to(DEV)
            if pre:
                net.load_state_dict(pre[sd])
            net = fit(net, loss, days, sd, lr=2e-4 if pre else 1e-3, epochs=12 if chart else 40, patience=3 if chart else 4, batch=8 if chart else 32)
            with torch.no_grad():
                i = torch.tensor(te, device=DEV)
                o = torch.cat([fw(net, k, (D.has & ok)[k] if chart else D.has[k]) for k in i.split(8 if chart else 32)])
            o = o[..., 0] if o.dim() == 3 else o
            o = torch.where(D.has[i], o, torch.nan)
            o = (o - o.nanmean(1, keepdim=True)) / ((o - o.nanmean(1, keepdim=True)) ** 2).nanmean(1, keepdim=True).sqrt()
            s = s + o / len(seeds)
        s = pd.DataFrame(s.cpu().numpy(), D.dates[te], D.stocks).stack().rename("s").rename_axis(["date", "sid"]).reset_index()
        x = D.df[D.df["date"].isin(D.dates[te]) & D.df["sid"].isin(D.sids) & D.df["r"].notna()][KEEP]
        out.append(x.merge(s, how="left", on=["date", "sid"]).assign(month=str(per)))
    p = pd.concat(out, ignore_index=True)
    p["s"] = p["s"].fillna(0)
    return p, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--lo", default="2022-01-01")
    ap.add_argument("--hi", default="2024-12-31")
    ap.add_argument("--freq", default="Q")
    ap.add_argument("--mode", default="explore")
    z = ap.parse_args()
    for n in z.names:
        p, sec = run(n, z.lo, z.hi, z.freq)
        o = CACHE / "preds" / z.mode
        o.mkdir(exist_ok=True)
        p.to_pickle(o / (f"{n}.pkl" if z.mode == "explore" else f"{n}_{z.lo}.pkl"))
        if z.mode == "explore":
            d = daily(p)
            print(f"{n}: {d.mean():.2f} bps/day over {len(d)} days, t {nw_t(d):.1f} ({sec:.0f}s)", flush=True)
        else:
            print(f"{z.mode} {n} {z.lo}..{z.hi}: done, {p['date'].nunique()} days ({sec:.0f}s)", flush=True)
