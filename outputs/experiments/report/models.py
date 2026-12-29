"""The configurations compared in the report, as {name: factory}. New here: the soft-score loss and
the attention network; everything else is the project's own methods (src/methods/)."""
from functools import partial

import numpy as np
import pandas as pd

from common import swan_days
from src.core import registry
from src.core.features import GLOBAL_FEATS
from src.core.method import Method, rank_features, training_target


class DayNet(Method):
    """Neural network trained on whole days (one day = one set of up to 100 stocks).
    arch 'mlp': every stock alone; 'attn': self-attention across the day's stocks.
    loss 'mse': squared error on r_res; 'soft': minus mean of tanh(z) * r_res (differentiable score)."""

    def __init__(self, arch="attn", loss="soft", dim=64, layers=2, heads=4, dropout=0.2, lr=1e-3,
                 weight_decay=1e-4, max_epochs=40, patience=4, batch_days=32, seeds=(0, 1, 2)):
        self.target = "r_res"
        self.arch, self.loss_name, self.dim, self.layers = arch, loss, dim, layers
        self.heads, self.dropout, self.lr, self.wd = heads, dropout, lr, weight_decay
        self.max_epochs, self.patience, self.batch_days, self.seeds = max_epochs, patience, batch_days, seeds

    def _tensor(self, d):
        """-> X (days, stocks, inputs), mask of real rows, and the (day, slot) position of each row."""
        import torch
        xr = d[self.rcols].fillna(0).to_numpy(np.float32)
        xg = ((d[self.gcols] - self.mu) / self.sd).fillna(0).clip(-5, 5).to_numpy(np.float32)
        x = np.hstack([xr, xg])
        di = d["date"].factorize(sort=True)[0]
        slot = d.groupby("date").cumcount().to_numpy()
        X = np.zeros((di.max() + 1, slot.max() + 1, x.shape[1]), np.float32)
        M = np.zeros(X.shape[:2], bool)
        X[di, slot], M[di, slot] = x, True
        return torch.tensor(X, device=self.dev), torch.tensor(M, device=self.dev), (di, slot)

    def _net(self, k):
        from torch import nn
        dim, drop = self.dim, self.dropout

        class Net(nn.Module):
            def __init__(s, arch, layers, heads):
                super().__init__()
                s.arch = arch
                if arch == "mlp":
                    s.body = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Dropout(drop),
                                           nn.Linear(64, 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 1))
                else:
                    s.inp = nn.Linear(k, dim)
                    enc = nn.TransformerEncoderLayer(dim, heads, 2 * dim, drop, batch_first=True, norm_first=True)
                    s.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
                    s.out = nn.Linear(dim, 1)

            def forward(s, x, m):
                if s.arch == "mlp":
                    return s.body(x).squeeze(-1)
                return s.out(s.enc(s.inp(x), src_key_padding_mask=~m)).squeeze(-1)

        return Net(self.arch, self.layers, self.heads).to(self.dev)

    def _loss(self, s, y, m):
        import torch
        w = m.float()
        if self.loss_name == "mse":
            return (w * (s - y) ** 2).sum() / w.sum()
        n = w.sum(1, keepdim=True)
        mu = (w * s).sum(1, keepdim=True) / n
        sd = ((w * (s - mu) ** 2).sum(1, keepdim=True) / n + 1e-8).sqrt()
        return -((w * torch.tanh((s - mu) / sd) * y).sum(1) / n.squeeze(1)).mean()

    def fit(self, train, feats):
        import torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.rcols, self.gcols = rank_features(feats), [f for f in GLOBAL_FEATS if f in feats]
        d, y = training_target(train.sort_values(["date", "sid"]), "r_res")
        self.mu, self.sd = d[self.gcols].mean(), d[self.gcols].std() + 1e-12
        X, M, pos = self._tensor(d)
        Y = np.zeros(tuple(M.shape), np.float32)
        Y[pos] = 100 * y
        Y = torch.tensor(Y, device=self.dev)
        cut = int(0.9 * len(X))
        self.nets = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            net = self._net(X.shape[2])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            g = torch.Generator(device=self.dev).manual_seed(seed)
            best, state, bad = np.inf, None, 0
            for _ in range(self.max_epochs):
                net.train()
                for idx in torch.randperm(cut, device=self.dev, generator=g).split(self.batch_days):
                    opt.zero_grad()
                    self._loss(net(X[idx], M[idx]), Y[idx], M[idx]).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = self._loss(net(X[cut:], M[cut:]), Y[cut:], M[cut:]).item()
                if v < best - 1e-6:
                    best, bad, state = v, 0, {a: b.detach().clone() for a, b in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(state)
            self.nets.append(net.eval())
        return self

    def predict(self, test, feats):
        import torch
        X, M, pos = self._tensor(test)
        with torch.no_grad():
            out = []
            for net in self.nets:
                s = net(X, M)
                if self.loss_name == "soft":          # the soft loss leaves the scale free: use z-scores
                    mu = (s * M).sum(1, keepdim=True) / M.sum(1, keepdim=True)
                    s = (s - mu) / (((s - mu) ** 2 * M).sum(1, keepdim=True) / M.sum(1, keepdim=True)).sqrt()
                out.append(s)
        return torch.stack(out).mean(0).cpu().numpy()[pos]


class LightGBMPlus(Method):
    """lgbm_bag with one change (PLAN.md, amendment). kind: 'recent', 'on_ridge' or 'mono'."""
    HALF_LIFE, SIGN_END, SIGN_T = 250, "2022-01-01", 3.0

    def __init__(self, kind, seeds=(0, 1, 2, 3, 4)):
        self.kind, self.seeds, self.target = kind, seeds, "r_res"

    def _signs(self, train, feats):
        """+1 / -1 / 0 per input: the direction of its daily rank correlation with r_res in 2020-2021."""
        d = train[train["date"] < self.SIGN_END].dropna(subset=["r_res"])
        y = d.groupby("date")["r_res"].rank()
        sign = {}
        for c in rank_features(feats):
            ic = pd.DataFrame({"x": d.groupby("date")[c].rank(), "y": y, "date": d["date"]}).dropna()
            g = ic.assign(xy=ic.x * ic.y, xx=ic.x ** 2, yy=ic.y ** 2).groupby("date")[["x", "y", "xy", "xx", "yy"]].mean()
            r = ((g.xy - g.x * g.y) / np.sqrt((g.xx - g.x ** 2) * (g.yy - g.y ** 2))).dropna()
            t = r.mean() / r.std() * np.sqrt(len(r)) if len(r) > 100 else 0
            sign[c] = sign[c[3:]] = int(np.sign(t)) if abs(t) >= self.SIGN_T else 0
        return [sign.get(c, 0) for c in feats]

    def fit(self, train, feats):
        import lightgbm as lgb
        from src.methods.lightgbm.method import PARAMS
        from src.methods.ridge.method import RidgeMethod
        self.cols, extra, kw = feats, {}, {}
        d, y = training_target(train, "r_res")
        if self.kind == "recent":
            age = d["date"].nunique() - 1 - d["date"].factorize(sort=True)[0]
            w = 0.5 ** (age / self.HALF_LIFE)
            kw["sample_weight"] = w / w.mean()
        if self.kind == "on_ridge":
            self.ridge = RidgeMethod(target="r_res").fit(train, feats)
            kw["init_score"] = self.ridge.predict(d, feats)
        if self.kind == "mono":
            self.signs = extra["monotone_constraints"] = self._signs(train, feats)
        self.ms = [lgb.LGBMRegressor(**{**PARAMS, **extra, "random_state": s}).fit(d[feats], y, **kw) for s in self.seeds]
        return self

    def predict(self, test, feats):
        s = sum(m.predict(test[self.cols]) for m in self.ms) / len(self.ms)
        return s + self.ridge.predict(test, feats) if self.kind == "on_ridge" else s


class DropDays(Method):
    """Any method, trained without the listed days."""

    def __init__(self, base, days):
        self.base, self.days, self.target = base(), days, base().target

    def fit(self, train, feats):
        self.base.fit(train[~train["date"].isin(self.days)], feats)
        return self

    def predict(self, test, feats):
        return self.base.predict(test, feats)


def factories(day=None):
    from src.methods.lightgbm.method import LightGBMMethod
    from src.methods.ridge.method import RidgeMethod
    five = (0, 1, 2, 3, 4)
    f = {
        "ridge_res": partial(RidgeMethod, target="r_res"),
        "ridge_rel": partial(RidgeMethod, target="r_rel"),
        "ridge_raw": partial(RidgeMethod, target="r"),
        "lgbm_bag": partial(LightGBMMethod, target="r_res", seeds=five),
        "lgbm_recent": partial(LightGBMPlus, "recent"),
        "lgbm_on_ridge": partial(LightGBMPlus, "on_ridge"),
        "lgbm_mono": partial(LightGBMPlus, "mono"),
        "lgbm_raw": partial(LightGBMMethod, target="r", seeds=five),
        "mlp_mse": partial(registry.get, "mlp_res"),
        "mlp_soft": partial(DayNet, "mlp", "soft"),
        "attn_mse": partial(DayNet, "attn", "mse"),
        "attn_soft": partial(DayNet, "attn", "soft"),
        "xgb_bag": partial(registry.get, "xgb_res_bag"),
        "cat_bag": partial(registry.get, "cat_res_bag"),
        "fridge": partial(registry.get, "fridge_res_report"),
    }
    if day is not None:
        for k in (3, 4, 5):
            days = swan_days(day["m"], k)
            f[f"ridge_res_drop{k}"] = partial(DropDays, f["ridge_res"], days)
            f[f"lgbm_bag_drop{k}"] = partial(DropDays, f["lgbm_bag"], days)
        days = swan_days(day["m"], 4)
        f["ridge_raw_drop4"] = partial(DropDays, f["ridge_raw"], days)
        f["lgbm_raw_drop4"] = partial(DropDays, f["lgbm_raw"], days)
        f["mlp_mse_drop4"] = partial(DropDays, f["mlp_mse"], days)
        for i in range(20):                              # placebo: as many random days, same history
            rng = np.random.default_rng(i)
            pool = day["m"].dropna().index
            pool = pool[pool < "2026-11-01"]             # the walk-forward ends in October
            f[f"ridge_res_placebo{i}"] = partial(DropDays, f["ridge_res"],
                                                 rng.choice(pool, int((days < "2026-11-01").sum()), replace=False))
    return f


PANEL = {"fridge": "factors_report"}        # every other configuration uses the features panel
