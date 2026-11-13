"""Small feed-forward network (PyTorch) on per-day ranks + standardized market-wide inputs.

Early stopping on the last 10% of training dates; average of 3 seeds. Uses the GPU
when available.
"""
from functools import partial

import numpy as np

from src.core.features import GLOBAL_FEATS
from src.core.method import Method, rank_features, training_target


class MLPMethod(Method):
    def __init__(self, target="r_res", hidden=(64, 32), dropout=0.2, weight_decay=1e-4, lr=1e-3,
                 max_epochs=40, patience=4, batch=4096, seeds=(0, 1, 2)):
        self.target = target
        self.hidden, self.dropout, self.wd, self.lr = hidden, dropout, weight_decay, lr
        self.max_epochs, self.patience, self.batch, self.seeds = max_epochs, patience, batch, seeds

    def _x(self, d):
        import torch
        xr = d[self.rcols].fillna(0).to_numpy(np.float32)
        xg = ((d[self.gcols] - self.mu) / self.sd).fillna(0).clip(-5, 5).to_numpy(np.float32)
        return torch.tensor(np.hstack([xr, xg]), device=self.dev)

    def fit(self, train, feats):
        import torch
        from torch import nn
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.rcols = rank_features(feats)
        self.gcols = [f for f in GLOBAL_FEATS if f in feats]
        d, y = training_target(train, self.target)
        self.mu, self.sd = d[self.gcols].mean(), d[self.gcols].std() + 1e-12
        dates = np.sort(d["date"].unique())
        cut = dates[int(0.9 * len(dates))]
        tr, va = (d["date"] < cut).to_numpy(), (d["date"] >= cut).to_numpy()
        X = self._x(d)
        Y = torch.tensor(100 * y, dtype=torch.float32, device=self.dev)  # percent units
        self.nets = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            layers, k = [], X.shape[1]
            for h in self.hidden:
                layers += [nn.Linear(k, h), nn.ReLU(), nn.Dropout(self.dropout)]
                k = h
            net = nn.Sequential(*layers, nn.Linear(k, 1)).to(self.dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            Xtr, Ytr, Xva, Yva = X[tr], Y[tr], X[va], Y[va]
            g = torch.Generator(device=self.dev).manual_seed(seed)
            best, best_state, bad = np.inf, None, 0
            for _ in range(self.max_epochs):
                net.train()
                perm = torch.randperm(len(Xtr), device=self.dev, generator=g)
                for i in range(0, len(perm), self.batch):
                    idx = perm[i:i + self.batch]
                    loss = ((net(Xtr[idx]).squeeze(1) - Ytr[idx]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = ((net(Xva).squeeze(1) - Yva) ** 2).mean().item()
                if v < best - 1e-6:
                    best, bad = v, 0
                    best_state = {k_: t.detach().clone() for k_, t in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            self.nets.append(net)
        return self

    def predict(self, test, feats):
        import torch
        X = self._x(test)
        with torch.no_grad():
            out = torch.stack([n(X).squeeze(1) for n in self.nets]).mean(0)
        return out.cpu().numpy() / 100


VARIANTS = {
    "mlp_res": partial(MLPMethod, target="r_res"),
    "mlp_xs": partial(MLPMethod, target="r_rel"),
}
