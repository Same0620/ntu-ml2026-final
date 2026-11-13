"""Single-device Torch evaluator (vendored from ultra_foundry
phoenix_tpe_gp/mining/torch_evaluation.py).

Kept from Phoenix: date x asset matrices live on one device; a whole search wave is
compiled into a small operator DAG whose ready nodes with the same operator/window
run as one stacked call; metrics are computed for the stacked factors and only scalar
metrics plus daily long-short series come back to the CPU; the sign of each factor is
set by its train long-short return; train/validation metrics feed Phoenix's quality,
complexity and gate functions.

Port changes:
* Operators follow OUR semantics (src/core/ops.py), not Phoenix's pandas ones:
  rolling windows need max(2, w // 2) observations and use partial windows at the
  start, with Kahan-compensated window sums and pandas' exact constant-window rule
  (prefix sums turned exact pandas results like x == mean into tiny non-zeros, which
  then broke ties or became huge ratios); ts_rank is the pandas rolling percentile;
  cs_rank is the centered rank
  (-0.5..0.5); div masks |b| <= 1e-12; ts_bias / ts_snr / ts_cv / square / *_z are
  evaluated through their translations. Results are checked against
  src/core/formula.evaluate in the port's tests.
* Target = r_res of the same row (fields are already lagged); no transaction costs.
* Long-short book (scoring.portfolio = "half"): long the top half, short the bottom
  half, equal weights summing to 1 in absolute value (our score's book). "linear"
  keeps Phoenix's demeaned-factor weights.
* Sharpe / annual return / drawdown are computed over the split's own days (Phoenix
  averaged over the whole data index with zeros outside the split).
* Coverage and IC-day ratios are measured on rows after the warm-up year (as our
  admission measures coverage), since our history is short.
* Decile monotonicity, stability and full-period metrics are not computed (unused by
  Phoenix's central-policy fitness).
* New: perm_z (train), see evaluation.py.
* Identical subtrees inside a wave are evaluated once (Phoenix keyed nodes by id()),
  and an LRU cache keeps recently used subtrees between waves.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import time

import numpy as np
import pandas as pd

from .evaluation import EvaluationResult, SplitMetrics, _gate, _quality
from .expression import (
    BinaryNode, CrossSectionalNode, DataFieldNode, FactorCandidate, FactorNode,
    TimeSeriesNode, UnaryNode,
)
from .operators import EPS, REGISTRY


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("the Phoenix evaluator requires PyTorch") from exc
    return torch


def _minp(window: int) -> int:
    return max(2, window // 2) if window > 1 else 1


class TorchFactorEvaluator:
    """Evaluate candidates on one device with src/core/ops.py-compatible semantics.

    `data` must provide: fields (Mapping[str, DataFrame]), target_return, evaluation_mask,
    splits (name -> object with .mask(index)), gate_rows (bool array, rows used for the
    coverage/day-ratio gates), and for the permutation gate base_z / base_v (z-ranked
    fixed effect) and target_z / target_v (z-ranked target).
    """

    def __init__(self, data, config, device="cuda", subtree_cache=256, n_perm=200):
        torch = _torch()
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {device} requested but torch.cuda.is_available() is false")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        self.torch = torch
        self.device = device
        self.data = data
        self.config = config
        self.dtype = torch.float32 if config.runtime.dtype == "float32" else torch.float64
        self.index = data.target_return.index
        self.columns = data.target_return.columns
        self.target = self._tensor(data.target_return)
        self.split_rows = {}
        self.masks = {}
        gate_rows = np.asarray(data.gate_rows, dtype=bool)
        for name, date_range in data.splits.items():
            rows = np.flatnonzero(np.asarray(date_range.mask(self.index)))
            self.split_rows[name] = torch.as_tensor(rows, device=device)
            self.masks[name] = self._bool_tensor(np.asarray(data.evaluation_mask)[rows])
            self.masks[name + ":gate"] = torch.as_tensor(gate_rows[rows], device=device)
        self.field_cache: dict[str, object] = {}
        self.subtree_cache: OrderedDict[str, object] = OrderedDict()
        self.subtree_cache_size = int(subtree_cache)
        # permutation gate inputs (train rows only)
        rows = np.asarray(self.split_rows["train"].cpu())
        self.base_z = self._tensor(np.asarray(data.base_z)[rows])
        self.base_v = self._bool_tensor(np.asarray(data.base_v)[rows])
        self.target_z = self._tensor(np.asarray(data.target_z)[rows])
        self.target_v = self._bool_tensor(np.asarray(data.target_v)[rows])
        extra = list(getattr(data, "extra_base", None) or [])      # control model, if the pool has one
        self.extra_z = [self._tensor(np.asarray(z)[rows]) for z, _ in extra]
        self.extra_v = [self._bool_tensor(np.asarray(v)[rows]) for _, v in extra]
        pool = getattr(data, "pool_zv", None) or []
        self.pool_z = (torch.stack([self._tensor(np.asarray(z)[rows]) for z, _ in pool]) if pool else None)
        self.pool_v = (torch.stack([self._bool_tensor(np.asarray(v)[rows]) for _, v in pool]) if pool else None)
        rng = np.random.default_rng(0)                  # same draws as FactorStore.incremental
        n_assets = len(self.columns)
        self.perms = torch.as_tensor(np.stack([rng.permutation(n_assets) for _ in range(n_perm)]),
                                     device=device)

    # ------------------------------------------------------------------ helpers
    def _tensor(self, value):
        array = np.array(value, dtype=np.float32 if self.dtype == self.torch.float32 else np.float64,
                         copy=True, order="C")
        return self.torch.as_tensor(array, dtype=self.dtype, device=self.device)

    def _bool_tensor(self, value):
        array = np.array(value, dtype=bool, copy=True, order="C")
        return self.torch.as_tensor(array, dtype=self.torch.bool, device=self.device)

    def _field(self, name: str):
        cached = self.field_cache.get(name)
        if cached is not None:
            return cached
        if name not in self.data.fields:
            raise ValueError(f"unknown data field: {name}")
        value = self._tensor(self.data.fields[name])
        if tuple(value.shape) != tuple(self.target.shape):
            raise ValueError(f"factor_shape_mismatch field={name}")
        self.field_cache[name] = value
        return value

    def _nan(self, like):
        return self.torch.full_like(like, float("nan"))

    def _finite_mean(self, value, dim, keepdim=False):
        finite = self.torch.isfinite(value)
        count = finite.sum(dim=dim, keepdim=keepdim)
        total = self.torch.where(finite, value, 0.).sum(dim=dim, keepdim=keepdim)
        return self.torch.where(count > 0, total / count.clamp_min(1), self.torch.nan)

    def _finite_std(self, value, dim, keepdim=False):
        finite = self.torch.isfinite(value)
        count = finite.sum(dim=dim, keepdim=True)
        mean = self._finite_mean(value, dim, keepdim=True)
        centered = self.torch.where(finite, value - mean, 0.)
        variance = (centered * centered).sum(dim=dim, keepdim=True) / (count - 1).clamp_min(1)
        result = self.torch.where(count > 1, self.torch.sqrt(variance.clamp_min(0)), self.torch.nan)
        return result if keepdim else result.squeeze(dim)

    def _rank(self, value, pct=False):
        """Average-tie row ranks (1..n) for a tensor whose last axis is assets (Phoenix's)."""
        shape = value.shape
        flat = value.reshape(-1, shape[-1])
        valid = self.torch.isfinite(flat)
        sortable = self.torch.where(valid, flat, self.torch.inf)
        order = self.torch.argsort(sortable, dim=1, stable=True)
        sorted_values = self.torch.gather(sortable, 1, order)
        sorted_valid = self.torch.gather(valid, 1, order)
        first = self.torch.ones_like(sorted_valid)
        if shape[-1] > 1:
            first[:, 1:] = (sorted_values[:, 1:] != sorted_values[:, :-1]) | ~sorted_valid[:, :-1]
        group_start = sorted_valid & first
        group_ids = (group_start.to(self.torch.int64).cumsum(dim=1) - 1).clamp_min(0)
        positions = self.torch.arange(1, shape[-1] + 1, device=self.device, dtype=self.dtype).expand_as(flat)
        counts = self.torch.zeros_like(flat)
        sums = self.torch.zeros_like(flat)
        counts.scatter_add_(1, group_ids, sorted_valid.to(self.dtype))
        sums.scatter_add_(1, group_ids, self.torch.where(sorted_valid, positions, 0.))
        averages = sums / counts.clamp_min(1)
        sorted_ranks = self.torch.gather(averages, 1, group_ids)
        ranks = self.torch.empty_like(flat)
        ranks.scatter_(1, order, sorted_ranks)
        ranks = self.torch.where(valid, ranks, self.torch.nan)
        if pct:
            ranks = ranks / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return ranks.reshape(shape)

    def _centered_rank(self, value):
        """Our cs_rank: (rank - 1) / (n - 1) - 0.5; 0 when a row has one value."""
        ranks = self._rank(value)
        n = self.torch.isfinite(value).sum(dim=-1, keepdim=True).to(self.dtype)
        centered = (ranks - 1) / (n - 1).clamp_min(1) - 0.5
        centered = self.torch.where(n > 1, centered, 0.)
        return self.torch.where(self.torch.isfinite(value), centered, self.torch.nan)

    def _zscore_rows(self, value):
        """Our cs_zscore: (x - mean) / sd (ddof 1), missing where sd <= EPS."""
        mean = self._finite_mean(value, -1, True)
        std = self._finite_std(value, -1, True)
        return self._div(value - mean, std)

    def _div(self, a, b):
        return self.torch.where(b.abs() > EPS, a / b, self.torch.nan)

    def _shift(self, value, lag: int):
        out = self._nan(value)
        if lag < value.shape[-2]:
            out[..., lag:, :] = value[..., :-lag, :]
        return out

    # ------------------------------------------------------------------ rolling (ours)
    def _window_sums(self, value, window: int, power: int = 1):
        """Sum and count of the finite values in rows max(0, t-w+1)..t."""
        finite = self.torch.isfinite(value)
        base = self.torch.where(finite, value, 0.)
        if power != 1:
            base = base.pow(power)
        T = value.shape[-2]
        zeros = self.torch.zeros((*value.shape[:-2], 1, value.shape[-1]), dtype=self.dtype, device=self.device)
        prefix = self.torch.cat((zeros, base.cumsum(dim=-2)), dim=-2)
        counts = self.torch.cat((zeros, finite.to(self.dtype).cumsum(dim=-2)), dim=-2)
        hi = self.torch.arange(1, T + 1, device=self.device)
        lo = (hi - window).clamp_min(0)
        total = prefix.index_select(-2, hi) - prefix.index_select(-2, lo)
        count = counts.index_select(-2, hi) - counts.index_select(-2, lo)
        return total, count

    def _window_terms(self, value, window: int):
        """The window's values oldest -> newest, as views of a NaN-padded tensor."""
        T = value.shape[-2]
        pad = self.torch.full((*value.shape[:-2], window - 1, value.shape[-1]), float("nan"),
                              dtype=self.dtype, device=self.device)
        padded = self.torch.cat((pad, value), dim=-2)
        for k in range(window - 1, -1, -1):             # lag k
            yield padded[..., window - 1 - k:window - 1 - k + T, :]

    def _window_sums_exact(self, value, window: int):
        """Kahan-compensated window sums in time order (pandas' rolling sums are compensated
        too); prefix-sum differences carry an error proportional to the running total, which
        turns exact pandas results such as x == mean into tiny non-zeros."""
        total = self.torch.zeros_like(value)
        comp = self.torch.zeros_like(value)
        count = self.torch.zeros_like(value)
        for term in self._window_terms(value, window):
            finite = self.torch.isfinite(term)
            y = self.torch.where(finite, term, 0.) - comp
            t = total + y
            comp = (t - total) - y
            total = t
            count = count + finite
        return total, count

    def _rolling(self, value, window: int, method: str):
        minp = _minp(window)
        if method in {"sum", "mean", "std"}:
            total, count = self._window_sums_exact(value, window)
        else:
            total, count = self._window_sums(value, window)
        valid = count >= minp
        if method in {"sum", "mean", "std"} and window > 1:
            # pandas is exact on windows whose finite values are all equal (mean = the value,
            # std = 0); prefix sums leave ~1e-13 noise that would break cross-sectional ties
            hi, lo = self._rolling(value, window, "max"), self._rolling(value, window, "min")
            constant = valid & (hi == lo)
        else:
            constant = None
        if method == "sum":
            out = total if constant is None else self.torch.where(constant, hi * count, total)
        elif method == "mean":
            out = total / count.clamp_min(1)
            out = out if constant is None else self.torch.where(constant, hi, out)
        elif method == "std":
            mean = total / count.clamp_min(1)
            squares = self.torch.zeros_like(value)
            for term in self._window_terms(value, window):      # deviations from the window mean
                d = term - mean
                squares = squares + self.torch.where(self.torch.isfinite(d), d * d, 0.)
            variance = squares / (count - 1).clamp_min(1)
            out = self.torch.sqrt(variance.clamp_min(0))
            out = out if constant is None else self.torch.where(constant, 0., out)
        elif method in {"max", "min"}:
            import torch.nn.functional as functional
            fill = -self.torch.inf if method == "max" else self.torch.inf
            source = self.torch.where(self.torch.isfinite(value), value, fill)
            leading = source.shape[:-2]
            T, N = source.shape[-2], source.shape[-1]
            source = source.reshape(-1, T, N).transpose(1, 2)            # M x N x T
            pad = self.torch.full((source.shape[0], N, window - 1), fill, dtype=self.dtype, device=self.device)
            source = self.torch.cat((pad, source), dim=-1)
            pooled = (functional.max_pool1d(source, window, stride=1) if method == "max"
                      else -functional.max_pool1d(-source, window, stride=1))
            out = pooled.transpose(1, 2).reshape(*leading, T, N)
        else:
            raise ValueError(f"unsupported rolling method: {method}")
        return self.torch.where(valid, out, self.torch.nan)

    def _ts_rank(self, value, window: int):
        """pandas rolling(w, min_periods).rank(pct=True): average rank / count of finite values."""
        minp = _minp(window)
        T = value.shape[-2]
        pad = self.torch.full((*value.shape[:-2], window - 1, value.shape[-1]), float("nan"),
                              dtype=self.dtype, device=self.device)
        padded = self.torch.cat((pad, value), dim=-2)
        output = self._nan(value)
        leading = math.prod(value.shape[:-2]) if value.ndim > 2 else 1
        step = max(1, min(512, 16_000_000 // max(1, leading * value.shape[-1] * window)))
        for start in range(0, T, step):
            stop = min(T, start + step)
            block = padded[..., start:stop + window - 1, :].unfold(-2, window, 1)   # ..., t, N, w
            last = block[..., -1:]
            finite = self.torch.isfinite(block)
            count = finite.sum(dim=-1)
            less = (block < last).sum(dim=-1)
            equal = (block == last).sum(dim=-1)
            rank = (less + (equal + 1) * .5) / count.clamp_min(1)
            ok = self.torch.isfinite(last[..., 0]) & (count >= minp)
            output[..., start:stop, :] = self.torch.where(ok, rank.to(self.dtype), self.torch.nan)
        return output

    # ------------------------------------------------------------------ operators
    def _execute(self, name: str, args, window=None):
        if name not in REGISTRY:
            raise ValueError(f"operator is not enabled: {name}")
        x = args[0]
        if name == "abs": return x.abs()
        if name == "sqrt": return x.sign() * x.abs().sqrt()
        if name == "sign": return self.torch.where(self.torch.isnan(x), x, x.sign())   # np.sign keeps NaN
        if name == "square": return x * x
        if name == "cs_rank": return self._centered_rank(x)
        if name == "cs_zscore": return self._zscore_rows(x)
        if name == "cs_center": return x - self._finite_mean(x, -1, True)
        w = int(window) if window is not None else None
        if name in {"ts_mean", "ts_std", "ts_sum", "ts_max", "ts_min"}:
            return self._rolling(x, w, name[3:])
        if name == "ts_zscore":
            return self._div(x - self._rolling(x, w, "mean"), self._rolling(x, w, "std"))
        if name == "ts_bias":
            return self._div(x, self._rolling(x, w, "mean")) - 1
        if name == "ts_snr":
            return self._div(self._rolling(x, w, "mean"), self._rolling(x, w, "std"))
        if name == "ts_cv":
            return self._div(self._rolling(x, w, "std"), self._rolling(x, w, "mean"))
        if name == "ts_mtm":
            return self._div(x, self._shift(x, w)) - 1
        if name == "ts_delta":
            return x - self._shift(x, w)
        if name == "ts_rank":
            return self._ts_rank(x, w)
        a, b = args
        if a.shape != b.shape:
            raise ValueError(f"operator_shape_mismatch operator={name}")
        if name == "interaction_add": return a + b
        if name == "interaction_sub": return a - b
        if name == "interaction_mul": return a * b
        if name == "interaction_div": return self._div(a, b)
        za, zb = self._zscore_rows(a), self._zscore_rows(b)
        if name == "interaction_add_z": return za + zb
        if name == "interaction_sub_z": return za - zb
        if name == "interaction_mul_z": return za * zb
        raise ValueError(f"evaluator does not implement operator: {name}")

    @staticmethod
    def _children(node: FactorNode) -> tuple[FactorNode, ...]:
        if isinstance(node, BinaryNode):
            return node.left, node.right
        if isinstance(node, (TimeSeriesNode, UnaryNode, CrossSectionalNode)):
            return (node.child,)
        if isinstance(node, DataFieldNode):
            return ()
        raise TypeError(type(node))

    def _cache_get(self, node):
        value = self.subtree_cache.get(node)
        if value is not None:
            self.subtree_cache.move_to_end(node)
        return value

    def _cache_put(self, node, value):
        if self.subtree_cache_size <= 0 or isinstance(node, DataFieldNode):
            return
        self.subtree_cache[node] = value
        self.subtree_cache.move_to_end(node)
        while len(self.subtree_cache) > self.subtree_cache_size:
            self.subtree_cache.popitem(last=False)

    def evaluate_asts(self, nodes):
        """Execute heterogeneous roots as grouped operator batches (Phoenix's scheduler).

        Trees are topologically scheduled; at every level, nodes sharing an operator,
        window and arity are stacked along a candidate axis. Port: nodes are keyed by
        value, so a subtree shared by several candidates is computed once.
        """
        roots = tuple(nodes)
        if not roots:
            return self.torch.empty((0, *self.target.shape), dtype=self.dtype, device=self.device)
        root_set = set(roots)
        # cores (the subtree under each root's final cross-sectional operator) are what
        # deeper layers and GP reuse, so they are kept in the LRU cache between waves
        cores = {root.child for root in roots if isinstance(root, CrossSectionalNode)}
        values: dict = {}
        uses: dict = {}
        pending: list = []
        seen: set = set()

        def discover(node):
            if node in seen:
                return
            seen.add(node)
            if isinstance(node, DataFieldNode):
                values[node] = self._field(node.field)
                return
            cached = self._cache_get(node)
            if cached is not None:
                values[node] = cached
                return
            for child in self._children(node):
                uses[child] = uses.get(child, 0) + 1
                discover(child)
            pending.append(node)

        for root in roots:
            discover(root)
        while pending:
            ready = [node for node in pending if all(child in values for child in self._children(node))]
            if not ready:
                raise RuntimeError("factor AST contains a cycle")
            groups: dict[tuple, list] = {}
            for node in ready:
                window = node.window if isinstance(node, TimeSeriesNode) else None
                groups.setdefault((node.operator, window, len(self._children(node))), []).append(node)
            for (operator, window, arity), group in groups.items():
                arguments = tuple(
                    self.torch.stack([values[self._children(node)[k]] for node in group], dim=0)
                    for k in range(arity)
                )
                result = self._execute(operator, arguments, window=window)
                result = self.torch.where(self.torch.isfinite(result), result, self.torch.nan)
                del arguments
                for position, node in enumerate(group):
                    values[node] = result[position]
                    if node in cores:
                        self._cache_put(node, result[position].clone())
                for node in group:
                    for child in self._children(node):
                        uses[child] -= 1
                        if uses[child] == 0 and child not in root_set and not isinstance(child, DataFieldNode):
                            values.pop(child, None)
            ready_set = set(ready)
            pending = [node for node in pending if node not in ready_set]
        return self.torch.stack([values[root] for root in roots], dim=0)

    # ------------------------------------------------------------------ metrics
    def _weights(self, factor, valid):
        """Daily long-short weights over valid cells, sum |w| = 1."""
        masked = self.torch.where(valid, factor, self.torch.nan)
        if self.config.scoring.portfolio == "half":
            raw = self._centered_rank(masked).sign()
        else:                                   # Phoenix's factor_to_weight
            raw = masked - self._finite_mean(masked, -1, True)
        raw = self.torch.where(valid & self.torch.isfinite(raw), raw, 0.)
        denom = raw.abs().sum(dim=-1, keepdim=True)
        return self.torch.where(denom > 0, raw / denom.clamp_min(1e-300), 0.)

    def _daily_ic(self, factor, target, valid):
        left = self._rank(self.torch.where(valid, factor, self.torch.nan))
        right = self._rank(self.torch.where(valid, target, self.torch.nan))
        count = valid.sum(dim=-1)
        lc = self.torch.where(valid, left - self._finite_mean(left, -1, True), 0.)
        rc = self.torch.where(valid, right - self._finite_mean(right, -1, True), 0.)
        denominator = self.torch.sqrt((lc * lc).sum(dim=-1) * (rc * rc).sum(dim=-1))
        return self.torch.where((count >= 3) & (denominator > 0),
                                (lc * rc).sum(dim=-1) / denominator.clamp_min(1e-300), self.torch.nan)

    def _perm_z(self, factors):
        """Stock-label permutation z of the candidate's ranks beyond the pool.

        Same construction as FactorStore.incremental: per day, the candidate's standardized
        ranks are regressed (with a constant) on its 5 nearest pool factors (|mean daily rank
        correlation|) and the fixed effect, over stocks valid in all (>= 15 stocks); the
        residual is standardized; then trace(R'Y)/n against 200 relabellings of stocks.
        Only the rows of Phoenix's train split are used.
        """
        torch = self.torch
        z, v = self._zrank(factors)                              # B x T x N
        B, T, N = z.shape
        regs_z, regs_v = [self.base_z.expand(B, T, N)], [self.base_v.expand(B, T, N)]
        regs_z += [x.expand(B, T, N) for x in self.extra_z]
        regs_v += [x.expand(B, T, N) for x in self.extra_v]
        if self.pool_z is not None and len(self.pool_z):
            # nearest pool members by |mean daily correlation of standardized ranks|
            columns = []
            for p in range(len(self.pool_z)):                                      # daily_corr, min 10
                both = v & self.pool_v[p]
                n = both.sum(-1).to(self.dtype)
                c = (z * self.pool_z[p] * both).sum(-1) / n.clamp_min(1)
                columns.append(self._finite_mean(torch.where(n >= 10, c, torch.nan), -1))
            rho = torch.stack(columns, dim=1).abs().nan_to_num(-1.)               # B x P
            k = min(5, rho.shape[1])
            nearest = rho.topk(k, dim=1).indices                                   # B x k
            regs_z += [self.pool_z[nearest[:, j]] for j in range(k)]
            regs_v += [self.pool_v[nearest[:, j]] for j in range(k)]
        X = torch.stack(regs_z, dim=-1)                                            # B x T x N x K
        V = v & torch.stack(regs_v, dim=-1).all(dim=-1)
        V = V & (V.sum(-1, keepdim=True) >= 15)
        X = torch.cat((X, torch.ones_like(X[..., :1])), dim=-1) * V.unsqueeze(-1)
        y = torch.where(V, z, 0.)
        XtX = torch.einsum("btnk,btnl->btkl", X, X)
        Xty = torch.einsum("btnk,btn->btk", X, y)
        eye = torch.eye(XtX.shape[-1], dtype=self.dtype, device=self.device)
        coef = torch.linalg.solve(XtX + 1e-9 * eye, Xty.unsqueeze(-1)).squeeze(-1)  # ~lstsq
        res = torch.where(V, y - (X * coef.unsqueeze(2)).sum(-1), 0.)
        cnt = V.sum(-1, keepdim=True).to(self.dtype).clamp_min(1)
        sd = torch.sqrt((res * res).sum(-1, keepdim=True) / cnt)
        rz = torch.where(V & (sd > 0), res / sd.clamp_min(1e-300), 0.)
        Y = torch.where(self.target_v, self.target_z, 0.)
        n = (V & self.target_v.unsqueeze(0)).sum(dim=(1, 2)).to(self.dtype).clamp_min(1)
        C = torch.einsum("btn,tm->bnm", rz, Y)                   # B x N x N
        stat = torch.diagonal(C, dim1=1, dim2=2).sum(-1) / n
        rows = torch.arange(C.shape[1], device=self.device)
        null = C[:, rows.unsqueeze(0).expand_as(self.perms), self.perms].sum(-1) / n[:, None]   # B x P
        sd_null = null.std(dim=1, correction=0)          # numpy default, as in the store
        return torch.where(sd_null > 0, (stat - null.mean(dim=1)) / sd_null.clamp_min(1e-300), torch.nan)

    def _zrank(self, value):
        """FactorStore.zrank: per-day ranks standardized (ddof 0) over finite cells."""
        ranks = self._rank(value)
        valid = self.torch.isfinite(ranks)
        mean = self._finite_mean(ranks, -1, True)
        centered = self.torch.where(valid, ranks - mean, 0.)
        count = valid.sum(-1, keepdim=True).clamp_min(1)
        sd = self.torch.sqrt((centered * centered).sum(-1, keepdim=True) / count)
        z = self.torch.where(valid & (sd > 0), centered / sd.clamp_min(1e-300), 0.)
        return z, valid & (sd > 0)

    def _split_metrics_many(self, factors, split, with_perm=False):
        """Metrics of one split for a stacked [candidate, date, asset] batch (split rows)."""
        torch = self.torch
        mask = self.masks[split].unsqueeze(0)
        gate = self.masks[split + ":gate"]
        target = self.target.index_select(0, self.split_rows[split]).unsqueeze(0)
        valid = mask & torch.isfinite(factors) & torch.isfinite(target)
        valid_assets = valid.sum(dim=-1)                                    # B x T
        eligible = mask[0].any(dim=-1) & gate                               # T
        eligible_days = int(eligible.sum().item())
        daily_ic = self._daily_ic(factors, target, valid)
        ic_days = torch.isfinite(daily_ic)
        ic_mean = self._finite_mean(daily_ic, 1)
        ic_std = self._finite_std(daily_ic, 1)
        icir = torch.where(torch.isfinite(ic_std) & (ic_std > 0), ic_mean / ic_std, 0.)
        weights = self._weights(factors, valid)
        gross = (weights * torch.where(valid, target, 0.)).sum(dim=-1)
        turnover = torch.zeros_like(gross)
        if gross.shape[1] > 1:
            turnover[:, 1:] = (weights[:, 1:] - weights[:, :-1]).abs().sum(dim=-1) * .5
        net = gross - turnover * self.config.scoring.transaction_cost_bps / 10_000
        wealth = (1 + net).cumprod(dim=1)
        peaks = torch.cummax(torch.cat((torch.ones((len(factors), 1), device=self.device, dtype=self.dtype),
                                        wealth), dim=1), dim=1).values[:, 1:]
        drawdown = (wealth / peaks - 1).min(dim=1).values
        assets_on_ic_days = torch.where(ic_days, valid_assets.to(self.dtype), torch.nan)
        median_assets = torch.nanquantile(assets_on_ic_days, .5, dim=1)
        median_assets = torch.where(ic_days.any(dim=1), median_assets, 0.)
        gross_mean, net_mean = gross.mean(dim=1), net.mean(dim=1)
        gross_std, net_std = gross.std(dim=1, correction=1), net.std(dim=1, correction=1)
        sharpe_gross = torch.where(gross_std > 0, gross_mean / gross_std * math.sqrt(252.), torch.nan)
        sharpe_net = torch.where(net_std > 0, net_mean / net_std * math.sqrt(252.), torch.nan)
        gate_cells = (mask[0] & gate[:, None]).sum().item()
        tensors = {
            "ic_mean": ic_mean, "ic_std": ic_std, "icir": icir,
            "long_short_mean": gross_mean, "sharpe_gross": sharpe_gross, "sharpe_net": sharpe_net,
            "annual_return_net": net_mean * 252,
            "cumulative_return_gross": (1 + gross).prod(dim=1) - 1,
            "cumulative_return_net": (1 + net).prod(dim=1) - 1,
            "max_drawdown": drawdown, "turnover": turnover.mean(dim=1),
            "coverage_ratio": (valid & gate[None, :, None]).sum(dim=(1, 2)) / max(1, gate_cells),
            "active_days": valid.any(dim=-1).sum(dim=1),
            "ic_valid_days": ic_days.sum(dim=1),
            "ic_gate_days": (ic_days & eligible).sum(dim=1),
            "robust_days": ((valid_assets >= 30) & eligible).sum(dim=1),
            "median_assets_per_ic_day": median_assets,
        }
        if with_perm:
            tensors["perm_z"] = self._perm_z(factors)
            # port: median distinct values per day after the warm-up (our quality rule)
            ordered = torch.sort(torch.where(torch.isfinite(factors), factors, torch.inf), dim=-1).values
            new = torch.isfinite(ordered)
            new[..., 1:] &= ordered[..., 1:] != ordered[..., :-1]
            distinct = new.sum(-1).to(self.dtype)
            rows_ok = gate.unsqueeze(0) & torch.isfinite(factors).any(-1)
            tensors["distinct_per_day"] = torch.nanquantile(torch.where(rows_ok, distinct, torch.nan), .5, dim=1)
        host = {name: value.detach().cpu().numpy() for name, value in tensors.items()}
        host_net = net.detach().cpu().numpy()
        host_ic = daily_ic.detach().cpu().numpy()
        dates = self.index[np.asarray(self.split_rows[split].cpu())]
        output = []
        for i in range(len(factors)):
            metric = SplitMetrics(
                ic_mean=float(host["ic_mean"][i]), ic_std=float(host["ic_std"][i]),
                icir=float(host["icir"][i]), long_short_mean=float(host["long_short_mean"][i]),
                sharpe_gross=float(host["sharpe_gross"][i]), sharpe_net=float(host["sharpe_net"][i]),
                annual_return_net=float(host["annual_return_net"][i]),
                cumulative_return_gross=float(host["cumulative_return_gross"][i]),
                cumulative_return_net=float(host["cumulative_return_net"][i]),
                max_drawdown=float(host["max_drawdown"][i]), turnover=float(host["turnover"][i]),
                coverage_ratio=float(host["coverage_ratio"][i]),
                active_days=int(host["active_days"][i]),
                ic_valid_days=int(host["ic_valid_days"][i]),
                ic_valid_day_ratio=(int(host["ic_gate_days"][i]) / eligible_days if eligible_days else 0.),
                robust_ic_day_ratio=(int(host["robust_days"][i]) / eligible_days if eligible_days else 0.),
                median_assets_per_ic_day=float(host["median_assets_per_ic_day"][i]),
                perm_z=float(host["perm_z"][i]) if with_perm else np.nan,
                distinct_per_day=float(host["distinct_per_day"][i]) if with_perm else np.nan,
            )
            output.append((metric, pd.Series(host_net[i], index=dates),
                           pd.Series(host_ic[i], index=dates).dropna()))
        return output

    def _error_result(self, candidate, exc, elapsed):
        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
            raise exc
        empty = SplitMetrics()
        return EvaluationResult(
            candidate_id=candidate.candidate_id, status="error", sign=1,
            train=empty, validation=None, test=None, full=None,
            stability_score=-1., raw_quality_score=-1.,
            complexity_penalty=0., similarity_penalty=0., adjusted_score=-1.,
            error_code=f"{type(exc).__name__}:{exc}",
            elapsed_seconds=elapsed,
        ), None

    def factor_values(self, nodes):
        """Raw (un-oriented) factor tensors for the given roots (used by parity checks)."""
        with self.torch.inference_mode():
            return self.evaluate_asts(nodes)

    def evaluate_many(self, candidates):
        """Execute and score one heterogeneous candidate wave on the device."""
        torch = self.torch
        candidates = tuple(candidates)
        if not candidates:
            return []
        batch_started = time.perf_counter()
        output = [None] * len(candidates)
        with torch.inference_mode():
            try:
                factor_batch = self.evaluate_asts(candidate.scored_ast for candidate in candidates)
            except (TypeError, ValueError) as exc:
                # isolate a malformed candidate instead of failing the whole wave
                factor_batch = None
                batch_error = exc
            positions, raw_factors, valid_candidates = [], [], []
            for position, candidate in enumerate(candidates):
                try:
                    raw = (factor_batch[position] if factor_batch is not None
                           else self.evaluate_asts((candidate.scored_ast,))[0])
                    train_rows = raw.index_select(0, self.split_rows["train"])
                    if not bool(torch.isfinite(train_rows).any().item()):
                        raise ValueError("empty_factor")
                except Exception as exc:
                    output[position] = self._error_result(candidate, exc, time.perf_counter() - batch_started)
                    continue
                positions.append(position)
                raw_factors.append(raw)
                valid_candidates.append(candidate)
            if not raw_factors:
                return output
            raw_batch = torch.stack(raw_factors, dim=0)
            train = raw_batch.index_select(1, self.split_rows["train"])
            mask = self.masks["train"].unsqueeze(0)
            target = self.target.index_select(0, self.split_rows["train"]).unsqueeze(0)
            valid = mask & torch.isfinite(train) & torch.isfinite(target)
            train_gross = (self._weights(train, valid) * torch.where(valid, target, 0.)).sum(dim=(1, 2))
            signs = torch.where(train_gross >= 0, 1., -1.).to(self.dtype)
            oriented = raw_batch * signs[:, None, None]
            train_payloads = self._split_metrics_many(
                oriented.index_select(1, self.split_rows["train"]), "train", with_perm=True)
            validation_payloads = self._split_metrics_many(
                oriented.index_select(1, self.split_rows["validation"]), "validation")
            host_signs = signs.detach().cpu().numpy()
            elapsed_per_candidate = (time.perf_counter() - batch_started) / len(valid_candidates)
            for local, candidate in enumerate(valid_candidates):
                train_m, train_net, _train_ic = train_payloads[local]
                validation_m, val_net, _val_ic = validation_payloads[local]
                try:
                    stability = 0.0     # unused by the central-policy quality
                    quality = _quality(train_m, validation_m, stability, self.config)
                    complexity = max(0, candidate.node_count - self.config.scoring.free_nodes) \
                        * self.config.scoring.complexity_penalty_per_node
                    error = _gate(train_m, validation_m, self.config)
                except Exception as exc:
                    output[positions[local]] = self._error_result(candidate, exc, elapsed_per_candidate)
                    continue
                evaluation = EvaluationResult(
                    candidate_id=candidate.candidate_id,
                    status="accepted" if error is None else "rejected",
                    sign=int(host_signs[local]),
                    train=train_m, validation=validation_m, test=None, full=None,
                    stability_score=stability, raw_quality_score=quality,
                    complexity_penalty=complexity, similarity_penalty=0.,
                    adjusted_score=quality - complexity, error_code=error,
                    elapsed_seconds=elapsed_per_candidate,
                )
                output[positions[local]] = (evaluation, {"train": train_net, "validation": val_net})
        return output

    def evaluate_values(self, frames):
        """Train/validation long-short series of external factors (the pool archive)."""
        torch = self.torch
        with torch.inference_mode():
            raw = torch.stack([self._tensor(frame.reindex(index=self.index, columns=self.columns))
                               for frame in frames], dim=0)
            train = raw.index_select(1, self.split_rows["train"])
            mask = self.masks["train"].unsqueeze(0)
            target = self.target.index_select(0, self.split_rows["train"]).unsqueeze(0)
            valid = mask & torch.isfinite(train) & torch.isfinite(target)
            gross = (self._weights(train, valid) * torch.where(valid, target, 0.)).sum(dim=(1, 2))
            raw = raw * torch.where(gross >= 0, 1., -1.).to(self.dtype)[:, None, None]
            out = []
            tr = self._split_metrics_many(raw.index_select(1, self.split_rows["train"]), "train")
            va = self._split_metrics_many(raw.index_select(1, self.split_rows["validation"]), "validation")
            for (m_tr, n_tr, _), (m_va, n_va, _) in zip(tr, va):
                out.append(({"train": m_tr, "validation": m_va}, {"train": n_tr, "validation": n_va}))
            return out
