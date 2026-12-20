"""Backend-agnostic numerics (numpy or torch) for the structured heads and the league objective.

Every function takes an ``ops`` object exposing ``exp, log, logsumexp, sigmoid, where, minimum, maximum, clip`` so that the
same code is unit-tested with numpy and differentiated with torch.
"""
from __future__ import annotations

from typing import Any

import numpy as np

NEG = -1.0e9


class NumpyOps:
    name = "numpy"

    @staticmethod
    def exp(x):
        return np.exp(x)

    @staticmethod
    def log(x):
        return np.log(x)

    @staticmethod
    def logsumexp(x, axis, keepdims=False):
        m = np.max(x, axis=axis, keepdims=True)
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
        return out if keepdims else np.squeeze(out, axis=axis)

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

    @staticmethod
    def where(c, a, b):
        return np.where(c, a, b)

    @staticmethod
    def minimum(a, b):
        return np.minimum(a, b)

    @staticmethod
    def maximum(a, b):
        return np.maximum(a, b)

    @staticmethod
    def clip(x, lo, hi):
        return np.clip(x, lo, hi)


def torch_ops():
    import torch

    class TorchOps:
        name = "torch"
        exp = staticmethod(torch.exp)
        log = staticmethod(torch.log)
        sigmoid = staticmethod(torch.sigmoid)
        where = staticmethod(torch.where)

        @staticmethod
        def logsumexp(x, axis, keepdims=False):
            return torch.logsumexp(x, dim=axis, keepdim=keepdims)

        @staticmethod
        def minimum(a, b):
            return torch.minimum(a, b) if torch.is_tensor(b) else torch.clamp(a, max=b)

        @staticmethod
        def maximum(a, b):
            return torch.maximum(a, b) if torch.is_tensor(b) else torch.clamp(a, min=b)

        @staticmethod
        def clip(x, lo, hi):
            return torch.clamp(x, lo, hi)

    return TorchOps()


def masked_log_softmax(ops: Any, logits, valid, axis: int = -1):
    z = ops.where(valid > 0, logits, NEG)
    return z - ops.logsumexp(z, axis=axis, keepdims=True)


def sinkhorn_log_plan(ops: Any, affinity, valid, log_col, eps: float, iters: int):
    """Row-stochastic transport plan of vehicles to objectives.

    ``affinity`` [B, n, Q], ``valid`` [B, n, Q] in {0, 1}, ``log_col`` [B, Q] log column marginals (sum of exp = 1). The row
    marginals are 1/n; the plan is rescaled by n so that every row sums to exactly one (the row scaling is updated last) and
    the column sums approximate ``n * exp(log_col)``.
    """
    n = affinity.shape[1]
    log_k = ops.where(valid > 0, affinity / eps, NEG)
    log_r = -float(np.log(n))
    log_u = log_k[:, :, :1] * 0.0
    log_v = log_k[:, :1, :] * 0.0
    for _ in range(iters):
        log_v = log_col[:, None, :] - ops.logsumexp(log_k + log_u, axis=1, keepdims=True)
        log_u = log_r - ops.logsumexp(log_k + log_v, axis=2, keepdims=True)
    log_u = log_r - ops.logsumexp(log_k + log_v, axis=2, keepdims=True)
    return log_u + log_k + log_v + float(np.log(n))


def soft_arrival(ops: Any, weights, eta, tau: float, cap: float):
    """Weighted soft-minimum arrival time per objective, saturating at ``cap``. ``weights``/``eta`` [B, m, Q] -> [B, Q].

    The cap enters as a constant pseudo-vehicle of mass exp(-cap / tau), so objectives without effort get exactly ``cap``.
    """
    safe = ops.maximum(weights, 1.0e-8)
    z = ops.where(weights > 1.0e-8, ops.log(safe) - eta / tau, NEG)
    lse = ops.logsumexp(z, axis=1)
    floor = -cap / tau
    m = ops.maximum(lse, floor)
    return -tau * (m + ops.log(ops.exp(lse - m) + ops.exp(floor - m)))


def win_probability(ops: Any, t_adv, t_own, kappa: float):
    return ops.sigmoid((t_adv - t_own) / kappa)


def contest_value(ops: Any, t_own, t_adv, effort, values, exclusive, kappa: float):
    """V = sum_q v_q m_q (2 w_q - 1) over exclusive (gate) objectives; returns (V [B], w [B, Q])."""
    w = win_probability(ops, t_adv, t_own, kappa)
    v = (values * exclusive * effort * (2.0 * w - 1.0)).sum(axis=-1)
    return v, w


def softmin_aggregate(ops: Any, returns, lam: float, log_weights=None, axis: int = -1):
    """-(1/lam) log sum_r omega_r exp(-lam R_r); uniform weights when ``log_weights`` is None."""
    n = returns.shape[axis]
    lw = -float(np.log(n)) if log_weights is None else log_weights
    return -(1.0 / lam) * ops.logsumexp(-lam * returns + lw, axis=axis)
