from __future__ import annotations

from typing import List

import numpy as np
from scipy.optimize import linear_sum_assignment

from gatemind.sim.entities import MODE_INDEX
from gatemind.sim.observation import Directive, Observation
from gatemind.tokenization.arbitration import objective_mask

ADVANCE, YIELD, DETOUR, HOLD = (MODE_INDEX[m] for m in ("advance", "yield", "detour", "hold"))


def eligible(obs: Observation) -> np.ndarray:
    return objective_mask(obs.own, obs.gate_owner, obs.n_gates) > 0


def masked_eta(obs: Observation, eta_own: np.ndarray) -> np.ndarray:
    return np.where(eligible(obs), eta_own, np.inf)


def greedy_objectives(obs: Observation, eta_own: np.ndarray) -> np.ndarray:
    """Each vehicle independently takes its fastest eligible gate, or the goal when none is left."""
    K = obs.n_gates
    cost = masked_eta(obs, eta_own)[:, :K]
    obj = np.where(np.isfinite(cost).any(axis=1), np.argmin(np.where(np.isfinite(cost), cost, 1e9), axis=1), K)
    return obj.astype(np.int64)


def hungarian_objectives(obs: Observation, eta_own: np.ndarray) -> np.ndarray:
    """Minimum total-ETA assignment; every gate serves one vehicle, the goal may serve several."""
    K = obs.n_gates
    n = obs.own.n
    cost = masked_eta(obs, eta_own)
    big = 1e4
    cols = np.concatenate([cost[:, :K], np.repeat(cost[:, K:K + 1], n, axis=1)], axis=1)
    cols = np.where(np.isfinite(cols), cols, big)
    rows, picked = linear_sum_assignment(cols)
    obj = np.full(n, K, dtype=np.int64)
    for r, c in zip(rows, picked):
        obj[r] = c if c < K else K
        if cols[r, c] >= big:
            obj[r] = K
    return obj


def directive(obj: np.ndarray, mode: np.ndarray | int = ADVANCE, points: np.ndarray | None = None) -> Directive:
    n = len(obj)
    m = np.full(n, mode, dtype=np.int64) if np.isscalar(mode) else np.asarray(mode, dtype=np.int64)
    return Directive(np.asarray(obj, dtype=np.int64), m, points)


def open_gates(obs: Observation) -> List[int]:
    return [k for k in range(obs.n_gates) if obs.gate_owner[k] == -1 and not obs.own.passed[:, k].all()]


def gate_pressure(obs: Observation, k: int) -> float:
    g = obs.arena.gates[k]
    return float(np.linalg.norm(obs.opp.pos - g.center, axis=1).min())


def column_mean(cost: np.ndarray) -> np.ndarray:
    """Mean over finite entries per column; columns without any finite entry get ``inf``."""
    finite = np.isfinite(cost)
    count = finite.sum(axis=0)
    total = np.where(finite, cost, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.inf)
