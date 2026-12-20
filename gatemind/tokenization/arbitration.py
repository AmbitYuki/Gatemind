"""Arrival margins and contest scores for every gate, plus objective feasibility masks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gatemind.config import TokenizerConfig
from gatemind.sim.observation import Observation, TeamView
from gatemind.utils.seeding import logistic

CONTESTED, OWN_CLAIM, OPP_CLAIM, CLEARED = 0, 1, 2, 3


@dataclass
class Arbitration:
    eta_own: np.ndarray
    eta_opp: np.ndarray
    delta: np.ndarray
    score: np.ndarray
    status: np.ndarray
    live: np.ndarray


def objective_mask(view: TeamView, gate_owner: np.ndarray, n_gates: int) -> np.ndarray:
    """chi[i, q] = 1 if vehicle i can still earn value at objective q (unpassed, unclaimed gate; goal until arrival)."""
    n = view.n
    mask = np.zeros((n, n_gates + 1))
    gate_open = gate_owner == -1
    mask[:, :n_gates] = (~view.passed) & gate_open[None, :]
    mask[:, n_gates] = 1.0
    arrived = view.arrived
    mask[arrived, :n_gates] = 0.0
    return mask


def arbitration(obs: Observation, eta_own: np.ndarray, eta_opp: np.ndarray, cfg: TokenizerConfig, cap: float = 60.0) -> Arbitration:
    K = obs.n_gates
    m_own = objective_mask(obs.own, obs.gate_owner, K)[:, :K] > 0
    m_opp = objective_mask(obs.opp, obs.gate_owner, K)[:, :K] > 0
    e_own = np.where(m_own, eta_own[:, :K], np.inf).min(axis=0)
    e_opp = np.where(m_opp, eta_opp[:, :K], np.inf).min(axis=0)
    e_own = np.minimum(e_own, cap)
    e_opp = np.minimum(e_opp, cap)
    delta = e_opp - e_own
    score = logistic((cfg.tau_c - np.abs(delta)) / cfg.kappa_c)
    status = np.full(K, CONTESTED, dtype=np.int64)
    status[delta >= cfg.tau_c] = OWN_CLAIM
    status[delta <= -cfg.tau_c] = OPP_CLAIM
    live = obs.gate_owner == -1
    status[~live] = CLEARED
    delta = np.where(live, delta, 0.0)
    score = np.where(live, score, 0.0)
    return Arbitration(e_own, e_opp, delta, score, status, live)
