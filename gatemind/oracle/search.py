"""Stage-1 search oracle: beam-searched candidate assignments, a restricted zero-sum matrix game, and fictitious play."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from gatemind.config import HeadConfig, TokenizerConfig
from gatemind.scripted.common import ADVANCE, DETOUR, HOLD, YIELD
from gatemind.sim.observation import Observation
from gatemind.tokenization.arbitration import objective_mask
from gatemind.utils.seeding import logistic


@dataclass
class OracleResult:
    objective: np.ndarray
    mode: np.ndarray
    opp_target: np.ndarray
    mixture: np.ndarray
    candidates: np.ndarray
    game_value: float


class SearchOracle:
    def __init__(self, tok: TokenizerConfig, heads: HeadConfig, beam: int = 64, fp_iters: int = 2000, duplicate_penalty: float = 6.0,
                 coverage_bonus: float = 4.0):
        self.tok = tok
        self.heads = heads
        self.beam = beam
        self.fp_iters = fp_iters
        self.dup = duplicate_penalty
        self.cov = coverage_bonus

    def beam_candidates(self, eta: np.ndarray, mask: np.ndarray, n_gates: int) -> np.ndarray:
        """Top-C joint assignments ranked by summed ETA with a duplicate penalty and a gate-coverage bonus. Returns [C, n]."""
        n, Q = eta.shape
        cost = np.where(mask > 0, eta, 1e3)
        partial: List[Tuple[float, Tuple[int, ...]]] = [(0.0, ())]
        for i in range(n):
            expanded = []
            for c, seq in partial:
                for q in range(Q):
                    extra = cost[i, q]
                    if q < n_gates and q in seq:
                        extra += self.dup
                    if q < n_gates and q not in seq and mask[i, q] > 0:
                        extra -= self.cov
                    expanded.append((c + extra, seq + (q,)))
            expanded.sort(key=lambda item: item[0])
            partial = expanded[: self.beam]
        cands = np.array([seq for _, seq in partial], dtype=np.int64)
        feasible = np.array([all(mask[i, q] > 0 for i, q in enumerate(row)) for row in cands])
        if not feasible.any():
            return np.full((1, n), n_gates, dtype=np.int64)
        return cands[feasible]

    @staticmethod
    def _team_arrival(assign: np.ndarray, eta: np.ndarray, Q: int, cap: float = 60.0) -> Tuple[np.ndarray, np.ndarray]:
        C, n = assign.shape
        T = np.full((C, Q), cap)
        m = np.zeros((C, Q))
        for q in range(Q):
            hit = assign == q
            m[:, q] = hit.sum(axis=1)
            vals = np.where(hit, eta[None, :, q], np.inf).min(axis=1)
            T[:, q] = np.where(np.isfinite(vals), vals, cap)
        return T, m

    def payoff_matrix(self, a_own: np.ndarray, a_opp: np.ndarray, eta_own: np.ndarray, eta_opp: np.ndarray, values: np.ndarray, n_gates: int) -> np.ndarray:
        Q = n_gates + 1
        T_e, m_e = self._team_arrival(a_own, eta_own, Q)
        T_o, m_o = self._team_arrival(a_opp, eta_opp, Q)
        excl = np.zeros(Q)
        excl[:n_gates] = 1.0
        w = logistic((T_o[None, :, :] - T_e[:, None, :]) / self.heads.kappa_w)
        v_e = np.einsum("q,aq,abq->ab", values * excl, m_e, 2.0 * w - 1.0)
        v_o = np.einsum("q,bq,abq->ab", values * excl, m_o, 2.0 * (1.0 - w) - 1.0)
        return v_e - v_o

    def solve_game(self, payoff: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        Ce, Co = payoff.shape
        cnt_e, cnt_o = np.zeros(Ce), np.zeros(Co)
        cnt_e[0] += 1.0
        cnt_o[0] += 1.0
        for _ in range(self.fp_iters):
            br_e = int(np.argmax(payoff @ (cnt_o / cnt_o.sum())))
            br_o = int(np.argmin((cnt_e / cnt_e.sum()) @ payoff))
            cnt_e[br_e] += 1.0
            cnt_o[br_o] += 1.0
        x, y = cnt_e / cnt_e.sum(), cnt_o / cnt_o.sum()
        return x, y, float(x @ payoff @ y)

    def modes_and_objectives(self, obs: Observation, objective: np.ndarray, eta_own: np.ndarray, eta_opp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        K = obs.n_gates
        n = obs.own.n
        m_own = objective_mask(obs.own, obs.gate_owner, K) > 0
        m_opp = objective_mask(obs.opp, obs.gate_owner, K) > 0
        t_own = np.where(m_own[:, :K], eta_own[:, :K], np.inf).min(axis=0)
        t_opp = np.where(m_opp[:, :K], eta_opp[:, :K], np.inf).min(axis=0)
        t_own, t_opp = np.minimum(t_own, 60.0), np.minimum(t_opp, 60.0)
        w = logistic((t_opp - t_own) / self.heads.kappa_w)
        delta = t_opp - t_own
        obj = objective.copy()
        mode = np.full(n, ADVANCE, dtype=np.int64)
        taken = {int(q) for q in obj if q < K}
        for i in range(n):
            q = int(obj[i])
            if q == K:
                mode[i] = HOLD if obs.own.arrived[i] else ADVANCE
                continue
            if w[q] >= 0.5:
                continue
            if abs(delta[q]) < self.tok.tau_c:
                mode[i] = YIELD
                continue
            alternatives = [g for g in range(K) if m_own[i, g] and g not in taken and w[g] >= 0.5]
            if alternatives:
                alt = min(alternatives, key=lambda g: eta_own[i, g])
                taken.add(alt)
                obj[i] = alt
                mode[i] = DETOUR
            else:
                obj[i] = K
                mode[i] = DETOUR
        return obj, mode

    def label(self, obs: Observation, eta: Tuple[np.ndarray, np.ndarray]) -> OracleResult:
        K = obs.n_gates
        eta_own, eta_opp = eta
        m_own = objective_mask(obs.own, obs.gate_owner, K)
        m_opp = objective_mask(obs.opp, obs.gate_owner, K)
        a_own = self.beam_candidates(eta_own, m_own, K)
        a_opp = self.beam_candidates(eta_opp, m_opp, K)
        payoff = self.payoff_matrix(a_own, a_opp, eta_own, eta_opp, obs.arena.objective_values(), K)
        x, y, value = self.solve_game(payoff)
        best = a_own[int(np.argmax(x - 1e-9 * np.arange(len(x))))]
        objective, mode = self.modes_and_objectives(obs, best, eta_own, eta_opp)
        return OracleResult(objective, mode, obs.opp.target.copy(), x, a_own, value)
