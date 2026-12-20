"""Scripted rivals: four seen opponents used in the initial league and three held-out opponents."""
from __future__ import annotations

from typing import Dict

import numpy as np

from gatemind.scripted import common as C
from gatemind.scripted.base import EtaPair, ScriptedPolicy
from gatemind.sim.observation import Directive, Observation
from gatemind.tokenization.arbitration import arbitration
from gatemind.config import TokenizerConfig


class Greedy(ScriptedPolicy):
    name = "greedy"

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        return C.directive(C.greedy_objectives(obs, eta[0]))


class Rush(ScriptedPolicy):
    """Sends the whole team to the gate with the lowest mean ETA and never reconsiders."""

    name = "rush"

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        K = obs.n_gates
        cost = C.masked_eta(obs, eta[0])[:, :K]
        usable = np.isfinite(cost).any(axis=0)
        if not usable.any():
            return C.directive(np.full(obs.own.n, K))
        mean = C.column_mean(cost)
        target = int(np.argmin(mean))
        obj = np.where(np.isfinite(cost[:, target]), target, K)
        return C.directive(obj)


class Flank(ScriptedPolicy):
    """Splits into two groups that take the two closest gates from opposite lateral sides."""

    name = "flank"

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        K = obs.n_gates
        n = obs.own.n
        cost = C.masked_eta(obs, eta[0])[:, :K]
        usable = np.isfinite(cost).any(axis=0)
        if not usable.any():
            return C.directive(np.full(n, K))
        mean = C.column_mean(cost)
        order = np.argsort(mean)
        gates = [int(g) for g in order[:2] if np.isfinite(mean[g])]
        obj = np.full(n, K, dtype=np.int64)
        mode = np.zeros(n, dtype=np.int64)
        for i in range(n):
            g = gates[i % len(gates)]
            if np.isfinite(cost[i, g]):
                obj[i] = g
                mode[i] = C.ADVANCE if i % 2 == 0 else C.DETOUR
        return C.directive(obj, mode)


class NeverYield(ScriptedPolicy):
    """Piles onto the most contested gates and never yields or detours."""

    name = "never_yield"

    def __init__(self) -> None:
        super().__init__()
        self.tok = TokenizerConfig()

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        K = obs.n_gates
        n = obs.own.n
        arb = arbitration(obs, eta[0], eta[1], self.tok)
        obj = C.greedy_objectives(obs, eta[0])
        live = np.nonzero(arb.live)[0]
        if len(live):
            tightest = live[np.argsort(np.abs(arb.delta[live]))][:2]
            cost = C.masked_eta(obs, eta[0])
            taken = set()
            for g in tightest:
                ranked = np.argsort(cost[:, g])
                for i in ranked[:2]:
                    if np.isfinite(cost[i, g]) and i not in taken:
                        obj[i] = g
                        taken.add(int(i))
        return C.directive(obj, C.ADVANCE)


class Blocker(ScriptedPolicy):
    """Parks two vehicles in front of the gate the adversary is about to take and sends the rest greedily."""

    name = "blocker"

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        K = obs.n_gates
        n = obs.own.n
        obj = C.greedy_objectives(obs, eta[0])
        mode = np.zeros(n, dtype=np.int64)
        points = np.full((n, 3), np.nan)
        open_g = [k for k in range(K) if obs.gate_owner[k] == -1]
        if open_g:
            e_opp = np.where(obs.opp.passed[:, open_g], np.inf, eta[1][:, open_g])
            lead_gate = open_g[int(np.argmin(e_opp.min(axis=0)))]
            g = obs.arena.gates[lead_gate]
            leader = int(np.argmin(e_opp[:, open_g.index(lead_gate)]))
            side = np.sign(np.dot(obs.opp.pos[leader] - g.center, g.normal)) or 1.0
            blockers = np.argsort(np.linalg.norm(obs.own.pos - g.center, axis=1))[:2]
            lateral = np.array([-g.normal[1], g.normal[0], 0.0])
            for rank, i in enumerate(blockers):
                points[i] = g.center + side * g.normal * 1.3 + (rank - 0.5) * 0.9 * lateral
                obj[i] = lead_gate
        return C.directive(obj, mode, points)


class Lure(ScriptedPolicy):
    """Feints toward a gate with two vehicles and switches once the adversary commits to it."""

    name = "lure"

    def reset(self, team: int, seed: int) -> None:
        super().reset(team, seed)
        self.feint = -1
        self.switched = False

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        K = obs.n_gates
        n = obs.own.n
        base = C.greedy_objectives(obs, eta[0])
        cost = C.masked_eta(obs, eta[0])[:, :K]
        gates = np.where(np.isfinite(cost).any(axis=0))[0]
        if len(gates) < 2:
            return C.directive(base)
        if self.feint < 0 or obs.gate_owner[self.feint] != -1:
            order = gates[np.argsort(np.where(np.isfinite(cost[:, gates]), cost[:, gates], np.inf).min(axis=0))]
            self.feint = int(order[1]) if len(order) > 1 else int(order[0])
            self.switched = False
        committed = int(np.sum(obs.opp.target == self.feint)) >= 2
        lures = np.argsort(cost[:, self.feint])[:2]
        obj = base.copy()
        mode = np.zeros(n, dtype=np.int64)
        if committed:
            self.switched = True
        if not self.switched:
            for i in lures:
                obj[i] = self.feint
                mode[i] = C.YIELD
        else:
            for i in lures:
                alt = [g for g in gates if g != self.feint]
                if alt:
                    obj[i] = int(alt[int(np.argmin(cost[i, alt]))])
            for i in range(n):
                if i not in lures:
                    obj[i] = self.feint
        return C.directive(obj, mode)


class Mirror(ScriptedPolicy):
    """Copies the adversary's current assignment vehicle by vehicle."""

    name = "mirror"

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        K = obs.n_gates
        fallback = C.greedy_objectives(obs, eta[0])
        mask = C.eligible(obs)
        obj = np.array([int(obs.opp.target[i]) if mask[i, int(obs.opp.target[i])] else int(fallback[i]) for i in range(obs.own.n)], dtype=np.int64)
        return C.directive(obj)


SCRIPTED: Dict[str, type] = {"greedy": Greedy, "rush": Rush, "flank": Flank, "never_yield": NeverYield, "blocker": Blocker, "lure": Lure, "mirror": Mirror}
