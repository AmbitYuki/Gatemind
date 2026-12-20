"""Route-based arrival-time estimates used by the tokenizer, the oracle, and the scripted policies."""
from __future__ import annotations

import numpy as np

from gatemind.sim.entities import Arena
from gatemind.utils.geometry import segment_hits_box


class EtaModel:
    """ETA of a vehicle at an objective: path length through the approach point over a nominal speed."""

    def __init__(self, arena: Arena, speed_fraction: float = 0.8, turn_cost: float = 0.35, detour_penalty: float = 1.2,
                 approach_dist: float = 1.6, cap: float = 60.0):
        self.arena = arena
        self.v_nom = speed_fraction * arena.cfg.v_max
        self.turn_cost = turn_cost
        self.detour_penalty = detour_penalty
        self.approach = approach_dist
        self.cap = cap

    def _blocked(self, p0: np.ndarray, p1: np.ndarray, t: float) -> int:
        centers, yaws, _, _ = self.arena.box_poses(t)
        hits = 0
        for i, b in enumerate(self.arena.boxes):
            if min(p0[2], p1[2]) > b.z_top + 0.3:
                continue
            if segment_hits_box(p0, p1, centers[i], b.half, yaws[i], margin=0.5):
                hits += 1
        return hits

    def eta(self, pos: np.ndarray, vel: np.ndarray, team: int, q: int, t: float) -> float:
        arena = self.arena
        K = len(arena.gates)
        if q < K:
            g = arena.gates[q]
            side = np.sign(np.dot(pos - g.center, g.normal)) or 1.0
            approach = g.center + side * g.normal * self.approach
            legs = [(pos, approach), (approach, g.center)]
            heading_target = approach
        else:
            legs = [(pos, arena.goals[team])]
            heading_target = arena.goals[team]
        length = 0.0
        penalty = 0.0
        for a, b in legs:
            length += float(np.linalg.norm(b - a))
            penalty += self.detour_penalty * self._blocked(a, b, t)
        to_target = heading_target - pos
        n = np.linalg.norm(to_target)
        turn = 0.0
        speed = np.linalg.norm(vel)
        if n > 1e-6 and speed > 0.3:
            cosang = np.clip(np.dot(vel, to_target) / (speed * n), -1.0, 1.0)
            turn = self.turn_cost * np.arccos(cosang)
        return float(min(length / self.v_nom + penalty + turn, self.cap))

    def matrix(self, positions: np.ndarray, velocities: np.ndarray, team: int, t: float) -> np.ndarray:
        n = positions.shape[0]
        Q = self.arena.n_objectives
        out = np.zeros((n, Q))
        for i in range(n):
            for q in range(Q):
                out[i, q] = self.eta(positions[i], velocities[i], team, q, t)
        return out
