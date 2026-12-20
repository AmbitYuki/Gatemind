"""Directive and observation containers exchanged between commanders and the environment."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from gatemind.sim.entities import Arena


@dataclass
class Directive:
    """Per-vehicle objective and maneuver mode; ``points`` optionally overrides the objective with a fixed target."""

    objective: np.ndarray
    mode: np.ndarray
    points: Optional[np.ndarray] = None

    def copy(self) -> "Directive":
        return Directive(self.objective.copy(), self.mode.copy(), None if self.points is None else self.points.copy())

    @staticmethod
    def default(n: int, goal_index: int) -> "Directive":
        return Directive(np.full(n, goal_index, dtype=np.int64), np.zeros(n, dtype=np.int64))


@dataclass
class TeamView:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    state: np.ndarray
    target: np.ndarray
    mode: np.ndarray
    passed: np.ndarray
    arrived: np.ndarray
    risk: np.ndarray
    solid_clearance: np.ndarray

    @property
    def n(self) -> int:
        return self.pos.shape[0]


@dataclass
class Observation:
    """Full-state observation from the viewpoint of ``team`` (``own`` is the ego team, ``opp`` the adversary)."""

    t: float
    team: int
    arena: Arena
    own: TeamView
    opp: TeamView
    gate_owner: np.ndarray
    scores: np.ndarray
    box_centers: np.ndarray
    box_yaws: np.ndarray
    box_vels: np.ndarray
    box_rates: np.ndarray
    interventions: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def n_gates(self) -> int:
        return len(self.arena.gates)

    @property
    def goal_index(self) -> int:
        return len(self.arena.gates)

    @property
    def goal_own(self) -> np.ndarray:
        return self.arena.goals[self.team]

    @property
    def goal_opp(self) -> np.ndarray:
        return self.arena.goals[1 - self.team]
