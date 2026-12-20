from __future__ import annotations

from typing import Protocol, Tuple

import numpy as np

from gatemind.sim.observation import Directive, Observation

EtaPair = Tuple[np.ndarray, np.ndarray]


class Policy(Protocol):
    """A team-level decision maker queried once per commander period."""

    name: str

    def reset(self, team: int, seed: int) -> None: ...

    def act(self, obs: Observation, eta: EtaPair) -> Directive: ...

    def decision_latency(self, obs: Observation) -> float: ...


class ScriptedPolicy:
    name = "scripted"
    latency = 0.005

    def __init__(self) -> None:
        self.team = 0
        self.rng = np.random.default_rng(0)

    def reset(self, team: int, seed: int) -> None:
        self.team = team
        self.rng = np.random.default_rng(seed)

    def decision_latency(self, obs: Observation) -> float:
        return self.latency
