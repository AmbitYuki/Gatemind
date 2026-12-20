"""Scene event detection and the recency-weighted event memory that feeds the textual part of the prompt."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from gatemind.config import TokenizerConfig
from gatemind.sim.entities import STATE_INDEX
from gatemind.sim.observation import Observation
from gatemind.tokenization.arbitration import Arbitration

LEVEL_NAMES = {1: "LOW", 2: "MID", 3: "HIGH"}


@dataclass
class Event:
    kind: str
    subject: str
    level: int
    t: float
    text: str

    @property
    def key(self) -> Tuple[str, str]:
        return (self.kind, self.subject)

    def line(self) -> str:
        return f"[{LEVEL_NAMES[self.level]}] {self.text}"


def _uav_name(team_rel: int, i: int) -> str:
    return f"{'A' if team_rel == 0 else 'B'}{i + 1}"


class EventDetector:
    def __init__(self, cfg: TokenizerConfig, close_range: float = 2.6, conflict_horizon: float = 2.5, conflict_gap: float = 1.0):
        self.cfg = cfg
        self.close_range = close_range
        self.horizon = conflict_horizon
        self.gap = conflict_gap

    def detect(self, obs: Observation, arb: Arbitration) -> List[Event]:
        events: List[Event] = []
        K = obs.n_gates
        for k in range(K):
            if arb.live[k] and arb.score[k] > 0.5:
                first = "A" if arb.delta[k] >= 0 else "B"
                events.append(Event("contest", f"G{k + 1}", 3, obs.t,
                                    f"G{k + 1} contested: A {arb.eta_own[k]:.1f}s / B {arb.eta_opp[k]:.1f}s -> {first} first"))
        for rel, view in ((0, obs.own), (1, obs.opp)):
            other = "B" if rel == 0 else "A"
            for i in range(view.n):
                name = _uav_name(rel, i)
                st = int(view.state[i])
                tgt = int(view.target[i])
                if st == STATE_INDEX["yield"] and tgt < K:
                    events.append(Event("yield", name, 2, obs.t, f"{name} yields at G{tgt + 1} to {other}"))
                elif st == STATE_INDEX["avoid"]:
                    events.append(Event("avoid", name, 1, obs.t, f"{name} evades an obstacle or vehicle"))
        for i in range(obs.own.n):
            for j in range(obs.opp.n):
                d = float(np.linalg.norm(obs.own.pos[i] - obs.opp.pos[j]))
                if d < self.close_range:
                    events.append(Event("close", f"{_uav_name(0, i)}-{_uav_name(1, j)}", 3, obs.t, f"{_uav_name(0, i)} and {_uav_name(1, j)} within {d:.1f}m"))
        events.extend(self._predicted_conflicts(obs))
        for rel, view in ((0, obs.own), (1, obs.opp)):
            for w in obs.arena.winds:
                inside = w.contains(view.pos[:, :2])
                for i in np.nonzero(inside)[0]:
                    events.append(Event("gust", f"{_uav_name(rel, int(i))}-W{w.index + 1}", 1, obs.t, f"{_uav_name(rel, int(i))} in gust zone W{w.index + 1}"))
        return events

    def _predicted_conflicts(self, obs: Observation) -> List[Event]:
        out: List[Event] = []
        arena = obs.arena
        moving = [k for k, b in enumerate(arena.boxes) if b.moving]
        if not moving:
            return out
        from gatemind.utils.geometry import box_sdf

        steps = np.linspace(0.5, self.horizon, 5)
        for rel, view in ((0, obs.own), (1, obs.opp)):
            for i in range(view.n):
                best: Dict[int, Tuple[float, float]] = {}
                for tau in steps:
                    p = view.pos[i] + view.vel[i] * tau
                    for k in moving:
                        c, yaw, _, _ = arena.boxes[k].pose(obs.t + tau)
                        sdf, _ = box_sdf(p[None, :], c, arena.boxes[k].half, yaw, arena.boxes[k].z_top)
                        gap = float(sdf[0]) - arena.cfg.uav_radius
                        if gap < self.gap and (k not in best or gap < best[k][1]):
                            best[k] = (float(tau), gap)
                for k, (tau, gap) in best.items():
                    name = _uav_name(rel, i)
                    out.append(Event("conflict", f"{name}-S{k + 1}", 2, obs.t, f"{name} predicted conflict with moving S{k + 1} in {tau:.1f}s (gap {max(gap, 0.0):.1f}m)"))
        return out


class EventMemory:
    """Keeps the latest occurrence of every event and serves the ``L_ev`` events of largest recency-weighted salience."""

    def __init__(self, cfg: TokenizerConfig, capacity: int = 64):
        self.cfg = cfg
        self.capacity = capacity
        self.store: Dict[Tuple[str, str], Event] = {}

    def reset(self) -> None:
        self.store.clear()

    def update(self, events: List[Event]) -> None:
        for e in events:
            self.store[e.key] = e
        if len(self.store) > self.capacity:
            oldest = sorted(self.store.values(), key=lambda e: e.t)[: len(self.store) - self.capacity]
            for e in oldest:
                self.store.pop(e.key, None)

    def salience(self, e: Event, t: float) -> float:
        return e.level * float(np.exp(-(t - e.t) / self.cfg.tau_m))

    def top(self, t: float, k: int | None = None) -> List[Event]:
        k = self.cfg.event_len if k is None else k
        ranked = sorted(self.store.values(), key=lambda e: (-self.salience(e, t), e.key))
        return ranked[:k]

    def lines(self, t: float, k: int | None = None) -> List[Tuple[int, str]]:
        return [(e.level, e.line()) for e in self.top(t, k)]
