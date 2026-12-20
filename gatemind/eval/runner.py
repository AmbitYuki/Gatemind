"""Match driver: schedules commander ticks with simulated decision latency."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from gatemind.config import TimingConfig
from gatemind.scripted.base import Policy
from gatemind.sim.env import GateContestEnv


@dataclass
class MatchResult:
    scores: np.ndarray
    winner: int
    duration: float
    collisions: np.ndarray
    interventions: np.ndarray
    n_pass: np.ndarray
    n_arrive: np.ndarray
    progress: np.ndarray
    decision_latency: List[List[float]] = field(default_factory=lambda: [[], []])
    tokens: List[Optional[int]] = field(default_factory=lambda: [None, None])

    @property
    def score_diff(self) -> float:
        return float(self.scores[0] - self.scores[1])


def play_match(env: GateContestEnv, policies: Sequence[Policy], timing: TimingConfig, seed: int, noise_seed: Optional[int] = None,
               on_tick: Optional[Callable[[GateContestEnv, int], None]] = None, max_time: Optional[float] = None) -> MatchResult:
    env.reset(seed, noise_seed)
    for team, pol in enumerate(policies):
        pol.reset(team, seed * 2 + team)
    latencies: List[List[float]] = [[], []]
    tick = 0
    limit = env.cfg.match_length if max_time is None else min(max_time, env.cfg.match_length)
    while not env.done and env.t < limit - 1e-9:
        if on_tick is not None:
            on_tick(env, tick)
        for team, pol in enumerate(policies):
            obs = env.observe(team)
            eta = env.eta(obs)
            directive = pol.act(obs, eta)
            delay = pol.decision_latency(obs)
            latencies[team].append(delay)
            env.submit(team, directive, delay)
        env.advance(timing.t_c)
        tick += 1
    result = summarize(env, latencies)
    result.tokens = [getattr(p, "last_tokens", None) for p in policies]
    return result


def summarize(env: GateContestEnv, latencies: Optional[List[List[float]]] = None) -> MatchResult:
    return MatchResult(env.scores.copy(), env.winner(), env.t, env.counters["collisions"].copy(), env.counters["interventions"].copy(),
                       env.counters["n_pass"].copy(), env.counters["n_arrive"].copy(), np.array([env.route_progress(0), env.route_progress(1)]),
                       latencies or [[], []])
