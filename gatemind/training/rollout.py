"""Branched counterfactual rollouts from environment snapshots with common random numbers."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

from gatemind.config import ArenaConfig, ExecutorConfig, Stage2Config, TimingConfig
from gatemind.scripted.base import Policy
from gatemind.scripted.registry import build_scripted
from gatemind.sim.env import EnvSnapshot, GateContestEnv
from gatemind.sim.observation import Directive


@dataclass
class BranchJob:
    snapshot: EnvSnapshot
    ego_team: int
    directive: Directive
    opponent: Any
    noise_seed: int


@dataclass
class BranchContext:
    arena: ArenaConfig
    executor: ExecutorConfig
    timing: TimingConfig
    stage2: Stage2Config
    ego_latency: float


def branch_return(env: GateContestEnv, job: BranchJob, ctx: BranchContext) -> float:
    """Return of the ego team over the horizon: score differential + beta_p * progress differential - beta_s * filter interventions."""
    ego, opp = job.ego_team, 1 - job.ego_team
    env.restore(job.snapshot, noise_seed=job.noise_seed)
    s0 = env.scores.copy()
    prog0 = env.route_progress(ego) - env.route_progress(opp)
    i0 = env.counters["interventions"][ego]
    rival: Policy = build_scripted(job.opponent) if isinstance(job.opponent, str) else job.opponent
    rival.reset(opp, job.noise_seed)
    follow: Optional[Policy] = None
    if ctx.stage2.continuation != "hold":
        follow = build_scripted("eta_hungarian")
        follow.reset(ego, job.noise_seed + 1)
    env.submit(ego, job.directive, ctx.ego_latency)
    t_end = job.snapshot.t + ctx.stage2.horizon
    first = True
    while not env.done and env.t < t_end - 1e-9:
        o_obs = env.observe(opp)
        env.submit(opp, rival.act(o_obs, env.eta(o_obs)), rival.decision_latency(o_obs))
        if follow is not None and not first:
            e_obs = env.observe(ego)
            env.submit(ego, follow.act(e_obs, env.eta(e_obs)), follow.decision_latency(e_obs))
        first = False
        env.advance(ctx.timing.t_c)
    d_score = (env.scores[ego] - env.scores[opp]) - (s0[ego] - s0[opp])
    d_prog = (env.route_progress(ego) - env.route_progress(opp)) - prog0
    d_sf = env.counters["interventions"][ego] - i0
    return float(d_score + ctx.stage2.beta_progress * d_prog - ctx.stage2.beta_safety * d_sf)


_WORKER: Dict[str, Any] = {}


def _init_worker(ctx: BranchContext) -> None:
    _WORKER["ctx"] = ctx
    _WORKER["env"] = GateContestEnv(ctx.arena, ctx.executor)


def _run_job(job: BranchJob) -> float:
    return branch_return(_WORKER["env"], job, _WORKER["ctx"])


class BranchEvaluator:
    """Evaluates branch jobs in-process, or across worker processes when every opponent is a scripted name."""

    def __init__(self, ctx: BranchContext, workers: int = 1):
        self.ctx = ctx
        self.workers = workers
        self.env = GateContestEnv(ctx.arena, ctx.executor)
        self._pool: Optional[ProcessPoolExecutor] = None

    def evaluate(self, jobs: Sequence[BranchJob]) -> np.ndarray:
        if self.workers > 1 and all(isinstance(j.opponent, str) for j in jobs):
            if self._pool is None:
                self._pool = ProcessPoolExecutor(max_workers=self.workers, initializer=_init_worker, initargs=(self.ctx,))
            return np.array(list(self._pool.map(_run_job, jobs, chunksize=max(len(jobs) // (4 * self.workers), 1))))
        return np.array([branch_return(self.env, j, self.ctx) for j in jobs])

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
