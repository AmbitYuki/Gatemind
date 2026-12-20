"""Two-team quadrotor gate-contest environment with latency-aware directive interface and branchable snapshots."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from gatemind.config import ArenaConfig, ExecutorConfig
from gatemind.control.cbf import build_constraints
from gatemind.control.executor import Executor
from gatemind.control.qp import project_halfspaces
from gatemind.sim.dynamics import step_point_mass
from gatemind.sim.entities import Arena, MODE_INDEX, STATE_INDEX, generate_arena
from gatemind.sim.eta import EtaModel
from gatemind.sim.observation import Directive, Observation, TeamView
from gatemind.utils.seeding import derive_seed


@dataclass
class GuidanceCache:
    box_sdf: np.ndarray
    box_grad: np.ndarray


@dataclass
class EnvSnapshot:
    t: float
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    passed: np.ndarray
    arrived: np.ndarray
    gate_owner: np.ndarray
    scores: np.ndarray
    counters: Dict[str, np.ndarray]
    directives: List[Directive]
    pending: List[List[Tuple[float, Directive]]]
    eff_objective: np.ndarray
    state: np.ndarray
    executor: dict
    contact_pairs: set
    contact_solid: np.ndarray
    rng_state: dict
    arena_seed: int
    clearance: np.ndarray
    last_flag: np.ndarray
    stall: np.ndarray
    guidance: Optional[GuidanceCache]


class GateContestEnv:
    def __init__(self, arena_cfg: ArenaConfig, exec_cfg: Optional[ExecutorConfig] = None):
        self.cfg = arena_cfg
        self.exec_cfg = exec_cfg or ExecutorConfig()
        self.n = arena_cfg.team_size
        self.team_of = np.repeat(np.arange(2), self.n)
        self.arena: Arena
        self.t = 0.0

    def reset(self, seed: int, noise_seed: Optional[int] = None) -> None:
        self.arena = generate_arena(self.cfg, seed)
        self.arena_seed = seed
        self.executor = Executor(self.arena, self.exec_cfg)
        self.eta_model = EtaModel(self.arena, approach_dist=self.exec_cfg.approach_dist)
        n = self.n
        K = len(self.arena.gates)
        self.t = 0.0
        self.pos = self.arena.starts.reshape(2 * n, 3).copy()
        self.vel = np.zeros((2 * n, 3))
        self.acc = np.zeros((2 * n, 3))
        self.passed = np.zeros((2, n, K), dtype=bool)
        self.arrived = np.zeros((2, n), dtype=bool)
        self.gate_owner = np.full(K, -1, dtype=np.int64)
        self.scores = np.zeros(2)
        self.counters = {"collisions": np.zeros(2), "interventions": np.zeros(2), "n_pass": np.zeros(2), "n_arrive": np.zeros(2)}
        hold = Directive(np.full(n, K, dtype=np.int64), np.full(n, MODE_INDEX["hold"], dtype=np.int64))
        self.directives = [hold.copy(), hold.copy()]
        self.pending: List[List[Tuple[float, Directive]]] = [[], []]
        self.eff_objective = np.full((2, n), K, dtype=np.int64)
        self.state = np.full((2, n), STATE_INDEX["hold"], dtype=np.int64)
        self.contact_pairs: set = set()
        self.contact_solid = np.zeros(2 * n, dtype=bool)
        self.last_flag = np.full(2 * n, -1e9)
        self.stall = np.zeros(2 * n)
        self._cs = None
        self.rng = np.random.default_rng(derive_seed("noise", seed) if noise_seed is None else noise_seed)
        self.start_goal_dist = np.linalg.norm(self.arena.starts - self.arena.goals[:, None, :], axis=2)
        self.clearance = np.full(2 * n, 10.0)
        self._refresh_clearance()

    @property
    def done(self) -> bool:
        if self.t >= self.cfg.match_length - 1e-9:
            return True
        return bool(np.all(self.gate_owner != -1) and np.all(self.arrived))

    def submit(self, team: int, directive: Directive, delay: float = 0.0) -> None:
        self.pending[team].append((self.t + max(delay, 0.0), directive.copy()))
        self.pending[team].sort(key=lambda item: item[0])

    def advance(self, duration: float) -> None:
        end = self.t + duration
        while self.t < end - 1e-9 and not self.done:
            self._step()

    def _apply_pending(self) -> None:
        for team in range(2):
            while self.pending[team] and self.pending[team][0][0] <= self.t + 1e-9:
                _, d = self.pending[team].pop(0)
                self.directives[team] = d

    def _plan(self) -> np.ndarray:
        n = self.n
        a_nom = np.zeros((2 * n, 3))
        leaders = self._gate_leaders()
        for team in range(2):
            sl = slice(team * n, (team + 1) * n)
            foe = self.pos[(1 - team) * n:(2 - team) * n]
            directive = self._with_give_way(team, self.directives[team], leaders)
            out = self.executor.plan(team, self.pos[sl], self.vel[sl], directive, self.passed[team], self.arrived[team], self.gate_owner, foe,
                                     self._cs.box_sdf[sl] if self._cs is not None else None, self._cs.box_grad[sl] if self._cs is not None else None)
            a_nom[sl] = out.a_nom
            self.eff_objective[team] = out.effective_objective
            self.state[team] = out.state
        return a_nom

    def _step(self) -> None:
        cfg, n = self.cfg, self.n
        self._apply_pending()
        a_nom = self._plan()
        self._update_stall()
        cs = build_constraints(self.arena, self.exec_cfg, self.t, self.pos, self.vel, self.acc, self.team_of, self._priority())
        a_safe, _ = project_halfspaces(a_nom, cs.G, cs.h, cs.valid, self.exec_cfg.qp_sweeps, self.exec_cfg.qp_dual_cap)
        self.clearance = cs.clearance
        self._cs = GuidanceCache(cs.box_sdf, cs.box_grad)
        shift = np.linalg.norm(a_safe - a_nom, axis=1)
        flagged = shift > self.exec_cfg.intervention_threshold * cfg.a_max
        flat_arrived = self.arrived.reshape(-1)
        flagged &= ~flat_arrived
        rising = flagged & (self.t - self.last_flag >= self.exec_cfg.intervention_debounce)
        self.last_flag = np.where(flagged, self.t, self.last_flag)
        for team in range(2):
            self.counters["interventions"][team] += rising[team * n:(team + 1) * n].sum()
            st = self.state[team]
            mask = flagged[team * n:(team + 1) * n] & (st != STATE_INDEX["hold"])
            st[mask] = STATE_INDEX["avoid"]
        wind = self.arena.wind_at(self.pos[:, :2], self.t)
        noise = self.rng.normal(0.0, cfg.accel_noise, size=self.pos.shape)
        prev = self.pos.copy()
        self.pos, self.vel, self.acc = step_point_mass(self.pos, self.vel, a_safe, wind, cfg.dt, cfg.v_max, cfg.a_max, cfg.drag, noise,
                                                       self.arena.half_extent)
        self.t += cfg.dt
        self._detect_passes(prev)
        self._detect_arrivals()
        self._detect_contacts()

    def _update_stall(self) -> None:
        n = self.n
        speed = np.linalg.norm(self.vel, axis=1)
        for j in range(2 * n):
            team, i = divmod(j, n)
            q = int(self.eff_objective[team, i])
            dist = float(np.linalg.norm(self.pos[j] - self.arena.objective_position(team, q)))
            moving_intent = self.directives[team].mode[i] in (MODE_INDEX["advance"], MODE_INDEX["detour"]) and not self.arrived[team, i]
            if moving_intent and speed[j] < 0.45 and dist > 2.0:
                self.stall[j] += self.cfg.dt
            else:
                self.stall[j] = 0.0
            if self.stall[j] > 3.0:
                self.executor.flip_slide(team, i, steps=int(5.0 / self.cfg.dt))
                self.stall[j] = 0.0

    def _gate_leaders(self) -> Dict[int, int]:
        """For every gate, the vehicle (flat index) holding the ring: nearest to the gate among those routed to it within 5 m."""
        n, K = self.n, len(self.arena.gates)
        best: Dict[int, Tuple[float, int]] = {}
        for j in range(2 * n):
            team, i = divmod(j, n)
            q = int(self.eff_objective[team, i])
            if q >= K or self.arrived[team, i] or self.passed[team, i, q] or self.directives[team].mode[i] == MODE_INDEX["hold"]:
                continue
            d = float(np.linalg.norm(self.pos[j] - self.arena.gates[q].center))
            if d <= 5.0 and (q not in best or (d, j) < best[q]):
                best[q] = (d, j)
        return {q: j for q, (_, j) in best.items()}

    def _with_give_way(self, team: int, directive: Directive, leaders: Dict[int, int]) -> Directive:
        n, K = self.n, len(self.arena.gates)
        mode = directive.mode.copy()
        for i in range(n):
            q = int(self.eff_objective[team, i])
            if q < K and q in leaders and leaders[q] != team * n + i and mode[i] == MODE_INDEX["advance"]:
                d = float(np.linalg.norm(self.pos[team * n + i] - self.arena.gates[q].center))
                if d <= 5.0:
                    mode[i] = MODE_INDEX["yield"]
        if np.array_equal(mode, directive.mode):
            return directive
        return Directive(directive.objective, mode, directive.points)

    def _priority(self) -> np.ndarray:
        """Right of way goes to the vehicle closest to its current objective; arrived vehicles yield to everyone."""
        n = self.n
        prio = np.zeros(2 * n)
        for team in range(2):
            for i in range(n):
                j = team * n + i
                if self.arrived[team, i]:
                    prio[j] = -1e3
                else:
                    prio[j] = -float(np.linalg.norm(self.pos[j] - self.arena.objective_position(team, int(self.eff_objective[team, i]))))
        return prio

    def _detect_passes(self, prev: np.ndarray) -> None:
        n = self.n
        for k, g in enumerate(self.arena.gates):
            s0 = (prev - g.center) @ g.normal
            s1 = (self.pos - g.center) @ g.normal
            crossing = (s0 * s1 < 0) | ((s1 == 0) & (s0 != 0))
            if not crossing.any():
                continue
            for idx in np.nonzero(crossing)[0]:
                team, i = divmod(int(idx), n)
                if self.passed[team, i, k]:
                    continue
                w = s0[idx] / (s0[idx] - s1[idx])
                q = prev[idx] + w * (self.pos[idx] - prev[idx])
                if np.linalg.norm(q - g.center) <= g.radius:
                    self.passed[team, i, k] = True
                    if self.gate_owner[k] == -1:
                        self.gate_owner[k] = team
                        self.scores[team] += self.cfg.lambda_gate
                        self.counters["n_pass"][team] += 1

    def _detect_arrivals(self) -> None:
        n = self.n
        for team in range(2):
            goal = self.arena.goals[team]
            d_xy = np.linalg.norm(self.pos[team * n:(team + 1) * n, :2] - goal[:2], axis=1)
            dz = np.abs(self.pos[team * n:(team + 1) * n, 2] - goal[2])
            new = (d_xy <= self.cfg.arrive_radius) & (dz <= 1.2) & ~self.arrived[team]
            if new.any():
                self.arrived[team] |= new
                self.scores[team] += self.cfg.lambda_arrive * new.sum()
                self.counters["n_arrive"][team] += new.sum()

    def _detect_contacts(self) -> None:
        r = self.cfg.uav_radius
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        now = {(i, j) for i in range(len(self.pos)) for j in range(i + 1, len(self.pos)) if dist[i, j] < 2 * r}
        for i, j in now - self.contact_pairs:
            self.counters["collisions"][self.team_of[i]] += 1
            self.counters["collisions"][self.team_of[j]] += 1
        self.contact_pairs = now
        solid = self.clearance_solid() < 0.0
        rising = solid & ~self.contact_solid
        for i in np.nonzero(rising)[0]:
            self.counters["collisions"][self.team_of[i]] += 1
        self.contact_solid = solid

    def clearance_solid(self) -> np.ndarray:
        from gatemind.utils.geometry import box_sdf

        centers, yaws, _, _ = self.arena.box_poses(self.t)
        out = np.full(len(self.pos), np.inf)
        for k, b in enumerate(self.arena.boxes):
            sdf, _ = box_sdf(self.pos, centers[k], b.half, yaws[k], b.z_top)
            out = np.minimum(out, sdf - self.cfg.uav_radius)
        return out

    def _refresh_clearance(self) -> None:
        cs = build_constraints(self.arena, self.exec_cfg, self.t, self.pos, self.vel, self.acc, self.team_of, self._priority())
        self.clearance = cs.clearance
        self._cs = GuidanceCache(cs.box_sdf, cs.box_grad)
        self._solid_clearance = cs.solid_clearance

    def observe(self, team: int) -> Observation:
        n = self.n
        cs = build_constraints(self.arena, self.exec_cfg, self.t, self.pos, self.vel, self.acc, self.team_of)
        risk = np.clip(1.0 - cs.clearance / 2.6, 0.08, 1.0)

        K = len(self.arena.gates)

        def view(t_: int) -> TeamView:
            sl = slice(t_ * n, (t_ + 1) * n)
            target = self.eff_objective[t_].copy()
            for i in range(n):
                q = int(target[i])
                if q < K and (self.passed[t_, i, q] or self.gate_owner[q] != -1):
                    target[i] = K
            return TeamView(self.pos[sl].copy(), self.vel[sl].copy(), self.acc[sl].copy(), self.state[t_].copy(), target,
                            self.directives[t_].mode.copy(), self.passed[t_].copy(), self.arrived[t_].copy(), risk[sl].copy(),
                            cs.solid_clearance[sl].copy())

        owner = np.where(self.gate_owner == -1, -1, np.where(self.gate_owner == team, 0, 1))
        centers, yaws, vels, rates = self.arena.box_poses(self.t)
        return Observation(self.t, team, self.arena, view(team), view(1 - team), owner, np.array([self.scores[team], self.scores[1 - team]]),
                           centers, yaws, vels, rates, self.counters["interventions"].copy())

    def eta(self, obs: Observation) -> Tuple[np.ndarray, np.ndarray]:
        e_own = self.eta_model.matrix(obs.own.pos, obs.own.vel, obs.team, obs.t)
        e_opp = self.eta_model.matrix(obs.opp.pos, obs.opp.vel, 1 - obs.team, obs.t)
        return e_own, e_opp

    def route_progress(self, team: int) -> float:
        n = self.n
        d = np.linalg.norm(self.pos[team * n:(team + 1) * n] - self.arena.goals[team], axis=1)
        return float(np.mean(np.clip(1.0 - d / self.start_goal_dist[team], 0.0, 1.0)))

    def winner(self) -> int:
        """Returns 0 or 1 for the winning team and -1 for a tie."""
        if abs(self.scores[0] - self.scores[1]) < 1e-9:
            return -1
        return int(self.scores[1] > self.scores[0])

    def snapshot(self) -> EnvSnapshot:
        return EnvSnapshot(
            self.t, self.pos.copy(), self.vel.copy(), self.acc.copy(), self.passed.copy(), self.arrived.copy(), self.gate_owner.copy(), self.scores.copy(),
            {k: v.copy() for k, v in self.counters.items()}, [d.copy() for d in self.directives],
            [[(t, d.copy()) for t, d in q] for q in self.pending], self.eff_objective.copy(), self.state.copy(), self.executor.state_dict(),
            set(self.contact_pairs), self.contact_solid.copy(), copy.deepcopy(self.rng.bit_generator.state), self.arena_seed, self.clearance.copy(),
            self.last_flag.copy(), self.stall.copy(),
            None if self._cs is None else GuidanceCache(self._cs.box_sdf.copy(), self._cs.box_grad.copy()))

    def restore(self, snap: EnvSnapshot, noise_seed: Optional[int] = None) -> None:
        if not hasattr(self, "arena") or self.arena_seed != snap.arena_seed:
            self.reset(snap.arena_seed)
        self.t = snap.t
        self.pos, self.vel, self.acc = snap.pos.copy(), snap.vel.copy(), snap.acc.copy()
        self.passed, self.arrived = snap.passed.copy(), snap.arrived.copy()
        self.gate_owner, self.scores = snap.gate_owner.copy(), snap.scores.copy()
        self.counters = {k: v.copy() for k, v in snap.counters.items()}
        self.directives = [d.copy() for d in snap.directives]
        self.pending = [[(t, d.copy()) for t, d in q] for q in snap.pending]
        self.eff_objective, self.state = snap.eff_objective.copy(), snap.state.copy()
        self.executor.load_state_dict(snap.executor)
        self.contact_pairs = set(snap.contact_pairs)
        self.contact_solid = snap.contact_solid.copy()
        self.clearance = snap.clearance.copy()
        self.last_flag = snap.last_flag.copy()
        self.stall = snap.stall.copy()
        self._cs = None if snap.guidance is None else GuidanceCache(snap.guidance.box_sdf.copy(), snap.guidance.box_grad.copy())
        if noise_seed is None:
            self.rng.bit_generator.state = copy.deepcopy(snap.rng_state)
        else:
            self.rng = np.random.default_rng(noise_seed)
