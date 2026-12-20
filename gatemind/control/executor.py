"""High-rate executor: spline-style gate tracking with mode-dependent speed scaling and lateral offsets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from gatemind.config import ExecutorConfig
from gatemind.sim.entities import Arena, MODE_INDEX, STATE_INDEX
from gatemind.sim.observation import Directive

M_ADVANCE, M_YIELD, M_DETOUR, M_HOLD = (MODE_INDEX[m] for m in ("advance", "yield", "detour", "hold"))


@dataclass
class PlanOutput:
    target: np.ndarray
    speed_cap: np.ndarray
    effective_objective: np.ndarray
    state: np.ndarray
    a_nom: np.ndarray


class Executor:
    def __init__(self, arena: Arena, cfg: ExecutorConfig):
        self.arena = arena
        self.cfg = cfg
        self.scale = np.asarray(cfg.speed_scale)
        self.gate_side = np.zeros((2, arena.cfg.team_size))
        self.detour_sign = np.zeros((2, arena.cfg.team_size))
        self.slide_sign = np.zeros((2, arena.cfg.team_size))
        self.slide_lock = np.zeros((2, arena.cfg.team_size), dtype=np.int64)

    def reset(self) -> None:
        self.gate_side[:] = 0.0
        self.detour_sign[:] = 0.0
        self.slide_sign[:] = 0.0
        self.slide_lock[:] = 0

    def flip_slide(self, team: int, i: int, steps: int) -> None:
        self.slide_sign[team, i] = -self.slide_sign[team, i] if self.slide_sign[team, i] != 0.0 else 1.0
        self.slide_lock[team, i] = steps

    def state_dict(self) -> dict:
        return {"gate_side": self.gate_side.copy(), "detour_sign": self.detour_sign.copy(), "slide_sign": self.slide_sign.copy(), "slide_lock": self.slide_lock.copy()}

    def load_state_dict(self, state: dict) -> None:
        self.gate_side[:] = state["gate_side"]
        self.detour_sign[:] = state["detour_sign"]
        self.slide_sign[:] = state["slide_sign"]
        self.slide_lock[:] = state["slide_lock"]

    def plan(self, team: int, pos: np.ndarray, vel: np.ndarray, directive: Directive, passed: np.ndarray, arrived: np.ndarray,
             gate_owner: np.ndarray, foe_pos: np.ndarray, box_sdf: Optional[np.ndarray] = None,
             box_grad: Optional[np.ndarray] = None) -> PlanOutput:
        arena = self.arena
        K = len(arena.gates)
        n = pos.shape[0]
        target = np.zeros((n, 3))
        cap = np.zeros(n)
        eff = np.zeros(n, dtype=np.int64)
        state = np.zeros(n, dtype=np.int64)
        a_nom = np.zeros((n, 3))
        v_max = arena.cfg.v_max
        for i in range(n):
            q = int(directive.objective[i])
            mode = int(directive.mode[i])
            override = directive.points is not None and np.all(np.isfinite(directive.points[i]))
            if q < K and (passed[i, q] or gate_owner[q] != -1):
                q = K
            eff[i] = q
            if arrived[i]:
                target[i] = pos[i]
                cap[i] = 0.0
                state[i] = STATE_INDEX["arrived"]
                a_nom[i] = -self.cfg.kd * vel[i]
                continue
            if override:
                target[i] = directive.points[i]
                state[i] = STATE_INDEX[("advance", "yield", "detour", "hold")[mode]]
            elif q == K:
                target[i] = arena.goals[team]
                state[i] = STATE_INDEX["advance"] if mode != M_HOLD else STATE_INDEX["hold"]
                if mode == M_HOLD:
                    target[i] = pos[i]
            else:
                target[i], state[i] = self._gate_target(team, i, arena.gates[q], pos[i], mode, foe_pos)
            cap[i] = self.scale[mode] * v_max if mode != M_HOLD else 0.0
            if mode == M_YIELD:
                cap[i] = max(cap[i], 0.4 * v_max)
            to = target[i] - pos[i]
            dist = np.linalg.norm(to)
            v_des = self.cfg.kp * to
            speed = np.linalg.norm(v_des)
            limit = cap[i] if mode != M_HOLD else 0.0
            if speed > limit:
                v_des = v_des * (limit / max(speed, 1e-9))
            if mode == M_YIELD and dist < 0.3:
                v_des[:] = 0.0
            elif box_sdf is not None and mode != M_HOLD and not (q < K and np.linalg.norm(pos[i] - arena.gates[q].center) < 2.0):
                v_des = self._guide(team, i, v_des, box_sdf[i], box_grad[i])
            a_nom[i] = self.cfg.kd * (v_des - vel[i])
        return PlanOutput(target, cap, eff, state, a_nom)

    def _guide(self, team: int, i: int, v_des: np.ndarray, sdf: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """Bends the desired velocity tangentially around the nearest obstacle so CBF filtering does not trap the vehicle."""
        speed = float(np.linalg.norm(v_des))
        if self.slide_lock[team, i] > 0:
            self.slide_lock[team, i] -= 1
        if speed < 1e-6 or not np.isfinite(sdf).any():
            if self.slide_lock[team, i] == 0:
                self.slide_sign[team, i] = 0.0
            return v_des
        j = int(np.argmin(sdf))
        clearance = sdf[j] - self.arena.cfg.uav_radius
        reach = 2.2
        if clearance >= reach:
            if self.slide_lock[team, i] == 0:
                self.slide_sign[team, i] = 0.0
            return v_des
        g = grad[j]
        vd = v_des / speed
        toward = float(np.dot(vd, g))
        if toward >= 0.2:
            return v_des
        w = float(np.clip((reach - clearance) / (reach - 0.5), 0.0, 1.0))
        tangent = vd - toward * g
        t_norm = np.linalg.norm(tangent)
        side = np.cross(g, np.array([0.0, 0.0, 1.0]))
        if t_norm < 0.25 or self.slide_lock[team, i] > 0:
            if self.slide_sign[team, i] == 0.0:
                self.slide_sign[team, i] = 1.0 if (i + team) % 2 == 0 else -1.0
            tangent = self.slide_sign[team, i] * side
        else:
            tangent = tangent / t_norm
            self.slide_sign[team, i] = 1.0 if np.dot(tangent, side) >= 0 else -1.0
        blend = (1.0 - w) * vd + w * (tangent + 0.35 * g)
        return speed * blend / max(np.linalg.norm(blend), 1e-9)

    def _gate_target(self, team: int, i: int, gate, p: np.ndarray, mode: int, foe_pos: np.ndarray) -> Tuple[np.ndarray, int]:
        cfg = self.cfg
        rel = p - gate.center
        side = np.sign(np.dot(rel, gate.normal))
        if self.gate_side[team, i] == 0.0 or (side != 0.0 and side != self.gate_side[team, i] and abs(np.dot(rel, gate.normal)) > 0.25):
            self.gate_side[team, i] = side if side != 0 else 1.0
        side = self.gate_side[team, i]
        n = gate.normal
        approach = gate.center + side * n * cfg.approach_dist
        exit_pt = gate.center - side * n * cfg.exit_dist
        s_along = np.dot(rel, n) * side
        radial = np.linalg.norm(rel - np.dot(rel, n) * n)
        near_gate = np.linalg.norm(rel) < 1.5
        state = STATE_INDEX["transit"] if near_gate else STATE_INDEX["advance"]
        if mode == M_YIELD:
            return gate.center + side * n * cfg.standoff_dist, STATE_INDEX["yield"]
        if mode == M_DETOUR:
            lateral = np.array([-n[1], n[0], 0.0])
            if self.detour_sign[team, i] == 0.0:
                if foe_pos.shape[0] > 0:
                    d = foe_pos - gate.center
                    self.detour_sign[team, i] = -np.sign(np.mean(d @ lateral)) or 1.0
                else:
                    self.detour_sign[team, i] = 1.0
            approach = approach + self.detour_sign[team, i] * lateral * cfg.detour_offset
            state = STATE_INDEX["detour"]
        else:
            self.detour_sign[team, i] = 0.0
        aligned = s_along >= -0.2 and radial <= max(0.35 * gate.radius, 0.25) + 0.12 * max(s_along, 0.0) and s_along <= cfg.approach_dist + 0.8
        if mode == M_DETOUR and not aligned and np.linalg.norm(p - approach) > 0.6:
            return approach, state
        if aligned or near_gate:
            return exit_pt, state
        return approach, state
