"""Observation -> typed entity attributes, arbitration data, fields, and event lines (numpy side of the tokenizer)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from gatemind.config import TokenizerConfig
from gatemind.sim.entities import MODES, STATES
from gatemind.sim.events import EventDetector, EventMemory
from gatemind.sim.observation import Observation
from gatemind.tokenization import fields as F
from gatemind.tokenization.arbitration import arbitration, objective_mask

T_UAV_OWN, T_UAV_OPP, T_GATE, T_BOX_STATIC, T_BOX_MOVING, T_WIND, T_GOAL_OWN, T_GOAL_OPP = range(8)
N_TYPES = 8


@dataclass
class DirectiveLabel:
    objective: np.ndarray
    mode: np.ndarray
    opp_target: np.ndarray


@dataclass
class SceneFeatures:
    attrs: np.ndarray
    attr_mask: np.ndarray
    types: np.ndarray
    ids: np.ndarray
    pinned: np.ndarray
    objective_of: np.ndarray
    eta_own: np.ndarray
    eta_opp: np.ndarray
    mask_own: np.ndarray
    mask_opp: np.ndarray
    values: np.ndarray
    field: np.ndarray
    event_lines: List[Tuple[int, str]]
    delta: np.ndarray
    contest_score: np.ndarray
    status: np.ndarray
    label: Optional[DirectiveLabel] = None
    frame: Optional[np.ndarray] = None

    @property
    def n_entities(self) -> int:
        return self.attrs.shape[0]


@dataclass
class SceneBatch:
    attrs: np.ndarray
    attr_mask: np.ndarray
    types: np.ndarray
    ids: np.ndarray
    pinned: np.ndarray
    entity_mask: np.ndarray
    objective_of: np.ndarray
    eta_own: np.ndarray
    eta_opp: np.ndarray
    mask_own: np.ndarray
    mask_opp: np.ndarray
    values: np.ndarray
    field: np.ndarray
    event_lines: List[List[Tuple[int, str]]]
    label_objective: Optional[np.ndarray] = None
    label_mode: Optional[np.ndarray] = None
    label_opp_target: Optional[np.ndarray] = None
    frames: Optional[np.ndarray] = None

    @property
    def size(self) -> int:
        return self.attrs.shape[0]


def collate(items: Sequence[SceneFeatures]) -> SceneBatch:
    B = len(items)
    E = max(it.n_entities for it in items)
    A = items[0].attrs.shape[1]
    attrs = np.zeros((B, E, A), dtype=np.float32)
    attr_mask = np.zeros((B, E, A), dtype=np.float32)
    types = np.zeros((B, E), dtype=np.int64)
    ids = np.zeros((B, E), dtype=np.int64)
    pinned = np.zeros((B, E), dtype=bool)
    ent_mask = np.zeros((B, E), dtype=bool)
    obj_of = np.full((B, E), -1, dtype=np.int64)
    for b, it in enumerate(items):
        e = it.n_entities
        attrs[b, :e], attr_mask[b, :e], types[b, :e], ids[b, :e] = it.attrs, it.attr_mask, it.types, it.ids
        pinned[b, :e], ent_mask[b, :e], obj_of[b, :e] = it.pinned, True, it.objective_of
    stack = lambda name: np.stack([getattr(it, name) for it in items]).astype(np.float32)
    batch = SceneBatch(attrs, attr_mask, types, ids, pinned, ent_mask, obj_of, stack("eta_own"), stack("eta_opp"), stack("mask_own"), stack("mask_opp"),
                       stack("values"), stack("field"), [it.event_lines for it in items])
    if items[0].label is not None:
        batch.label_objective = np.stack([it.label.objective for it in items]).astype(np.int64)
        batch.label_mode = np.stack([it.label.mode for it in items]).astype(np.int64)
        batch.label_opp_target = np.stack([it.label.opp_target for it in items]).astype(np.int64)
    if items[0].frame is not None:
        batch.frames = np.stack([it.frame for it in items])
    return batch


class SceneEncoder:
    """Converts observations into ``SceneFeatures``; owns the event detector and the per-episode event memory."""

    def __init__(self, cfg: TokenizerConfig):
        self.cfg = cfg
        self.detector = EventDetector(cfg)
        self.memory = EventMemory(cfg)
        self.delta_hat = 0.1

    def reset(self) -> None:
        self.memory.reset()

    def update_latency(self, measured: float, ema: float) -> None:
        self.delta_hat = ema * self.delta_hat + (1.0 - ema) * measured

    def encode(self, obs: Observation, eta: Tuple[np.ndarray, np.ndarray], with_frame: bool = False) -> SceneFeatures:
        cfg = self.cfg
        arena = obs.arena
        K = obs.n_gates
        Q = K + 1
        arb = arbitration(obs, eta[0], eta[1], cfg)
        self.memory.update(self.detector.detect(obs, arb))
        hx, hy, hz = arena.half_extent
        vmax = arena.cfg.v_max
        n_state, n_mode = len(STATES), len(MODES)
        mask_own = objective_mask(obs.own, obs.gate_owner, K)
        mask_opp = objective_mask(obs.opp, obs.gate_owner, K)

        rows: List[np.ndarray] = []
        types: List[int] = []
        ids: List[int] = []
        pinned: List[bool] = []
        obj_of: List[int] = []

        def add(vec: Sequence[float], typ: int, ident: int, pin: bool, obj: int = -1) -> None:
            row = np.zeros(cfg.n_attr, dtype=np.float32)
            row[: len(vec)] = vec
            rows.append(row)
            types.append(typ)
            ids.append(ident)
            pinned.append(pin)
            obj_of.append(obj)

        slot_len: List[int] = []
        for rel, view, eta_m, typ in ((0, obs.own, eta[0], T_UAV_OWN), (1, obs.opp, eta[1], T_UAV_OPP)):
            for i in range(view.n):
                gate_eta = np.where(np.isfinite(np.where(objective_mask(view, obs.gate_owner, K)[i, :K] > 0, eta_m[i, :K], np.inf)),
                                    eta_m[i, :K], np.inf).min()
                vec = [view.pos[i, 0] / hx, view.pos[i, 1] / hy, view.pos[i, 2] / hz, *(view.vel[i] / vmax), np.linalg.norm(view.vel[i]) / vmax,
                       view.state[i] / (n_state - 1), view.risk[i], min(eta_m[i, K], 60.0) / 30.0, min(gate_eta, 60.0) / 30.0,
                       view.target[i] / (Q - 1), (view.mode[i] / (n_mode - 1)) if rel == 0 else 0.0, float(view.arrived[i]),
                       view.passed[i].sum() / K, np.clip(view.solid_clearance[i] / 5.0, -1.0, 1.0)]
                add(vec, typ, i, pin=(rel == 0))
                slot_len.append(16 if rel == 0 else 15)

        n_own, n_opp = obs.own.n, obs.opp.n
        for k, g in enumerate(arena.gates):
            owner = 0.0 if obs.gate_owner[k] == -1 else (1.0 if obs.gate_owner[k] == 0 else -1.0)
            rem_own = float(((~obs.own.passed[:, k]) & (obs.gate_owner[k] == -1)).sum()) / n_own
            rem_opp = float(((~obs.opp.passed[:, k]) & (obs.gate_owner[k] == -1)).sum()) / n_opp
            vec = [g.center[0] / hx, g.center[1] / hy, g.center[2] / hz, g.normal[0], g.normal[1], g.radius, owner, np.clip(arb.delta[k] / 10.0, -3.0, 3.0),
                   arb.score[k], min(arb.eta_own[k], 60.0) / 30.0, min(arb.eta_opp[k], 60.0) / 30.0, arb.status[k] / 3.0, rem_own, rem_opp,
                   float(obs.own.passed[:, k].any()), arena.cfg.lambda_gate / arena.cfg.lambda_arrive]
            contested = bool(arb.live[k]) and arb.status[k] == 0
            add(vec, T_GATE, k, pin=cfg.pin_objectives or contested, obj=k)
            slot_len.append(16)

        for k, b in enumerate(arena.boxes):
            c, yaw = obs.box_centers[k], obs.box_yaws[k]
            vec = [c[0] / hx, c[1] / hy, b.half[0] / 2.0, b.half[1] / 2.0, np.sin(yaw), np.cos(yaw), b.z_top / hz, obs.box_vels[k][0] / 2.0,
                   obs.box_vels[k][1] / 2.0, obs.box_rates[k], float(b.moving)]
            add(vec, T_BOX_MOVING if b.moving else T_BOX_STATIC, k, pin=False)
            slot_len.append(11)

        for w in arena.winds:
            vec = [w.center[0] / hx, w.center[1] / hy, w.radii[0] / 4.0, w.radii[1] / 4.0, np.sin(w.yaw), np.cos(w.yaw), w.wind[0] / 3.0, w.wind[1] / 3.0,
                   w.gust_amp]
            add(vec, T_WIND, w.index, pin=False)
            slot_len.append(9)

        add([*(arena.goals[obs.team] / np.array([hx, hy, hz])), 1.0, obs.own.arrived.mean(), 1.0], T_GOAL_OWN, 0, pin=cfg.pin_objectives, obj=K)
        slot_len.append(6)
        add([*(arena.goals[1 - obs.team] / np.array([hx, hy, hz])), 0.0, obs.opp.arrived.mean(), 1.0], T_GOAL_OPP, 0, pin=False)
        slot_len.append(6)

        attrs = np.stack(rows)
        attr_mask = np.zeros_like(attrs)
        for r, ln in enumerate(slot_len):
            attr_mask[r, :ln] = 1.0
        feat = SceneFeatures(
            attrs=np.clip(attrs, -4.0, 4.0), attr_mask=attr_mask, types=np.array(types, dtype=np.int64), ids=np.array(ids, dtype=np.int64),
            pinned=np.array(pinned, dtype=bool), objective_of=np.array(obj_of, dtype=np.int64), eta_own=np.minimum(eta[0], 60.0).astype(np.float32),
            eta_opp=np.minimum(eta[1], 60.0).astype(np.float32), mask_own=mask_own.astype(np.float32), mask_opp=mask_opp.astype(np.float32),
            values=arena.objective_values().astype(np.float32), field=F.rasterize(obs, cfg, self.delta_hat),
            event_lines=self.memory.lines(obs.t), delta=arb.delta.astype(np.float32), contest_score=arb.score.astype(np.float32), status=arb.status)
        if with_frame:
            from gatemind.tokenization.frames import render_frame

            feat.frame = render_frame(obs)
        return feat
