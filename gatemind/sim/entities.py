"""Static and kinematic scene entities of the gate-contest arena."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from gatemind.config import ArenaConfig
from gatemind.utils.geometry import ellipse_value
from gatemind.utils.seeding import make_rng

MODES: Tuple[str, ...] = ("advance", "yield", "detour", "hold")
MODE_INDEX = {m: i for i, m in enumerate(MODES)}
STATES: Tuple[str, ...] = ("advance", "transit", "yield", "detour", "avoid", "arrived", "hold")
STATE_INDEX = {s: i for i, s in enumerate(STATES)}


@dataclass(frozen=True)
class Gate:
    index: int
    center: np.ndarray
    normal: np.ndarray
    radius: float


@dataclass(frozen=True)
class Box:
    index: int
    center: np.ndarray
    half: np.ndarray
    yaw: float
    z_top: float
    kind: str = "static"
    slide_dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    slide_amp: float = 0.0
    slide_speed: float = 0.0
    slide_phase: float = 0.0
    omega: float = 0.0

    @property
    def moving(self) -> bool:
        return self.kind != "static"

    def pose(self, t: float) -> Tuple[np.ndarray, float, np.ndarray, float]:
        """Returns (center_xy, yaw, velocity_xy, yaw_rate) at time ``t``."""
        if self.kind == "slide":
            w = self.slide_speed / max(self.slide_amp, 1e-6)
            phase = w * t + self.slide_phase
            center = self.center + self.slide_dir * self.slide_amp * np.sin(phase)
            vel = self.slide_dir * self.slide_amp * w * np.cos(phase)
            return center, self.yaw, vel, 0.0
        if self.kind == "rotate":
            return self.center, self.yaw + self.omega * t, np.zeros(2), self.omega
        return self.center, self.yaw, np.zeros(2), 0.0

    def footprint_radius(self) -> float:
        return float(np.linalg.norm(self.half))


@dataclass(frozen=True)
class WindZone:
    index: int
    center: np.ndarray
    radii: np.ndarray
    yaw: float
    wind: np.ndarray
    gust_amp: float = 0.3
    gust_period: float = 6.0
    gust_phase: float = 0.0

    def wind_at(self, points_xy: np.ndarray, t: float) -> np.ndarray:
        inside = ellipse_value(points_xy, self.center, self.radii, self.yaw) <= 1.0
        scale = 1.0 + self.gust_amp * np.sin(2.0 * np.pi * t / self.gust_period + self.gust_phase)
        return inside[..., None] * (self.wind * scale)

    def contains(self, points_xy: np.ndarray) -> np.ndarray:
        return ellipse_value(points_xy, self.center, self.radii, self.yaw) <= 1.0


@dataclass
class Arena:
    cfg: ArenaConfig
    gates: List[Gate]
    boxes: List[Box]
    winds: List[WindZone]
    goals: np.ndarray
    starts: np.ndarray
    seed: int

    @property
    def n_objectives(self) -> int:
        return len(self.gates) + 1

    @property
    def half_extent(self) -> np.ndarray:
        return np.array([self.cfg.size[0] / 2.0, self.cfg.size[1] / 2.0, self.cfg.size[2]])

    def objective_position(self, team: int, q: int) -> np.ndarray:
        if q < len(self.gates):
            return self.gates[q].center
        return self.goals[team]

    def objective_values(self) -> np.ndarray:
        v = np.full(self.n_objectives, self.cfg.lambda_gate)
        v[-1] = self.cfg.lambda_arrive
        return v

    def box_poses(self, t: float):
        centers = np.zeros((len(self.boxes), 2))
        yaws = np.zeros(len(self.boxes))
        vels = np.zeros((len(self.boxes), 2))
        rates = np.zeros(len(self.boxes))
        for i, b in enumerate(self.boxes):
            centers[i], yaws[i], vels[i], rates[i] = b.pose(t)
        return centers, yaws, vels, rates

    def wind_at(self, points_xy: np.ndarray, t: float) -> np.ndarray:
        out = np.zeros_like(points_xy)
        for w in self.winds:
            out += w.wind_at(points_xy, t)
        return out


def _far_enough(p: np.ndarray, others: List[np.ndarray], dist: float) -> bool:
    return all(np.linalg.norm(p - q) >= dist for q in others)


def _mirror_xy(v: np.ndarray) -> np.ndarray:
    return np.array([-v[0], v[1]], dtype=float)


def _mirror_gate(g: Gate, index: int) -> Gate:
    c = np.array([-g.center[0], g.center[1], g.center[2]])
    n = np.array([-g.normal[0], g.normal[1], g.normal[2]])
    return Gate(index, c, n, g.radius)


def _mirror_box(b: Box, index: int) -> Box:
    return Box(index, _mirror_xy(b.center), b.half.copy(), float(np.pi - b.yaw), b.z_top, b.kind, _mirror_xy(b.slide_dir),
               b.slide_amp, b.slide_speed, b.slide_phase, -b.omega)


def _mirror_wind(w: WindZone, index: int) -> WindZone:
    return WindZone(index, _mirror_xy(w.center), w.radii.copy(), float(np.pi - w.yaw), _mirror_xy(w.wind), w.gust_amp, w.gust_period, w.gust_phase)


def _axis_aligned_normal(rng: np.random.Generator) -> np.ndarray:
    return np.array([1.0, 0.0, 0.0]) if rng.random() < 0.5 else np.array([0.0, 1.0, 0.0])


def _build_arena(cfg: ArenaConfig, seed: int, attempt: int) -> Arena:
    rng = make_rng("arena", cfg.name, seed, attempt)
    hx, hy = cfg.size[0] / 2.0, cfg.size[1] / 2.0
    goals = np.array([[hx - 1.6, hy - 1.8, 1.5], [-hx + 1.6, hy - 1.8, 1.5]])
    n = cfg.team_size
    starts = np.zeros((2, n, 3))
    for team, sign in ((0, -1.0), (1, 1.0)):
        for i in range(n):
            col, row = i % 2, i // 2
            starts[team, i] = [sign * (hx - 1.6 - 0.9 * col), -hy + 1.6 + 1.0 * row, 1.0 + 0.2 * i]

    n_central = 2 if cfg.n_gates % 2 == 0 else 1
    n_pairs = (cfg.n_gates - n_central) // 2
    left_gates: List[Gate] = []
    central_gates: List[Gate] = []
    occupied: List[np.ndarray] = []
    tries = 0
    while len(central_gates) < n_central and tries < 5000:
        tries += 1
        c = np.array([0.0, rng.uniform(-hy + 3.0, hy - 3.0)])
        if not _far_enough(c, occupied, 4.0):
            continue
        central_gates.append(Gate(-1, np.array([0.0, c[1], rng.uniform(1.0, 3.0)]), _axis_aligned_normal(rng), float(rng.uniform(*cfg.gate_radius))))
        occupied.append(c)
    tries = 0
    while len(left_gates) < n_pairs and tries < 5000:
        tries += 1
        c = np.array([rng.uniform(-hx + 5.0, -2.5), rng.uniform(-hy + 2.5, hy - 2.5)])
        if not _far_enough(c, occupied + [_mirror_xy(o) for o in occupied], 3.6) or abs(c[0]) < 2.5:
            continue
        ang = rng.normal(0.0, 0.5) + (0.0 if rng.random() < 0.5 else np.pi)
        left_gates.append(Gate(-1, np.array([c[0], c[1], rng.uniform(1.0, 3.0)]), np.array([np.cos(ang), np.sin(ang), 0.0]), float(rng.uniform(*cfg.gate_radius))))
        occupied.append(c)
    gates: List[Gate] = []
    for g in central_gates:
        gates.append(Gate(len(gates), g.center, g.normal, g.radius))
    for g in left_gates:
        gates.append(Gate(len(gates), g.center, g.normal, g.radius))
        gates.append(_mirror_gate(g, len(gates)))
    gates = [Gate(i, g.center, g.normal, g.radius) for i, g in enumerate(gates)]

    anchors = [g.center[:2] for g in gates] + [goals[0, :2], goals[1, :2]] + [s[:2] for s in starts.reshape(-1, 3)]
    n_static_pairs, n_moving_pairs = cfg.n_static // 2, cfg.n_moving // 2
    boxes: List[Box] = []

    def place(kind_idx: int, kind: str) -> Optional[Box]:
        for attempt in range(6000):
            relax = 1.0 - 0.15 * (attempt // 2000)
            c = np.array([rng.uniform(-hx + 3.0, -1.5), rng.uniform(-hy + 2.0, hy - 2.0)])
            half = rng.uniform(0.45, 0.9, size=2)
            reach = relax * (2.3 + float(np.linalg.norm(half)) + (2.2 if kind == "slide" else 0.0))
            existing = [b.center for b in boxes]
            if not _far_enough(c, anchors, reach) or not _far_enough(c, existing + [_mirror_xy(e) for e in existing], 2.6 * relax):
                continue
            if abs(c[0]) < 1.5 + float(np.linalg.norm(half)):
                continue
            yaw = float(rng.uniform(-np.pi / 2, np.pi / 2))
            z_top = float(rng.uniform(1.5, 3.5))
            if kind == "static":
                return Box(-1, c, half, yaw, z_top)
            if kind == "slide":
                d = rng.normal(size=2)
                d /= np.linalg.norm(d)
                return Box(-1, c, half, yaw, z_top, "slide", d, float(rng.uniform(1.2, 2.0)), float(rng.uniform(*cfg.slide_speed)), float(rng.uniform(0, 2 * np.pi)))
            return Box(-1, c, half, yaw, z_top, "rotate", omega=float(rng.choice([-1, 1]) * rng.uniform(0.3, 0.6)))
        return None

    kinds = ["static"] * n_static_pairs + ["slide", "rotate"] * (n_moving_pairs // 2) + (["slide"] if n_moving_pairs % 2 else [])
    for k, kind in enumerate(kinds):
        b = place(k, kind)
        if b is None:
            continue
        boxes.append(Box(len(boxes), b.center, b.half, b.yaw, b.z_top, b.kind, b.slide_dir, b.slide_amp, b.slide_speed, b.slide_phase, b.omega))
        boxes.append(_mirror_box(boxes[-1], len(boxes)))
    boxes = [Box(i, b.center, b.half, b.yaw, b.z_top, b.kind, b.slide_dir, b.slide_amp, b.slide_speed, b.slide_phase, b.omega) for i, b in enumerate(boxes)]

    winds: List[WindZone] = []
    n_wind_pairs, n_wind_center = cfg.n_wind // 2, cfg.n_wind % 2
    for _ in range(n_wind_pairs):
        for _try in range(2000):
            c = np.array([rng.uniform(-hx + 3.5, -2.5), rng.uniform(-hy + 2.5, hy - 2.5)])
            if _far_enough(c, [w.center for w in winds], 4.5):
                speed = rng.uniform(*cfg.wind_range)
                ang = rng.uniform(0, 2 * np.pi)
                w = WindZone(len(winds), c, rng.uniform(1.6, 2.6, size=2), float(rng.uniform(0, np.pi)), speed * np.array([np.cos(ang), np.sin(ang)]), 0.3,
                             float(rng.uniform(4.0, 8.0)), float(rng.uniform(0, 6.28)))
                winds.append(w)
                winds.append(_mirror_wind(w, len(winds)))
                break
    for _ in range(n_wind_center):
        c = np.array([0.0, rng.uniform(-hy + 3.0, hy - 3.0)])
        speed = rng.uniform(*cfg.wind_range)
        winds.append(WindZone(len(winds), c, rng.uniform(1.6, 2.6, size=2), float(rng.choice([0.0, np.pi / 2])), np.array([0.0, speed * rng.choice([-1.0, 1.0])]), 0.3,
                              float(rng.uniform(4.0, 8.0)), float(rng.uniform(0, 6.28))))
    winds = [WindZone(i, w.center, w.radii, w.yaw, w.wind, w.gust_amp, w.gust_period, w.gust_phase) for i, w in enumerate(winds)]
    return Arena(cfg, gates, boxes, winds, goals, starts, seed)


def generate_arena(cfg: ArenaConfig, seed: int) -> Arena:
    """Builds a left-right mirror-symmetric arena, so that the two teams face team-symmetric games."""
    for attempt in range(50):
        arena = _build_arena(cfg, seed, attempt)
        if len(arena.gates) == cfg.n_gates and len(arena.boxes) == cfg.n_static + cfg.n_moving and len(arena.winds) == cfg.n_wind:
            return arena
    raise RuntimeError(f"could not generate an arena for seed {seed} with the requested entity counts")
