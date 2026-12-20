"""Top-down raster rendering of a scene, used as the visual input of the frame-based variants."""
from __future__ import annotations

import numpy as np

from gatemind.sim.observation import Observation


def render_frame(obs: Observation, height: int = 96, width: int = 128) -> np.ndarray:
    """Returns a uint8 image [3, H, W]: obstacles in grey, own vehicles blue, adversary orange, gates purple, goals green."""
    arena = obs.arena
    hx, hy = arena.cfg.size[0] / 2.0, arena.cfg.size[1] / 2.0
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    xs = (np.arange(width) + 0.5) / width * 2 * hx - hx
    ys = (np.arange(height) + 0.5) / height * 2 * hy - hy
    X, Y = np.meshgrid(xs, ys)

    for k, b in enumerate(arena.boxes):
        c, yaw = obs.box_centers[k], obs.box_yaws[k]
        cs, sn = np.cos(yaw), np.sin(yaw)
        dx, dy = X - c[0], Y - c[1]
        inside = (np.abs(cs * dx + sn * dy) <= b.half[0]) & (np.abs(-sn * dx + cs * dy) <= b.half[1])
        img[inside] = (200, 90, 90) if b.moving else (130, 130, 140)
    for w in arena.winds:
        inside = w.contains(np.stack([X, Y], axis=-1))
        img[inside] = (0.6 * img[inside] + 0.4 * np.array([80, 190, 180])).astype(np.uint8)

    def stamp(p: np.ndarray, radius: float, color) -> None:
        mask = (X - p[0]) ** 2 + (Y - p[1]) ** 2 <= radius**2
        img[mask] = color

    for g in arena.gates:
        for s in np.linspace(-g.radius, g.radius, 9):
            lateral = np.array([-g.normal[1], g.normal[0]])
            stamp(g.center[:2] + s * lateral, 0.18, (120, 60, 200) if obs.gate_owner[g.index] == -1 else (170, 170, 170))
    stamp(obs.goal_own[:2], 0.6, (40, 160, 60))
    stamp(obs.goal_opp[:2], 0.6, (160, 200, 150))
    for p in obs.own.pos:
        stamp(p[:2], 0.35, (30, 90, 200))
    for p in obs.opp.pos:
        stamp(p[:2], 0.35, (230, 120, 20))
    return np.ascontiguousarray(img[::-1].transpose(2, 0, 1))
