"""Second-order control barrier function constraints for obstacle, wall, and inter-vehicle avoidance.

For a clearance ``h`` of relative degree two the constraint is ``h'' + (a1 + a2) h' + a1 a2 h >= 0``. The curvature
term of ``h''`` is non-negative and dropped, which makes every constraint affine in the acceleration and conservative.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from gatemind.config import ExecutorConfig
from gatemind.sim.entities import Arena
from gatemind.utils.geometry import box_sdf


@dataclass
class ConstraintSet:
    G: np.ndarray
    h: np.ndarray
    valid: np.ndarray
    clearance: np.ndarray
    solid_clearance: np.ndarray
    ally_clearance: np.ndarray
    foe_clearance: np.ndarray
    box_sdf: np.ndarray
    box_grad: np.ndarray


def build_constraints(arena: Arena, cfg: ExecutorConfig, t: float, pos: np.ndarray, vel: np.ndarray, acc: np.ndarray,
                      team: np.ndarray, priority: Optional[np.ndarray] = None) -> ConstraintSet:
    N = pos.shape[0]
    r = arena.cfg.uav_radius
    a1, a2 = cfg.cbf_alpha1, cfg.cbf_alpha2
    rows_G, rows_h, rows_valid = [], [], []
    solid_clr = np.full(N, np.inf)
    nb = len(arena.boxes)
    sdf_all = np.full((N, max(nb, 1)), np.inf)
    grad_all = np.zeros((N, max(nb, 1), 3))

    centers, yaws, vels, rates = arena.box_poses(t)
    for k, b in enumerate(arena.boxes):
        sdf, grad = box_sdf(pos, centers[k], b.half, yaws[k], b.z_top)
        sdf_all[:, k] = sdf
        grad_all[:, k] = grad
        rel = pos[:, :2] - centers[k]
        box_vel = np.zeros((N, 3))
        box_vel[:, :2] = vels[k] + rates[k] * np.stack([-rel[:, 1], rel[:, 0]], axis=1)
        h = sdf - (r + cfg.cbf_margin_static)
        hdot = np.einsum("nd,nd->n", grad, vel - box_vel)
        rhs = -(a1 + a2) * hdot - a1 * a2 * h
        rows_G.append(grad[:, None, :])
        rows_h.append(rhs[:, None])
        rows_valid.append((sdf < cfg.cbf_range)[:, None])
        solid_clr = np.minimum(solid_clr, sdf - r)

    hx, hy, hz = arena.half_extent
    wall_n = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    wall_off = np.array([hx, hx, hy, hy, 0.2, hz])
    wall_pos = np.stack([pos[:, 0] + hx, hx - pos[:, 0], pos[:, 1] + hy, hy - pos[:, 1], pos[:, 2] - 0.2, hz - pos[:, 2]], axis=1)
    wall_margin = 0.35
    for w in range(6):
        h = wall_pos[:, w] - wall_margin
        hdot = vel @ wall_n[w]
        rhs = -(a1 + a2) * hdot - a1 * a2 * h
        rows_G.append(np.broadcast_to(wall_n[w], (N, 1, 3)))
        rows_h.append(rhs[:, None])
        rows_valid.append((wall_pos[:, w] < cfg.cbf_range)[:, None])

    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dist, np.inf)
    normal = diff / np.maximum(dist, 1e-9)[:, :, None]
    if priority is None:
        priority = np.zeros(N)
    prio = priority + 1e-6 * np.arange(N)
    has_right_of_way = prio[:, None] > prio[None, :]
    margin = np.where(has_right_of_way, 0.0, cfg.cbf_margin_pair)
    h_pair = dist - (2.0 * r + margin)
    v_rel = vel[:, None, :] - vel[None, :, :]
    hdot = np.einsum("ijd,ijd->ij", normal, v_rel)
    a_other = np.einsum("ijd,jd->ij", normal, acc)
    rhs = -(a1 + a2) * hdot - a1 * a2 * h_pair + a_other
    near = dist < cfg.cbf_range
    rows_G.append(normal)
    rows_h.append(rhs)
    rows_valid.append(near)

    same = team[:, None] == team[None, :]
    ally_d = np.where(same, dist, np.inf).min(axis=1)
    foe_d = np.where(~same, dist, np.inf).min(axis=1)
    ally_clr = ally_d - 0.8
    foe_clr = foe_d - 1.1
    wall_clr = wall_pos.min(axis=1) - 0.35
    clearance = np.minimum.reduce([solid_clr, ally_clr, foe_clr, wall_clr])

    G = np.concatenate(rows_G, axis=1)
    h = np.concatenate(rows_h, axis=1)
    valid = np.concatenate(rows_valid, axis=1)
    order = np.argsort(~valid, axis=1, kind="stable")
    c_max = max(int(valid.sum(axis=1).max()), 1)
    idx = order[:, :c_max]
    rows = np.arange(N)[:, None]
    return ConstraintSet(G[rows, idx], h[rows, idx], valid[rows, idx], clearance, solid_clr, ally_clr, foe_clr, sdf_all, grad_all)
