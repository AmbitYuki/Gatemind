from __future__ import annotations

import numpy as np


def step_point_mass(pos: np.ndarray, vel: np.ndarray, acc_cmd: np.ndarray, wind_xy: np.ndarray, dt: float, v_max: float,
                    a_max: float, drag: float, noise: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Semi-implicit Euler step of acceleration-driven point masses with wind drag and speed saturation.

    ``bounds`` is the half-extent of the arena [hx, hy, z_top]; positions are clamped into it (z lower bound 0.2).
    Returns (pos, vel, applied_acc).
    """
    cmd_norm = np.linalg.norm(acc_cmd, axis=1, keepdims=True)
    acc = acc_cmd * np.minimum(1.0, a_max / np.maximum(cmd_norm, 1e-9))
    wind3 = np.concatenate([wind_xy, np.zeros((wind_xy.shape[0], 1))], axis=1)
    rel = wind3 - np.concatenate([vel[:, :2], np.zeros((vel.shape[0], 1))], axis=1)
    acc_total = acc + drag * rel + noise
    vel_new = vel + acc_total * dt
    speed = np.linalg.norm(vel_new, axis=1, keepdims=True)
    vel_new = vel_new * np.minimum(1.0, v_max / np.maximum(speed, 1e-9))
    pos_new = pos + 0.5 * (vel + vel_new) * dt
    lo = np.array([-bounds[0], -bounds[1], 0.2])
    hi = np.array([bounds[0], bounds[1], bounds[2]])
    clipped = np.clip(pos_new, lo, hi)
    vel_new = np.where(clipped != pos_new, 0.0, vel_new)
    return clipped, vel_new, acc_total
