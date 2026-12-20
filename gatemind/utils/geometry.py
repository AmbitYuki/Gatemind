"""Geometric primitives shared by the simulator, the CBF filter, and the tokenizer."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def rot2(theta: float | np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def box_sdf(points: np.ndarray, center_xy: np.ndarray, half_xy: np.ndarray, yaw: float, z_top: float) -> Tuple[np.ndarray, np.ndarray]:
    """Signed distance and gradient to a vertical prism standing on the ground.

    ``points`` has shape [N, 3]; returns (sdf [N], grad [N, 3]) with the gradient pointing away from the box.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    d = points[:, :2] - center_xy
    local = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], points[:, 2] - 0.5 * z_top], axis=1)
    half = np.array([half_xy[0], half_xy[1], 0.5 * z_top])
    q = np.abs(local) - half
    outside = np.maximum(q, 0.0)
    out_norm = np.linalg.norm(outside, axis=1)
    inside_val = np.minimum(np.max(q, axis=1), 0.0)
    sdf = out_norm + inside_val

    sign = np.where(local >= 0.0, 1.0, -1.0)
    g_out = sign * outside / np.maximum(out_norm, 1e-9)[:, None]
    axis = np.argmax(q, axis=1)
    g_in = np.zeros_like(local)
    g_in[np.arange(len(local)), axis] = sign[np.arange(len(local)), axis]
    g_local = np.where((out_norm > 1e-9)[:, None], g_out, g_in)
    gx = c * g_local[:, 0] - s * g_local[:, 1]
    gy = s * g_local[:, 0] + c * g_local[:, 1]
    grad = np.stack([gx, gy, g_local[:, 2]], axis=1)
    return sdf, grad


def segment_hits_box(p0: np.ndarray, p1: np.ndarray, center_xy: np.ndarray, half_xy: np.ndarray, yaw: float, margin: float = 0.0) -> bool:
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    a = rot @ (p0[:2] - center_xy)
    b = rot @ (p1[:2] - center_xy)
    lo = -(half_xy + margin)
    hi = half_xy + margin
    t0, t1 = 0.0, 1.0
    delta = b - a
    for k in range(2):
        if abs(delta[k]) < 1e-12:
            if a[k] < lo[k] or a[k] > hi[k]:
                return False
        else:
            ta, tb = (lo[k] - a[k]) / delta[k], (hi[k] - a[k]) / delta[k]
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1:
                return False
    return True


def ellipse_value(points_xy: np.ndarray, center: np.ndarray, radii: np.ndarray, yaw: float) -> np.ndarray:
    d = points_xy - center
    c, s = np.cos(yaw), np.sin(yaw)
    x = c * d[..., 0] + s * d[..., 1]
    y = -s * d[..., 0] + c * d[..., 1]
    return (x / radii[0]) ** 2 + (y / radii[1]) ** 2
