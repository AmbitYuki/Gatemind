"""Small batched quadratic programs: Euclidean projection onto a polyhedron."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def project_halfspaces(a0: np.ndarray, G: np.ndarray, h: np.ndarray, valid: np.ndarray, sweeps: int = 12,
                       dual_cap: float = 1.0e3) -> Tuple[np.ndarray, np.ndarray]:
    """Solves ``min 0.5 ||a - a0||^2  s.t.  G a >= h`` for a batch of problems.

    Hildreth's dual coordinate ascent. Bounding the multipliers by ``dual_cap`` turns the problem into an exact
    L1-penalty relaxation, so infeasible instances return the least-violating point instead of diverging.

    Shapes: a0 [V, D], G [V, C, D], h [V, C], valid [V, C] (bool). Returns (a [V, D], multipliers [V, C]).
    """
    V, C, _ = G.shape
    a = a0.copy()
    lam = np.zeros((V, C))
    if C == 0:
        return a, lam
    gg = np.einsum("vcd,vcd->vc", G, G)
    inv = np.where(valid & (gg > 1e-12), 1.0 / np.maximum(gg, 1e-12), 0.0)
    for _ in range(sweeps):
        for c in range(C):
            g = G[:, c, :]
            viol = h[:, c] - np.einsum("vd,vd->v", g, a)
            new = np.clip(lam[:, c] + viol * inv[:, c], 0.0, dual_cap) * valid[:, c]
            delta = new - lam[:, c]
            a += delta[:, None] * g
            lam[:, c] = new
    return a, lam


def max_violation(a: np.ndarray, G: np.ndarray, h: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if G.shape[1] == 0:
        return np.zeros(a.shape[0])
    slack = np.einsum("vcd,vd->vc", G, a) - h
    return np.max(np.where(valid, -slack, 0.0), axis=1).clip(min=0.0)
