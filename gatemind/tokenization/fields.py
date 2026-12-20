"""Rasterised spatial fields: signed team influence, risk, wind, and static occupancy."""
from __future__ import annotations


import numpy as np

from gatemind.config import TokenizerConfig
from gatemind.sim.observation import Observation, TeamView

CHANNELS = ("influence", "risk", "wind_x", "wind_y", "occupancy")


def grid_points(obs: Observation, cfg: TokenizerConfig) -> np.ndarray:
    hx, hy = obs.arena.cfg.size[0] / 2.0, obs.arena.cfg.size[1] / 2.0
    xs = (np.arange(cfg.field_width) + 0.5) / cfg.field_width * 2 * hx - hx
    ys = (np.arange(cfg.field_height) + 0.5) / cfg.field_height * 2 * hy - hy
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X, Y], axis=-1)


def _bump(points: np.ndarray, center: np.ndarray, heading: np.ndarray, sigma_par: float, sigma_perp: float, amplitude: float) -> np.ndarray:
    d = points - center
    par = d @ heading
    perp = d @ np.array([-heading[1], heading[0]])
    return amplitude * np.exp(-0.5 * (par / sigma_par) ** 2 - 0.5 * (perp / sigma_perp) ** 2)


def _noisy_or(layers: list) -> np.ndarray:
    out = np.ones_like(layers[0])
    for layer in layers:
        out *= 1.0 - np.clip(layer, 0.0, 0.999)
    return 1.0 - out


def team_influence(view: TeamView, points: np.ndarray, cfg: TokenizerConfig, delta_hat: float) -> np.ndarray:
    layers = []
    for i in range(view.n):
        center = view.pos[i, :2] + delta_hat * view.vel[i, :2]
        speed = float(np.linalg.norm(view.vel[i, :2]))
        heading = view.vel[i, :2] / speed if speed > 0.2 else np.array([1.0, 0.0])
        sigma_par = cfg.sigma0 * (1.0 + cfg.sigma_kappa * speed)
        sigma_perp = cfg.sigma0 * cfg.sigma_perp if speed > 0.2 else sigma_par
        layers.append(_bump(points, center, heading, sigma_par, sigma_perp, cfg.kernel_alpha))
    return _noisy_or(layers)


def risk_field(obs: Observation, points: np.ndarray, cfg: TokenizerConfig, delta_hat: float) -> np.ndarray:
    layers = []
    for view in (obs.own, obs.opp):
        for i in range(view.n):
            center = view.pos[i, :2] + delta_hat * view.vel[i, :2]
            layers.append(_bump(points, center, np.array([1.0, 0.0]), 0.8, 0.8, cfg.kernel_alpha * float(view.risk[i])))
    for k, b in enumerate(obs.arena.boxes):
        if not b.moving:
            continue
        center = obs.box_centers[k] + delta_hat * obs.box_vels[k]
        sigma = b.footprint_radius() * 0.8 + 0.5
        layers.append(_bump(points, center, np.array([1.0, 0.0]), sigma, sigma, cfg.kernel_alpha))
    return _noisy_or(layers) if layers else np.zeros(points.shape[:2])


def occupancy(obs: Observation, points: np.ndarray) -> np.ndarray:
    flat = points.reshape(-1, 2)
    occ = np.zeros(flat.shape[0])
    for k, b in enumerate(obs.arena.boxes):
        c, yaw = obs.box_centers[k], obs.box_yaws[k]
        cs, sn = np.cos(yaw), np.sin(yaw)
        d = flat - c
        lx = cs * d[:, 0] + sn * d[:, 1]
        ly = -sn * d[:, 0] + cs * d[:, 1]
        occ = np.maximum(occ, ((np.abs(lx) <= b.half[0]) & (np.abs(ly) <= b.half[1])).astype(float))
    return occ.reshape(points.shape[:2])


def rasterize(obs: Observation, cfg: TokenizerConfig, delta_hat: float = 0.1) -> np.ndarray:
    """Returns the field tensor [5, H, W]; influence is signed (own minus adversary) in [-1, 1]."""
    pts = grid_points(obs, cfg)
    f_own = team_influence(obs.own, pts, cfg, delta_hat)
    f_opp = team_influence(obs.opp, pts, cfg, delta_hat)
    wind = obs.arena.wind_at(pts.reshape(-1, 2), obs.t).reshape(pts.shape) / 3.0
    return np.stack([f_own - f_opp, risk_field(obs, pts, cfg, delta_hat), wind[..., 0], wind[..., 1], occupancy(obs, pts)], axis=0).astype(np.float32)


def influence_at(obs: Observation, xy: np.ndarray, cfg: TokenizerConfig, delta_hat: float = 0.1) -> float:
    pts = xy.reshape(1, 1, 2)
    return float((team_influence(obs.own, pts, cfg, delta_hat) - team_influence(obs.opp, pts, cfg, delta_hat)).item())
