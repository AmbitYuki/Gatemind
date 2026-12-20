"""Top-down rendering of scenes and matches (matplotlib)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from gatemind.config import Config
from gatemind.sim.env import GateContestEnv
from gatemind.tokenization import fields as F
from gatemind.tokenization.arbitration import arbitration

TEAM_COLORS = ("#1565c0", "#e65100")
GATE_COLORS = {-1: "#7e57c2", 0: TEAM_COLORS[0], 1: TEAM_COLORS[1]}


def plot_scene(obs, cfg: Optional[Config] = None, ax=None, show_field: bool = True, eta=None, title: Optional[str] = None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, Polygon

    ax = ax or plt.subplots(figsize=(8, 5.6))[1]
    arena = obs.arena
    hx, hy = arena.cfg.size[0] / 2.0, arena.cfg.size[1] / 2.0
    ax.set_xlim(-hx, hx)
    ax.set_ylim(-hy, hy)
    ax.set_aspect("equal")
    if show_field and cfg is not None:
        field = F.rasterize(obs, cfg.tokenizer)[0]
        ax.imshow(field, extent=(-hx, hx, -hy, hy), origin="lower", cmap="coolwarm_r", vmin=-1, vmax=1, alpha=0.45, zorder=0)
    for w in arena.winds:
        ax.add_patch(Ellipse(w.center, 2 * w.radii[0], 2 * w.radii[1], angle=np.degrees(w.yaw), fill=True, alpha=0.15, color="#00897b"))
        ax.annotate("", xy=w.center + w.wind * 0.6, xytext=w.center, arrowprops=dict(arrowstyle="-|>", color="#00897b"))
    for k, b in enumerate(arena.boxes):
        c, yaw = obs.box_centers[k], obs.box_yaws[k]
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = np.array([[sx * b.half[0], sy * b.half[1]] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ rot.T + c
        ax.add_patch(Polygon(corners, closed=True, fc="#ef5350" if b.moving else "#9aa1ad", ec="#555", alpha=0.7))
    arb = arbitration(obs, eta[0], eta[1], cfg.tokenizer) if (eta is not None and cfg is not None) else None
    for g in arena.gates:
        lateral = np.array([-g.normal[1], g.normal[0]])
        a, b = g.center[:2] - lateral * g.radius, g.center[:2] + lateral * g.radius
        ax.plot([a[0], b[0]], [a[1], b[1]], lw=4, color=GATE_COLORS[int(obs.gate_owner[g.index]) if obs.gate_owner[g.index] != -1 else -1])
        label = f"G{g.index + 1}" + (f" \u0394{arb.delta[g.index]:+.1f}" if arb is not None and arb.live[g.index] else "")
        ax.text(g.center[0], g.center[1] + 0.5, label, ha="center", fontsize=8)
    for team, view in ((obs.team, obs.own), (1 - obs.team, obs.opp)):
        color = TEAM_COLORS[0] if view is obs.own else TEAM_COLORS[1]
        ax.scatter(view.pos[:, 0], view.pos[:, 1], s=60, c=color, zorder=5, edgecolors="k")
        for i in range(view.n):
            ax.annotate("", xy=view.pos[i, :2] + 0.8 * view.vel[i, :2], xytext=view.pos[i, :2], arrowprops=dict(arrowstyle="-|>", color=color))
    ax.scatter(*obs.goal_own[:2], marker="P", s=120, c=TEAM_COLORS[0])
    ax.scatter(*obs.goal_opp[:2], marker="P", s=120, c=TEAM_COLORS[1])
    ax.set_title(title or f"t = {obs.t:.1f} s   score {obs.scores[0]:.0f} : {obs.scores[1]:.0f}")
    return ax


def render_match(env: GateContestEnv, policies: Sequence, cfg: Config, out_dir: str, seed: int = 0, every: float = 2.0) -> list:
    """Plays a match and writes a PNG every ``every`` seconds; returns the file paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    env.reset(seed)
    for team, p in enumerate(policies):
        p.reset(team, seed)
    paths, next_t = [], 0.0
    while not env.done:
        if env.t >= next_t - 1e-9:
            obs = env.observe(0)
            fig, ax = plt.subplots(figsize=(8, 5.6))
            plot_scene(obs, cfg, ax, eta=env.eta(obs))
            path = f"{out_dir}/frame_{int(round(env.t * 10)):05d}.png"
            fig.savefig(path, dpi=110, bbox_inches="tight")
            plt.close(fig)
            paths.append(path)
            next_t += every
        for team, p in enumerate(policies):
            obs = env.observe(team)
            env.submit(team, p.act(obs, env.eta(obs)), p.decision_latency(obs))
        env.advance(cfg.timing.t_c)
    return paths
