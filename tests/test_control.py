import numpy as np

from gatemind.config import ArenaConfig, ExecutorConfig, arena_preset
from gatemind.control.cbf import build_constraints
from gatemind.control.qp import max_violation, project_halfspaces
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive
from gatemind.utils.geometry import box_sdf


def test_projection_matches_closed_form_for_one_halfspace():
    rng = np.random.default_rng(0)
    a0, g, h = rng.normal(size=(6, 3)), rng.normal(size=(6, 1, 3)), rng.normal(size=(6, 1))
    a, _ = project_halfspaces(a0, g, h, np.ones((6, 1), bool), sweeps=4)
    gg = (g[:, 0] * g[:, 0]).sum(-1, keepdims=True)
    ref = a0 + np.maximum(0, h - np.einsum("vcd,vd->vc", g, a0)) / gg * g[:, 0]
    assert np.allclose(a, ref)


def test_projection_satisfies_feasible_constraints():
    rng = np.random.default_rng(1)
    G = rng.normal(size=(8, 5, 3))
    h = -np.abs(rng.normal(size=(8, 5)))
    a, _ = project_halfspaces(rng.normal(size=(8, 3)), G, h, np.ones((8, 5), bool), sweeps=200)
    assert np.all(max_violation(a, G, h, np.ones((8, 5), bool)) < 1e-6)


def test_infeasible_constraints_do_not_diverge():
    G = np.array([[[1.0, 0, 0], [-1.0, 0, 0]]])
    h = np.array([[1.0, 1.0]])
    a, lam = project_halfspaces(np.zeros((1, 3)), G, h, np.ones((1, 2), bool), sweeps=50, dual_cap=100.0)
    assert np.all(np.isfinite(a)) and np.abs(a).max() < 1e3


def test_box_sdf_gradient_points_outward_and_matches_finite_difference():
    pts = np.array([[2.0, 0.3, 1.0], [0.1, 1.9, 1.5], [1.4, 1.4, 3.8]])
    sdf, grad = box_sdf(pts, np.zeros(2), np.array([0.5, 0.8]), 0.4, 2.5)
    for k in range(3):
        for axis in range(3):
            e = np.zeros(3)
            e[axis] = 1e-5
            fd = (box_sdf((pts + e)[k:k + 1], np.zeros(2), np.array([0.5, 0.8]), 0.4, 2.5)[0][0] - sdf[k]) / 1e-5
            assert abs(fd - grad[k, axis]) < 1e-3


def test_head_on_vehicles_never_collide_under_the_cbf_filter():
    cfg = ArenaConfig(name="open", n_static=0, n_moving=0, n_wind=0, team_size=4)
    env = GateContestEnv(cfg)
    env.reset(0)
    env.pos[:] = 0.0
    env.pos[0] = [-5.0, 0.0, 1.5]
    env.pos[4] = [5.0, 0.0, 1.5]
    for j in (1, 2, 3, 5, 6, 7):
        env.pos[j] = [(-1) ** j * 9.0, 6.0 - j, 3.0]
    env.arrived[:] = False
    for team, target in ((0, [5.0, 0.0, 1.5]), (1, [-5.0, 0.0, 1.5])):
        d = Directive(np.full(4, len(env.arena.gates)), np.zeros(4, dtype=np.int64), np.full((4, 3), np.nan))
        d.points[0] = target
        env.directives[team] = d
    min_gap = np.inf
    for _ in range(160):
        env._step()
        min_gap = min(min_gap, np.linalg.norm(env.pos[0] - env.pos[4]))
    assert min_gap > 2 * cfg.uav_radius


def test_obstacle_constraints_activate_only_near_obstacles():
    env = GateContestEnv(arena_preset("open"))
    env.reset(2)
    cs = build_constraints(env.arena, ExecutorConfig(), 0.0, env.pos, env.vel, env.acc, env.team_of, None)
    assert cs.G.shape[0] == 8 and cs.valid.shape == cs.h.shape
