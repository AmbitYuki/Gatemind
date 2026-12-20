import numpy as np

from gatemind.config import arena_preset
from gatemind.sim.entities import generate_arena
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive


def _fly_nearest(env, ticks=200):
    K = len(env.arena.gates)
    for _ in range(ticks):
        if env.done:
            break
        for team in range(2):
            obs = env.observe(team)
            eta, _ = env.eta(obs)
            cost = np.where(obs.own.passed | (obs.gate_owner[None, :] != -1), 1e9, eta[:, :K])
            obj = np.where(cost.min(1) < 1e8, cost.argmin(1), K)
            env.submit(team, Directive(obj.astype(np.int64), np.zeros(env.n, dtype=np.int64)), 0.1)
        env.advance(1.0)


def test_arena_entity_counts_and_mirror_symmetry():
    for name in ("open", "dynamic", "windy"):
        cfg = arena_preset(name)
        for seed in range(15):
            a = generate_arena(cfg, seed)
            assert len(a.gates) == cfg.n_gates and len(a.boxes) == cfg.n_static + cfg.n_moving and len(a.winds) == cfg.n_wind
            assert np.allclose(a.goals[1], [-a.goals[0][0], a.goals[0][1], a.goals[0][2]])
            assert np.allclose(a.starts[1], a.starts[0] * np.array([-1, 1, 1]))
            for t in (0.0, 4.2):
                cs, _, vs, _ = a.box_poses(t)
                mirrored = {(round(-c[0], 6), round(c[1], 6)) for c in cs}
                assert mirrored == {(round(c[0], 6), round(c[1], 6)) for c in cs}


def test_team_symmetry_of_gate_etas():
    a = generate_arena(arena_preset("open"), 3)
    env = GateContestEnv(arena_preset("open"))
    env.reset(3)
    e0 = env.eta_model.matrix(a.starts[0], np.zeros((4, 3)), 0, 0.0)[:, :-1].min(0)
    e1 = env.eta_model.matrix(a.starts[1], np.zeros((4, 3)), 1, 0.0)[:, :-1].min(0)
    assert np.allclose(np.sort(e0), np.sort(e1), atol=1e-6)


def test_match_terminates_with_consistent_scoring_and_no_collisions():
    env = GateContestEnv(arena_preset("dynamic"))
    env.reset(7)
    _fly_nearest(env)
    assert env.done
    owners = env.gate_owner[env.gate_owner >= 0]
    assert env.counters["n_pass"].sum() == len(owners)
    expected = env.counters["n_pass"] * env.cfg.lambda_gate + env.counters["n_arrive"] * env.cfg.lambda_arrive
    assert np.allclose(env.scores, expected)
    assert env.counters["collisions"].sum() == 0


def test_snapshot_restore_is_deterministic_and_branchable():
    env = GateContestEnv(arena_preset("windy"))
    env.reset(4)
    for team in range(2):
        env.submit(team, Directive(np.array([0, 1, 2, 3]), np.zeros(4, dtype=np.int64)), 0.0)
    env.advance(3.0)
    snap = env.snapshot()
    env.restore(snap, noise_seed=5)
    env.advance(2.0)
    first = env.pos.copy()
    env.restore(snap, noise_seed=5)
    env.advance(2.0)
    assert np.allclose(first, env.pos)
    other = GateContestEnv(arena_preset("windy"))
    other.restore(snap, noise_seed=5)
    other.advance(2.0)
    assert np.allclose(first, other.pos)
    env.restore(snap, noise_seed=6)
    env.advance(2.0)
    assert not np.allclose(first, env.pos)


def test_directive_latency_delays_effect():
    env = GateContestEnv(arena_preset("open"))
    env.reset(1)
    K = len(env.arena.gates)
    env.submit(0, Directive(np.full(4, K), np.zeros(4, dtype=np.int64)), delay=0.5)
    env.advance(0.4)
    assert np.allclose(np.linalg.norm(env.vel[:4], axis=1), 0.0, atol=0.05)
    env.advance(1.0)
    assert np.linalg.norm(env.vel[:4], axis=1).max() > 0.5
