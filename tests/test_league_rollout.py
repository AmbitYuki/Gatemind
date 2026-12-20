import numpy as np

from gatemind.config import ExecutorConfig, LeagueConfig, Stage2Config, TimingConfig, arena_preset
from gatemind.models import functional as Fn
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive
from gatemind.training.league import League, LeagueEntry
from gatemind.training.rollout import BranchContext, BranchEvaluator, BranchJob


def _snapshot():
    cfg = arena_preset("dynamic")
    env = GateContestEnv(cfg)
    env.reset(4)
    for team in range(2):
        env.submit(team, Directive(np.array([0, 1, 2, 3]), np.zeros(4, dtype=np.int64)), 0.0)
    env.advance(3.0)
    return cfg, env.snapshot()


def test_pfsp_weights_prioritise_hard_opponents_and_sum_to_one():
    lg = League(LeagueConfig(), 0)
    lg.update("greedy", 0.95)
    lg.update("rush", 0.05)
    w = lg.omega()
    assert abs(sum(w.values()) - 1.0) < 1e-9 and w["rush"] > 5 * w["greedy"]
    draws = [e.name for e in lg.sample(2000)]
    assert draws.count("rush") > draws.count("greedy")


def test_league_eviction_keeps_scripted_and_drops_easiest_learned():
    lg = League(LeagueConfig(max_size=6), 0)
    for k, wr in enumerate([0.9, 0.2, 0.6]):
        lg.add(LeagueEntry(f"snap{k}", "snapshot", wr=wr, created=k))
    assert len(lg) == 6 and "snap0" not in lg.entries and all(n in lg.entries for n in LeagueConfig().initial)


def test_common_random_numbers_make_branch_returns_reproducible():
    cfg, snap = _snapshot()
    ctx = BranchContext(cfg, ExecutorConfig(), TimingConfig(), Stage2Config(), 0.1)
    ev = BranchEvaluator(ctx, 1)
    d = Directive(np.array([2, 4, 1, 0]), np.zeros(4, dtype=np.int64))
    a = ev.evaluate([BranchJob(snap, 0, d, "greedy", 11)])
    b = ev.evaluate([BranchJob(snap, 0, d, "greedy", 11)])
    c = ev.evaluate([BranchJob(snap, 0, d, "greedy", s) for s in range(12, 18)])
    assert np.allclose(a, b)
    assert np.ptp(c) >= 0.0


def test_branch_returns_distinguish_good_and_idle_directives():
    cfg, snap = _snapshot()
    ctx = BranchContext(cfg, ExecutorConfig(), TimingConfig(), Stage2Config(horizon=10.0, continuation="hold"), 0.1)
    ev = BranchEvaluator(ctx, 1)
    K = len(snap.gate_owner)
    idle = Directive(np.full(4, K), np.full(4, 3))
    go = Directive(np.array([2, 4, 1, 0]), np.zeros(4, dtype=np.int64))
    r_idle, r_go = ev.evaluate([BranchJob(snap, 0, idle, "greedy", 3), BranchJob(snap, 0, go, "greedy", 3)])
    assert r_go > r_idle


def test_softmin_over_sampled_opponents_is_between_min_and_mean():
    R = np.random.default_rng(0).normal(size=(8, 4))
    s = Fn.softmin_aggregate(Fn.NumpyOps(), R, 2.0, axis=-1)
    assert np.all(s <= R.mean(-1) + 1e-9) and np.all(s >= R.min(-1) - 1e-9)
