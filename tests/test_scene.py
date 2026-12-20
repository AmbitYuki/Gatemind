import numpy as np

from gatemind.config import TokenizerConfig, arena_preset, load_config
from gatemind.oracle.dataset import collect_episode
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive
from gatemind.tokenization.arbitration import CLEARED, arbitration
from gatemind.tokenization.fields import influence_at, rasterize
from gatemind.tokenization.scene import SceneEncoder, collate


def _scene(name="windy", seed=3, t=4.0):
    env = GateContestEnv(arena_preset(name))
    env.reset(seed)
    for team in range(2):
        env.submit(team, Directive(np.array([0, 1, 2, 3]), np.zeros(4, dtype=np.int64)), 0.0)
    env.advance(t)
    return env


def test_arbitration_matches_definition():
    env = _scene()
    obs = env.observe(0)
    eta = env.eta(obs)
    arb = arbitration(obs, eta[0], eta[1], TokenizerConfig())
    assert np.allclose(arb.delta[arb.live], (arb.eta_opp - arb.eta_own)[arb.live])
    sigma = 1.0 / (1.0 + np.exp(-(3.2 - np.abs(arb.delta)) / 1.0))
    assert np.allclose(arb.score[arb.live], sigma[arb.live])
    assert np.all(arb.status[~arb.live] == CLEARED)


def test_encoder_shapes_and_pinning():
    env = _scene()
    enc = SceneEncoder(TokenizerConfig())
    f = enc.encode(env.observe(0), env.eta(env.observe(0)), with_frame=True)
    K = len(env.arena.gates)
    assert f.attrs.shape == (f.n_entities, 16) and f.field.shape == (5, 24, 32) and f.frame.shape[0] == 3
    assert f.n_entities == 8 + K + len(env.arena.boxes) + len(env.arena.winds) + 2
    assert int(f.pinned.sum()) == 4 + K + 1
    assert sorted(f.objective_of[f.objective_of >= 0].tolist()) == list(range(K + 1))
    assert np.abs(f.attrs).max() <= 4.0 and np.isfinite(f.attrs).all()


def test_signed_influence_is_positive_near_own_vehicles():
    env = _scene(t=0.0)
    obs = env.observe(0)
    cfg = TokenizerConfig()
    assert influence_at(obs, obs.own.pos[0, :2], cfg) > 0.3
    assert influence_at(obs, obs.opp.pos[0, :2], cfg) < -0.3
    assert rasterize(obs, cfg).shape == (5, 24, 32)


def test_event_memory_keeps_high_severity_events_longer():
    env = _scene(t=3.0)
    enc = SceneEncoder(TokenizerConfig())
    obs = env.observe(0)
    enc.encode(obs, env.eta(obs))
    t0 = obs.t
    levels = {e.level for e in enc.memory.store.values()}
    assert levels <= {1, 2, 3}
    top = enc.memory.top(t0 + 4.0)
    sal = [enc.memory.salience(e, t0 + 4.0) for e in top]
    assert sal == sorted(sal, reverse=True) and len(top) <= enc.cfg.event_len


def test_collate_pads_variable_entity_counts():
    feats = []
    for name in ("open", "windy"):
        env = _scene(name)
        enc = SceneEncoder(TokenizerConfig())
        feats.append(enc.encode(env.observe(0), env.eta(env.observe(0))))
    b = collate(feats)
    assert b.attrs.shape[1] == max(f.n_entities for f in feats)
    assert b.entity_mask.sum(1).tolist() == [f.n_entities for f in feats]


def test_oracle_labels_are_feasible_and_consistent_with_masks():
    cfg = load_config()
    cfg.stage1.oracle_fp_iters = 200
    for i, (arena, opp) in enumerate([("open", "greedy"), ("dynamic", "rush"), ("windy", "never_yield")]):
        for f in collect_episode(cfg, arena, opp, i, i % 2, 0.15):
            for v in range(len(f.label.objective)):
                assert f.mask_own[v, f.label.objective[v]] > 0
            for j in range(len(f.label.opp_target)):
                assert f.mask_opp[j, f.label.opp_target[j]] > 0
