import numpy as np

from gatemind.config import HeadConfig, TokenizerConfig, arena_preset
from gatemind.oracle.search import SearchOracle
from gatemind.scripted.common import ADVANCE, DETOUR, YIELD
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive
from gatemind.tokenization.arbitration import objective_mask


def _obs(seed=2, t=3.0):
    env = GateContestEnv(arena_preset("dynamic"))
    env.reset(seed)
    env.submit(0, Directive(np.array([0, 1, 2, 3]), np.zeros(4, dtype=np.int64)), 0)
    env.submit(1, Directive(np.array([2, 3, 4, 5]), np.zeros(4, dtype=np.int64)), 0)
    env.advance(t)
    return env, env.observe(0)


def test_candidates_are_feasible():
    env, obs = _obs()
    orc = SearchOracle(TokenizerConfig(), HeadConfig(), beam=32, fp_iters=50)
    eta = env.eta(obs)
    mask = objective_mask(obs.own, obs.gate_owner, obs.n_gates)
    cands = orc.beam_candidates(eta[0], mask, obs.n_gates)
    assert len(cands) <= 32
    for row in cands:
        assert all(mask[i, q] > 0 for i, q in enumerate(row))


def test_payoff_is_zero_sum_under_role_swap_and_fictitious_play_value_matches_matrix_game():
    env, obs = _obs()
    orc = SearchOracle(TokenizerConfig(), HeadConfig(), beam=16, fp_iters=4000)
    eta = env.eta(obs)
    K = obs.n_gates
    a = orc.beam_candidates(eta[0], objective_mask(obs.own, obs.gate_owner, K), K)
    b = orc.beam_candidates(eta[1], objective_mask(obs.opp, obs.gate_owner, K), K)
    P = orc.payoff_matrix(a, b, eta[0], eta[1], obs.arena.objective_values(), K)
    P_swapped = orc.payoff_matrix(b, a, eta[1], eta[0], obs.arena.objective_values(), K)
    assert np.allclose(P, -P_swapped.T, atol=1e-9)
    x, y, v = orc.solve_game(P)
    assert abs(x.sum() - 1) < 1e-9 and abs(y.sum() - 1) < 1e-9
    assert (P @ y).max() - v < 0.5 and v - (x @ P).min() < 0.5


def test_mode_rules_follow_win_probability_and_contest_status():
    env, obs = _obs()
    orc = SearchOracle(TokenizerConfig(), HeadConfig())
    K = obs.n_gates
    eta_own = np.full((4, K + 1), 20.0)
    eta_opp = np.full((4, K + 1), 20.0)
    eta_own[:, 0], eta_opp[:, 0] = 4.0, 12.0
    eta_own[:, 1], eta_opp[:, 1] = 9.0, 8.0
    eta_own[:, 2], eta_opp[:, 2] = 20.0, 5.0
    obs.gate_owner[:] = -1
    obs.own.passed[:] = False
    obs.opp.passed[:] = False
    obj, mode = orc.modes_and_objectives(obs, np.array([0, 1, 2, K]), eta_own, eta_opp)
    assert mode[0] == ADVANCE and obj[0] == 0
    assert mode[1] == YIELD and obj[1] == 1
    assert mode[2] == DETOUR
