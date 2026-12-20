import numpy as np

from gatemind.models import functional as Fn

OPS = Fn.NumpyOps()
rng = np.random.default_rng(0)


def _problem(B=3, n=4, Q=7):
    A = rng.normal(size=(B, n, Q))
    valid = np.ones((B, n, Q))
    valid[:, :, 2] = 0.0
    valid[0, 1, 4] = 0.0
    valid[:, :, Q - 1] = 1.0
    logits = rng.normal(size=(B, Q))
    log_nu = Fn.masked_log_softmax(OPS, logits, valid.max(axis=1))
    return A, valid, log_nu


def test_sinkhorn_rows_sum_to_one_for_any_iteration_count():
    A, valid, log_nu = _problem()
    for iters in (0, 1, 3, 20):
        P = np.exp(Fn.sinkhorn_log_plan(OPS, A, valid, log_nu, 0.2, iters))
        assert np.allclose(P.sum(-1), 1.0, atol=1e-9)
        assert np.all(P[valid == 0] < 1e-12)


def test_sinkhorn_column_marginals_converge():
    A, valid, log_nu = _problem()
    P = np.exp(Fn.sinkhorn_log_plan(OPS, A, valid, log_nu, 0.5, 400))
    target = A.shape[1] * np.exp(log_nu)
    assert np.allclose(P.sum(1), target, atol=2e-3)


def test_sinkhorn_masked_objective_receives_no_effort():
    A, valid, log_nu = _problem()
    P = np.exp(Fn.sinkhorn_log_plan(OPS, A, valid, log_nu, 0.2, 20))
    assert np.allclose(P[:, :, 2], 0.0, atol=1e-12)


def test_soft_arrival_bounds_hard_minimum():
    eta = rng.uniform(1, 20, size=(2, 4, 7))
    w = np.full_like(eta, 1.0)
    for tau in (0.05, 0.5, 2.0):
        T = Fn.soft_arrival(OPS, w, eta, tau, 60.0)
        hard = eta.min(axis=1)
        assert np.all(T <= hard + 1e-9)
        assert np.all(T >= hard - tau * np.log(eta.shape[1]) - 1e-9)


def test_soft_arrival_zero_effort_is_capped():
    eta = rng.uniform(1, 20, size=(1, 4, 7))
    T = Fn.soft_arrival(OPS, np.zeros_like(eta), eta, 0.5, 60.0)
    assert np.allclose(T, 60.0, atol=1e-6)


def test_soft_arrival_never_exceeds_cap():
    eta = rng.uniform(1, 80, size=(4, 4, 7))
    w = rng.uniform(0, 1, size=eta.shape)
    assert np.all(Fn.soft_arrival(OPS, w, eta, 0.5, 60.0) <= 60.0 + 1e-9)


def test_contest_value_sign_follows_arrival_race():
    t_own = np.array([[3.0, 9.0, 5.0]])
    t_adv = np.array([[8.0, 4.0, 5.0]])
    effort = np.ones((1, 3))
    values = np.array([10.0, 10.0, 10.0])
    excl = np.array([1.0, 1.0, 1.0])
    v, w = Fn.contest_value(OPS, t_own, t_adv, effort, values, excl, 1.0)
    assert w[0, 0] > 0.99 and w[0, 1] < 0.01 and abs(w[0, 2] - 0.5) < 1e-9
    assert abs(v[0] - (10 * (2 * w[0, 0] - 1) + 10 * (2 * w[0, 1] - 1))) < 1e-9


def test_contest_value_matches_paper_example():
    w = Fn.win_probability(OPS, np.array(5.9), np.array(7.7), 1.0)
    assert abs(float(w) - 0.142) < 1e-3
    assert abs(10 * (2 * float(w) - 1) + 7.2) < 0.05


def test_proposition_softmin_bounds():
    J = rng.normal(size=(50, 8))
    omega = rng.dirichlet(np.ones(8), size=50)
    for lam in (0.1, 1.0, 5.0, 25.0):
        J_lam = Fn.softmin_aggregate(OPS, J, lam, log_weights=np.log(omega))
        j_min = J.min(axis=1)
        arg = J.argmin(axis=1)
        mean = (omega * J).sum(axis=1)
        upper = np.minimum(mean, j_min + np.log(1.0 / omega[np.arange(50), arg]) / lam)
        assert np.all(J_lam >= j_min - 1e-9)
        assert np.all(J_lam <= upper + 1e-9)


def test_softmin_interpolates_between_mean_and_min():
    J = rng.normal(size=(1, 6))
    small = Fn.softmin_aggregate(OPS, J, 1e-4)
    large = Fn.softmin_aggregate(OPS, J, 200.0)
    assert abs(small[0] - J.mean()) < 1e-3
    assert abs(large[0] - J.min()) < 0.05
