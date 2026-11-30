import numpy as np

from conformal_nav.conformal import AdaptiveConformal, conformal_quantile, run_online, tube_scores


def test_tube_score_is_worst_normalised_horizon():
    errors = np.array([[1.0, 4.0], [3.0, 1.0]])
    np.testing.assert_allclose(tube_scores(errors, np.array([1.0, 2.0])), [2.0, 3.0])


def test_split_conformal_covers_exchangeable_data():
    rng = np.random.default_rng(0)
    q = conformal_quantile(rng.exponential(size=2000), alpha=0.1)
    coverage = np.mean(rng.exponential(size=20000) <= q)
    assert 0.89 <= coverage <= 0.92


def test_aci_recovers_coverage_under_shift():
    rng = np.random.default_rng(0)
    calib = rng.exponential(size=2000)
    shifted = 2.0 * rng.exponential(size=20000)  # errors double at test time
    q = conformal_quantile(calib, alpha=0.1)
    episode, frame = np.zeros(len(shifted), int), np.arange(len(shifted))
    q_online = run_online(AdaptiveConformal(calib, 0.1, gamma=0.01), shifted, episode, frame, delay=5)

    assert np.mean(shifted <= q) < 0.75                 # fixed radius under-covers
    assert abs(np.mean(shifted <= q_online) - 0.9) < 0.03  # ACI adapts back to the target


def test_online_updates_respect_delay():
    aci = AdaptiveConformal(np.arange(100.0), alpha=0.1, gamma=0.1)
    scores = np.full(3, 1e6)  # every prediction misses
    q = run_online(aci, scores, np.zeros(3, int), np.array([0, 1, 2]), delay=10)
    # No outcome is known within the delay window, so the quantile never changes.
    assert q[0] == q[1] == q[2]
