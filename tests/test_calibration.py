import numpy as np

from stopmri.calibration import (ScoreMap, calibrate_threshold, cheapest_mixture, isotonic, risk_budget,
                                 share, stopping_level, unit_mean)


def test_unit_mean_weights_units_equally():
    assert unit_mean([1, 1, 1, 0], ["a", "a", "a", "b"]) == 0.5


def test_isotonic_pools_violators():
    assert isotonic([1, 3, 2, 4]).tolist() == [1, 2.5, 2.5, 4]


def test_score_map_is_monotone_in_a_single_feature():
    rng = np.random.default_rng(0)
    feature = rng.normal(size=(200, 1))
    error = np.exp(feature[:, 0] + 0.3 * rng.normal(size=200))
    score = ScoreMap().fit(feature, error)(np.linspace(-2, 2, 50)[:, None])
    assert (np.diff(score) >= 0).all()


def test_stopping_level_skips_the_probe_and_falls_back_to_the_last_level():
    scores = np.array([[0.0, 0.9, 0.4, 0.1],
                       [0.0, 0.9, 0.8, 0.7],
                       [0.0, np.inf, np.inf, np.inf]])
    assert stopping_level(scores, 0.5).tolist() == [2, 3, 3]


def test_shared_decision_uses_the_worst_slice():
    scores = np.array([[0.0, 0.2], [0.0, 0.6], [0.0, 0.1]])
    assert share(scores, np.array([0, 0, 1]))[:, 1].tolist() == [0.6, 0.6, 0.1]


def test_threshold_keeps_the_calibration_risk_within_the_budget():
    rng = np.random.default_rng(1)
    units = np.repeat(np.arange(100), 2)
    error = np.sort(rng.lognormal(size=(200, 5)), axis=1)[:, ::-1] * 0.6
    scores = error * rng.lognormal(sigma=0.3, size=error.shape)
    threshold = calibrate_threshold(scores, error, units, alpha=0.1)
    stop = stopping_level(scores, threshold)
    risk = unit_mean(error[np.arange(200), stop] > 1, units)
    assert np.isfinite(threshold) and risk <= risk_budget(100, 0.1)
    assert stop.mean() < 4


def test_threshold_is_minus_infinity_when_the_last_level_misses_the_target():
    error = np.full((20, 3), 2.0)
    assert calibrate_threshold(np.ones((20, 3)), error, np.arange(20), alpha=0.1) == -np.inf


def test_cheapest_mixture_spends_the_whole_risk_budget():
    cost, risk = np.array([0.25, 0.5, 1.0]), np.array([0.3, 0.1, 0.0])
    i, j, weight = cheapest_mixture(cost, risk, budget=0.05)
    assert (i, j) == (1, 2) and np.isclose(weight, 0.5)
    assert np.isclose(weight * risk[i] + (1 - weight) * risk[j], 0.05)
