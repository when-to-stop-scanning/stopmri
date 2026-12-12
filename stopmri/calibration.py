"""Calibration of the stopping rule: score maps, the threshold, and the fixed comparator.

Arrays hold one row per slice and one column per acquisition level, cheapest first.
Column 0 is the probe, which is never a stopping level, and the last column is the
maximum acquisition, which always is.
"""
import math

import numpy as np


def unit_mean(values, units):
    """Mean within each unit and then over units, so each volume or subject counts once."""
    values = np.asarray(values, float)
    if values.ndim == 2:
        return np.array([unit_mean(column, units) for column in values.T])
    _, index = np.unique(units, return_inverse=True)
    return float(np.mean(np.bincount(index, weights=values) / np.bincount(index)))


def risk_budget(n, alpha):
    """Largest mean loss of n calibration units that satisfies (n * risk + 1) / (n + 1) <= alpha."""
    return (alpha * (n + 1) - 1) / n


def isotonic(y):
    """Increasing sequence closest to y in least squares (pool-adjacent-violators algorithm)."""
    values, counts = [], []
    for v in np.asarray(y, float):
        values.append(v)
        counts.append(1)
        # Two neighbouring blocks that decrease are merged into their mean.
        while len(values) > 1 and values[-2] > values[-1]:
            last, n = values.pop(), counts.pop()
            values[-1] = (values[-1] * counts[-1] + last * n) / (counts[-1] + n)
            counts[-1] += n
    return np.repeat(values, counts)


def isotonic_fit(x, y):
    """Isotonic regression of y on x as (knots, values), to be interpolated with np.interp."""
    order = np.argsort(x, kind="stable")
    fitted = isotonic(y[order])
    knots, position = np.unique(x[order], return_inverse=True)
    return knots, np.bincount(position, weights=fitted) / np.bincount(position)


class ScoreMap:
    """Monotone map from the features of one level to the predicted error.

    Standardized ridge regression of the log error combines the features into one
    number, and isotonic regression maps that number to the error. A single feature
    skips the regression and keeps whichever direction fits better.
    """

    def __init__(self, penalty=1.0):
        self.penalty = penalty

    def fit(self, features, error):
        keep = np.all(np.isfinite(features), axis=1) & np.isfinite(error)
        x, y = features[keep], error[keep]
        positive = y[y > 0]
        floor = max(1e-7, 0.01 * float(np.median(positive))) if len(positive) else 1e-7
        y = np.maximum(y, floor)
        self.mean, self.scale = x.mean(0), x.std(0) + 1e-9
        z = (x - self.mean) / self.scale
        p = z.shape[1]
        if p == 1 or len(y) < 3 * p:
            self.weights = np.zeros(p)
            self.weights[0] = 1.0
            if len(y) >= 8:
                misfit = []
                for sign in (1.0, -1.0):
                    order = np.argsort(sign * z[:, 0], kind="stable")
                    misfit.append(float(((isotonic(y[order]) - y[order]) ** 2).sum()))
                self.weights[0] = 1.0 if misfit[0] <= misfit[1] else -1.0
        else:
            log_error = np.log(y)
            design = np.vstack([z, math.sqrt(self.penalty) * np.eye(p)])
            response = np.concatenate([log_error - log_error.mean(), np.zeros(p)])
            self.weights = np.linalg.lstsq(design, response, rcond=None)[0]
            if not np.any(self.weights):
                self.weights[0] = 1.0
        self.knots, self.values = isotonic_fit(z @ self.weights, y)
        return self

    def __call__(self, features):
        index = ((features - self.mean) / self.scale) @ self.weights
        if len(self.knots) > 1:
            score = np.interp(index, self.knots, self.values)
        else:
            score = np.full(len(index), float(self.values[0]) if len(self.values) else np.inf)
        score[~np.isfinite(index)] = np.inf
        return score


def fit_score_maps(features, error):
    """One map per stopping level from features (slices, levels, features) and error (slices, levels)."""
    return [ScoreMap().fit(features[:, level], error[:, level]) for level in range(1, error.shape[1])]


def predict_scores(maps, features):
    """Scores (slices, levels). The probe column is infinite."""
    scores = np.full(features.shape[:2], np.inf)
    for level, score_map in enumerate(maps, 1):
        scores[:, level] = score_map(features[:, level])
    return scores


def cross_fitted_scores(features, error, fold):
    """Score of every slice from maps fitted without the slices of its fold."""
    scores = np.full(error.shape, np.inf)
    for f in np.unique(fold):
        held_out = fold == f
        if (~held_out).sum() >= 3:
            scores[held_out] = predict_scores(fit_score_maps(features[~held_out], error[~held_out]), features[held_out])
    return scores


def share(scores, sequence, statistic=np.max):
    """Replace the scores of the slices of each sequence by one summary per level."""
    shared = np.empty_like(scores)
    for s in np.unique(sequence):
        rows = sequence == s
        shared[rows] = statistic(scores[rows], axis=0)
    return shared


def stopping_level(scores, threshold):
    """Index of the first stopping level whose score is finite and at most the threshold."""
    stop = np.isfinite(scores) & (scores <= threshold)
    stop[:, 0] = False
    stop[:, -1] = True
    return stop.argmax(axis=1)


def accepted(stop, error, units, alpha, target=1.0):
    """Whether slices that stop at the levels `stop` meet the calibration criterion
    (n * risk + 1) / (n + 1) <= alpha, with the risk as the mean loss of the n units."""
    risk = unit_mean(error[np.arange(len(stop)), stop] > target, units)
    return risk <= risk_budget(len(np.unique(units)), alpha) + 1e-12


def calibrate_threshold(scores, error, units, alpha, target=1.0):
    """Largest threshold reached before the calibration criterion first fails.

    Candidates are 301 quantiles of the scores, scanned upward from the maximum
    acquisition (a threshold of minus infinity).
    """
    finite = scores[np.isfinite(scores)]
    quantiles = np.unique(np.quantile(finite, np.linspace(0, 1, 301))) if finite.size else []
    threshold = -np.inf
    for candidate in np.r_[-np.inf, quantiles, np.inf]:
        if not accepted(stopping_level(scores, candidate), error, units, alpha, target):
            break
        threshold = float(candidate)
    return threshold


def cheapest_mixture(cost, risk, budget):
    """Cheapest random choice between two options whose expected risk meets the budget.

    Returns (i, j, weight): option i with probability `weight`, option j otherwise.
    Without a feasible choice it returns the last option.
    """
    last = len(cost) - 1
    best = (np.inf, last, last, 1.0)
    for i in range(len(cost)):
        if risk[i] <= budget and cost[i] < best[0]:
            best = (cost[i], i, i, 1.0)
        for j in range(len(cost)):
            if risk[i] > budget >= risk[j] and risk[i] != risk[j]:
                weight = (risk[j] - budget) / (risk[j] - risk[i])
                mixed = weight * cost[i] + (1 - weight) * cost[j]
                if mixed < best[0]:
                    best = (mixed, i, j, weight)
    return best[1:]


def fixed_protocol(error, cost, units, alpha, target=1.0):
    """Optimized fixed comparator: the cheapest mixture of two levels under the same criterion.

    Returns (i, j, weight) with level indices i and j.
    """
    risk = unit_mean(error[:, 1:] > target, units)
    mean_cost = unit_mean(cost[:, 1:], units)
    i, j, weight = cheapest_mixture(mean_cost, risk, risk_budget(len(np.unique(units)), alpha))
    return i + 1, j + 1, float(weight)
