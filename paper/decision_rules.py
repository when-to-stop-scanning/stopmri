"""Decision rules on the same probe-normalized reconstruction scores (Table 2 and its appendix extension).

    python paper/decision_rules.py results/central

Every rule uses the spread and change scores, cross-fitted maps, folds, splits, quality targets and
fixed comparator of sequential stopping, so that only the decision and the calibrated quantity
differ. For each dataset the table gives the held-out violation, the saving against the optimized
fixed protocol as the mean over splits with the 95% bootstrap interval of Table 1, and the number
of splits whose violation exceeds alpha. Decisions are taken per slice. The run takes about five
minutes, most of them for the learned continuation value.
"""
import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from stopmri import config, evaluation, records
from stopmri.calibration import (accepted, cross_fitted_scores, fit_score_maps, isotonic_fit, predict_scores,
                                 stopping_level)

DATASETS = {"fastmri": "fastMRI", "m4raw": "M4Raw"}


# Each rule takes the calibration slices and the held-out slices of one contrast and returns the
# level at which every held-out slice stops. Both arrive as a Cohort with the error in units of the
# quality target and the scores of sequential stopping. On the calibration side the scores are
# cross-fitted and `fold` holds the fold of every slice.

# The paper's policy. After each increment the slice stops at the first level whose score is at
# most the threshold, and the threshold is calibrated on the stopping-time risk.
sequential = evaluation.sequential()


def one_shot(train, test, alpha):
    """The slice commits once, after the first increment, to the cheapest level predicted to pass.

    The spread and change at the first level predict the error at that level and at every later
    level through the same monotone maps, and one threshold on the prediction is calibrated.
    """
    first, first_test = (np.broadcast_to(s.features[:, [1]], s.features.shape) for s in (train, test))
    train = replace(train, scores=cross_fitted_scores(first, train.error, train.fold))
    test = replace(test, scores=predict_scores(fit_score_maps(first, train.error), first_test))
    return sequential(train, test, alpha)


def level_thresholds(train, beta):
    """One threshold per level, each calibrated on the risk of its own level.

    It is the largest score for which the n calibration slices accepted at the level contain
    k violations with (k + 1) / (n + 1) <= beta.
    """
    thresholds = np.full(train.scores.shape[1], -np.inf)
    for level in range(1, len(thresholds) - 1):
        order = np.argsort(train.scores[:, level], kind="stable")
        violations = np.cumsum(train.error[order, level] > 1)
        passing = np.flatnonzero((violations + 1) / (np.arange(len(order)) + 2) <= beta)
        if len(passing):
            thresholds[level] = train.scores[order[passing[-1]], level]
    return thresholds


def level_wise(train, test, alpha):
    """A cascade of per-level thresholds that stops at the first acceptance.

    Each threshold is calibrated at alpha on its own level, so the stopping-time risk is not controlled.
    """
    return stopping_level(test.scores, level_thresholds(train, alpha))


def joint_cascade(train, test, alpha):
    """The level-wise cascade with its thresholds computed at a common level beta in place of alpha.

    Beta is the calibrated quantity. It is scanned upward to 2 alpha and set to the last value
    before the stopping-time risk first fails the calibration criterion.
    """
    decisions = train.scores.shape[1] - 2
    thresholds = np.full(train.scores.shape[1], -np.inf)
    # The scan starts at beta = 0, the maximum acquisition.
    for beta in np.r_[0.0, np.geomspace(alpha / (4 * decisions), 2 * alpha, 24)]:
        candidate = level_thresholds(train, beta)
        if not accepted(stopping_level(train.scores, candidate), train.error, train.unit, alpha):
            break
        thresholds = candidate
    return stopping_level(test.scores, thresholds)


def early_features(slices):
    """What is known about every slice after the first increment.

    Log spread, log change, log probe spread, and the slope of log spread against log cost.
    """
    spread, cost = slices.features[:, :2, 0], np.log(slices.cost[:, :2])
    slope = (spread[:, 1] - spread[:, 0]) / (cost[:, 1] - cost[:, 0])
    return np.column_stack([slices.features[:, 1], spread[:, 0], slope])


def ridge(x, y, penalty=1.0):
    """Ridge regression of y on standardized x, returned as a function of new x."""
    mean, scale, p = x.mean(0), x.std(0) + 1e-9, x.shape[1]
    design = np.vstack([(x - mean) / scale, np.sqrt(penalty) * np.eye(p)])
    weights = np.linalg.lstsq(design, np.r_[y - y.mean(), np.zeros(p)], rcond=None)[0]
    return lambda new: ((new - mean) / scale) @ weights + y.mean()


def stopping_time(train, test, alpha):
    """A single early prediction of the stopping level.

    After the first increment a ridge regression predicts the first acceptable level, and the
    slice stops at the ceiling of the prediction plus an offset. The offset is the calibrated
    quantity, scanned downward from the maximum acquisition until the criterion first fails.
    """
    last = train.error.shape[1] - 1
    x, first_acceptable = early_features(train), stopping_level(train.error, 1.0)
    predicted = np.empty(len(x))
    for f in np.unique(train.fold):
        held_out = train.fold == f
        predicted[held_out] = ridge(x[~held_out], first_acceptable[~held_out])(x[held_out])

    def stop(prediction, offset):
        # The margin keeps a sum that lands on a level, up to rounding error, at that level.
        return np.clip(np.ceil(prediction + offset - 1e-9), 1, last).astype(int)

    offset = np.inf
    for candidate in np.r_[np.inf, np.round(np.arange(last, -last - 1e-9, -0.1), 6)]:
        if not accepted(stop(predicted, candidate), train.error, train.unit, alpha):
            break
        offset = candidate
    return stop(ridge(x, first_acceptable)(early_features(test)), offset)


def cost_aware(train, test, alpha):
    """The threshold of sequential stopping, scaled at each level by the cost of the next increment.

    The slice stops when its score is at most the threshold times the cost of the next increment
    relative to the mean increment.
    """
    increment = np.diff(train.cost.mean(axis=0))
    increment = np.r_[increment, increment[-1]]    # the maximum acquisition reuses the last increment
    weight = increment / increment[1:].mean()
    train, test = (replace(s, scores=s.scores / weight) for s in (train, test))
    return sequential(train, test, alpha)


def violation_probability(scores, error):
    """Probability of a violation as a function of the score at one level.

    It is the empirical distribution of the residuals log error - log score, evaluated at the
    score. The noise-corrected error can be negative, and such slices have no residual.
    """
    positive = error > 0
    if not positive.any():
        return lambda z: np.zeros(len(z))
    residual = np.sort(np.log(error[positive]) - np.log(scores[positive]))
    return lambda z: 1.0 - np.searchsorted(residual, -np.log(z), side="right") / len(residual)


def backward_induction(scores, error, cost, penalty):
    """Stopping rule that minimizes the expected cost plus `penalty` for a violation.

    Stopping at a level costs its mean cost plus the penalty times the violation probability.
    Continuing costs what the rule incurs from the next level onward, estimated by an isotonic
    regression on the score. A slice stops at the first level where stopping costs at most as much
    as continuing. Returns the rule as a function from scores to stopping levels.
    """
    last = scores.shape[1] - 1
    mean_cost = cost.mean(axis=0)
    violation = {k: violation_probability(scores[:, k], error[:, k]) for k in range(1, last + 1)}
    continuing = {}

    def excess(z, level):
        return mean_cost[level] + penalty * violation[level](z) - np.interp(z, *continuing[level])

    incurred = cost[:, last] + penalty * violation[last](scores[:, last])
    for level in range(last - 1, 0, -1):
        z = scores[:, level]
        continuing[level] = isotonic_fit(z, incurred)
        incurred = np.where(excess(z, level) <= 0, cost[:, level] + penalty * violation[level](z), incurred)

    def rule(new):
        stopping_minus_continuing = np.full(new.shape, np.inf)
        for level in continuing:
            stopping_minus_continuing[:, level] = excess(new[:, level], level)
        return stopping_level(stopping_minus_continuing, 0.0)
    return rule


def continuation_value(train, test, alpha, seeds):
    """Optimal stopping by backward induction with a learned continuation value.

    The penalty for a violation is the calibrated quantity. It is scanned from conservative to
    aggressive until the calibration criterion first fails and refined by bisection. The rule of
    a calibration slice is fitted without its fold, on scores cross-fitted among the other slices.
    `seeds` gives for every contrast the seed that draws the folds of this inner cross-fitting.
    """
    maximum = train.error.shape[1] - 1
    rng = np.random.default_rng(seeds[train.contrast[0]])
    inner_scores = {}
    for f in np.unique(train.fold):
        rest = train.fold != f
        fold = evaluation.draw_folds(np.unique(train.unit[rest]), rng)
        inner_scores[f] = cross_fitted_scores(train.features[rest], train.error[rest],
                                              np.array([fold[u] for u in train.unit[rest]]))

    def stop(penalty):
        level = np.empty(len(train), int)
        for f, scores in inner_scores.items():
            rest = train.fold != f
            rule = backward_induction(scores, train.error[rest], train.cost[rest], penalty)
            level[~rest] = rule(train.scores[~rest])
        return level

    kept = failed = None
    if accepted(np.full(len(train), maximum), train.error, train.unit, alpha):
        for penalty in np.geomspace(0.02, 500.0, 40)[::-1]:
            if not accepted(stop(penalty), train.error, train.unit, alpha):
                failed = penalty
                break
            kept = penalty
    if kept is None:
        return np.full(len(test), maximum)
    if failed is not None:
        for _ in range(6):
            middle = np.sqrt(kept * failed)
            if accepted(stop(middle), train.error, train.unit, alpha):
                kept = middle
            else:
                failed = middle
    return backward_induction(train.scores, train.error, train.cost, kept)(test.scores)


# Rows of the table. The learned continuation value follows them in `compare`, which seeds it per split.
RULES = {
    "Sequential stopping": sequential,
    "One-shot after first increment": one_shot,
    "Level-wise cascade": level_wise,
    "Level-wise cascade, jointly calibrated": joint_cascade,
    "Stopping-time prediction": stopping_time,
    "Cost-aware threshold": cost_aware,
}


def compare(table, splits=config.SPLITS, alpha=config.ALPHA, seed=config.SEED):
    """Results with one row per dataset, rule and split, and the bootstrap intervals of every rule.

    A row holds the held-out violation and cost of the rule and of the fixed protocol, and the saving.
    The intervals are {(dataset, rule): intervals of evaluation.bootstrap}.
    """
    # Slices with equal scores are ranked in row order by three of the rules. The paper's runs
    # ordered the slices of a sequence by their index as text, and this keeps that order.
    table = table.assign(slice=table.slice.astype(str))
    rows, intervals = [], {}
    for dataset in sorted(table.dataset.unique()):
        data = evaluation.cohort(table, dataset)
        outcomes = []
        for number, split in enumerate(evaluation.draw_splits(data, splits, seed)):
            # The paper seeded the inner folds of the learned continuation value with the number of
            # the split and the position of the contrast among the held-out contrasts.
            held_out = np.unique(data.contrast[~np.isin(data.unit, split.calibration)])
            seeds = {contrast: (seed, number, position) for position, contrast in enumerate(held_out)}
            rules = {**RULES, "Learned continuation value": partial(continuation_value, seeds=seeds)}
            outcomes.append(evaluation.evaluate(data, split, alpha, rules))
        # (seed, 9, number of the dataset) is the random stream behind the intervals of Table 1.
        stream = seed, 9, list(config.LEVELS).index(dataset)
        for rule in outcomes[0]:
            policy = [outcome[rule] for outcome in outcomes]
            rows += [dict(dataset=dataset, rule=rule, split=number, **outcome.summary())
                     for number, outcome in enumerate(policy)]
            intervals[dataset, rule] = evaluation.bootstrap(data, policy, stream)
    return pd.DataFrame(rows), intervals


def summarize(results, intervals, alpha=config.ALPHA):
    blocks = {}
    for dataset in results.dataset.unique():
        rows = {}
        for rule, block in results[results.dataset == dataset].groupby("rule", sort=False):
            low, high = 100 * intervals[dataset, rule]["saving"]
            rows[rule] = {"Viol. (%)": f"{100 * block.violation.mean():.1f}",
                          "Saving (%)": f"{100 * block.saving.mean():.1f}  [{low:.1f}, {high:.1f}]",
                          "Splits": f"{(block.violation > alpha).sum()}"}
        blocks[DATASETS[dataset]] = pd.DataFrame(rows).T
    return pd.concat(blocks, axis=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="records of the central slices")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    p.add_argument("--out", type=Path, help="write the result of every split to this CSV file")
    args = p.parse_args(argv)

    results, intervals = compare(records.read(args.records), args.splits, args.alpha)
    if args.out:
        results.to_csv(args.out, index=False)
    print(summarize(results, intervals, args.alpha).to_string())


if __name__ == "__main__":
    main()
