"""Paired evaluation: calibrate on half of the units, test on the other half."""
from dataclasses import dataclass, fields, replace

import numpy as np

from . import config
from .calibration import (calibrate_threshold, cross_fitted_scores, fit_score_maps, fixed_protocol,
                          predict_scores, share, stopping_level, unit_mean)


@dataclass
class Cohort:
    """Records as arrays, one row per slice and one column per level (column 0 is the probe)."""
    unit: np.ndarray       # volume (fastMRI) or subject (M4Raw); units are independent
    contrast: np.ndarray   # targets, score maps and thresholds are fitted per contrast
    sequence: np.ndarray   # the slices of one sequence share a stopping decision
    error: np.ndarray      # (slices, levels)
    cost: np.ndarray       # (slices, levels)
    features: np.ndarray   # (slices, levels, features), log of the stopping scores
    target_level: int      # column whose median error defines the quality target
    # Filled in by `replay` for the calibration and held-out slices of one contrast.
    scores: np.ndarray = None   # (slices, levels), predicted error in units of the target
    fold: np.ndarray = None     # cross-fitting fold of every calibration slice

    def __getitem__(self, rows):
        arrays = {f.name: getattr(self, f.name)[rows] for f in fields(self)
                  if isinstance(getattr(self, f.name), np.ndarray)}
        return replace(self, **arrays)

    def __len__(self):
        return len(self.unit)


def per_level(table, dataset, columns):
    """Record columns of one dataset as arrays (slices, levels), slices in the row order of `cohort`."""
    levels = list(config.LEVELS[dataset])
    wide = table[table.dataset == dataset].pivot(index=["unit", "acquisition", "slice"], columns="level")
    return wide.index.to_frame(index=False), [wide[column][levels].to_numpy() for column in columns]


def cohort(table, dataset, scores=("spread", "change"), error="error"):
    """Arrange the records of one dataset as a Cohort."""
    index, (contrast, cost, error, *features) = per_level(table, dataset, ["contrast", "cost", error, *scores])
    features = np.stack(features, axis=2).astype(float)
    return Cohort(unit=index.unit.to_numpy(str), contrast=contrast[:, 0].astype(str),
                  sequence=index.groupby(["unit", "acquisition"]).ngroup().to_numpy(),
                  error=error.astype(float), cost=cost.astype(float),
                  features=np.log(np.clip(features, 1e-12, None)),
                  target_level=config.LEVELS[dataset].index(config.TARGET_LEVEL[dataset]))


@dataclass
class Split:
    calibration: np.ndarray   # units used for calibration; the others are held out
    fold: dict                # contrast -> {unit: cross-fitting fold}


def draw_folds(units, rng, folds=5):
    """Assign every unit to one of `folds` cross-fitting folds of equal size."""
    return dict(zip(rng.permutation(units), np.arange(len(units)) % min(folds, len(units))))


def draw_splits(data, count=config.SPLITS, seed=config.SEED):
    """Random halves of the units, each with cross-fitting folds for every contrast."""
    units = np.unique(data.unit)
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(count):
        calibration = np.sort(rng.choice(units, max(1, round(0.5 * len(units))), replace=False))
        fold_rng = np.random.default_rng(int(rng.integers(0, np.iinfo(np.uint32).max)))
        fold = {}
        for contrast in np.unique(data.contrast):
            members = np.unique(data.unit[(data.contrast == contrast) & np.isin(data.unit, calibration)])
            if len(members):
                fold[contrast] = draw_folds(members, fold_rng)
        splits.append(Split(calibration, fold))
    return splits


def resample(data, rng):
    """Bootstrap sample of the units. Every draw counts as a unit of its own."""
    units = np.unique(data.unit)
    drawn = rng.choice(units, len(units), replace=True)
    rows = [np.flatnonzero(data.unit == unit) for unit in drawn]
    names = [f"{unit}#{number}" for number, unit in enumerate(drawn)]
    return replace(data[np.concatenate(rows)], unit=np.repeat(names, [len(r) for r in rows]))


def quality_target(data):
    """Median error at the target level, raised until the maximum acquisition meets it on 97.5% of slices."""
    return max(float(np.median(data.error[:, data.target_level])),
               float(np.quantile(data.error[:, -1], 0.975)), 1e-9)


def sequential(statistic=None):
    """The stopping rule of the paper: stop at the first level whose score is at most a threshold.

    A rule takes the calibration and the held-out slices of one contrast, with errors in units
    of the quality target and scores attached, and returns the stopping level of every held-out
    slice. With a `statistic` such as np.max, the slices of a sequence share one decision on
    that summary of their scores.
    """
    def rule(train, test, alpha):
        scores = [s.scores if statistic is None else share(s.scores, s.sequence, statistic) for s in (train, test)]
        threshold = calibrate_threshold(scores[0], train.error, train.unit, alpha)
        return stopping_level(scores[1], threshold)
    return rule


RULES = {"slice": sequential(), "shared": sequential(np.max)}


@dataclass
class Outcome:
    """Result of one rule on the held-out slices, one entry per slice."""
    unit: np.ndarray
    stop: np.ndarray              # stopping level (column index) of the rule
    violation: np.ndarray
    cost: np.ndarray
    fixed_violation: np.ndarray   # expectations under the fixed two-level mixture
    fixed_cost: np.ndarray
    fixed_levels: np.ndarray      # (slices, 2) levels of the mixture
    fixed_weight: np.ndarray      # probability of the first of the two
    target: np.ndarray            # quality target of the slice's contrast

    def summary(self):
        mean = {name: unit_mean(getattr(self, name), self.unit)
                for name in ("violation", "cost", "fixed_violation", "fixed_cost")}
        return dict(mean, saving=1 - mean["cost"] / mean["fixed_cost"])


def replay(calibration, held_out, folds, alpha=config.ALPHA, rules=RULES):
    """Calibrate on one cohort and replay stopping rules on another. Returns {name: Outcome}.

    Each contrast has its own quality target, score maps, calibration and fixed comparator.
    `folds` maps a contrast to the cross-fitting fold of each of its calibration units.
    """
    n, last = len(held_out), held_out.error.shape[1] - 1
    stop = {name: np.full(n, last) for name in rules}
    error, target = np.zeros(held_out.error.shape), np.zeros(n)
    levels, weight = np.full((n, 2), last), np.ones(n)
    targets = {c: quality_target(calibration[calibration.contrast == c]) for c in folds}

    for contrast in np.unique(held_out.contrast):
        rows = held_out.contrast == contrast
        # Without calibration units a contrast is acquired in full and judged by the median target.
        target[rows] = targets.get(contrast, np.median(list(targets.values())))
        error[rows] = held_out.error[rows] / target[rows, None]
        if contrast not in folds:
            continue
        train = calibration[calibration.contrast == contrast]
        fold = np.array([folds[contrast][u] for u in train.unit])
        train = replace(train, error=train.error / targets[contrast], fold=fold)
        train = replace(train, scores=cross_fitted_scores(train.features, train.error, fold))
        maps = fit_score_maps(train.features, train.error)
        test = replace(held_out[rows], error=error[rows], scores=predict_scores(maps, held_out.features[rows]))
        i, j, weight[rows] = fixed_protocol(train.error, train.cost, train.unit, alpha)
        levels[rows] = i, j
        for name, rule in rules.items():
            stop[name][rows] = rule(train, test, alpha)

    each, (i, j) = np.arange(n), levels.T
    fixed_violation = weight * (error[each, i] > 1) + (1 - weight) * (error[each, j] > 1)
    fixed_cost = weight * held_out.cost[each, i] + (1 - weight) * held_out.cost[each, j]
    return {name: Outcome(held_out.unit, level, (error[each, level] > 1).astype(float), held_out.cost[each, level],
                          fixed_violation, fixed_cost, levels, weight, target)
            for name, level in stop.items()}


def evaluate(data, split, alpha=config.ALPHA, rules=RULES):
    """Calibrate on the calibration units of `split` and replay the rules on the held-out units."""
    calibration = np.isin(data.unit, split.calibration)
    return replay(data[calibration], data[~calibration], split.fold, alpha, rules)


def bootstrap(data, outcomes, stream, draws=2000):
    """95% intervals of the mean saving and violation over splits, from resampled held-out units.

    `outcomes` holds the Outcome of one policy on every split, and calibration stays as it is.
    A draw resamples the units with replacement, each among the units with the same contrasts,
    and every split averages its held-out units weighted by their copies in the draw. Draw b
    uses the random generator seeded with (*stream, b). Returns {name: (low, high)}.
    """
    units = np.unique(data.unit)
    contrasts = np.array(["+".join(np.unique(data.contrast[data.unit == u])) for u in units])
    strata = [np.flatnonzero(contrasts == c) for c in np.unique(contrasts)]
    copies = np.zeros((draws, len(units)))
    for b in range(draws):
        rng = np.random.default_rng([*stream, b])
        for members in strata:
            copies[b, members] = np.bincount(rng.choice(len(members), len(members)), minlength=len(members))

    held_out = np.zeros((len(outcomes), len(units)))
    mean = {name: np.zeros(held_out.shape) for name in ("violation", "cost", "fixed_cost")}
    for split, outcome in enumerate(outcomes):
        index = np.searchsorted(units, outcome.unit)
        slices = np.bincount(index, minlength=len(units))
        held_out[split] = slices > 0
        for name in mean:
            total = np.bincount(index, weights=getattr(outcome, name), minlength=len(units))
            mean[name][split] = total / np.maximum(slices, 1)
    violation, cost, fixed_cost = (copies @ mean[name].T / (copies @ held_out.T) for name in mean)
    return {"saving": np.quantile((1 - cost / fixed_cost).mean(axis=1), [0.025, 0.975]),
            "violation": np.quantile(violation.mean(axis=1), [0.025, 0.975])}
