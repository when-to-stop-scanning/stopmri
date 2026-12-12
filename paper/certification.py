"""Independent fitting, calibration and evaluation of reconstruction-only stopping.

    python paper/certification.py results/central

Units are split 20%/40%/40%. The first part fits the quality targets, the score maps and an
ordered list of candidate policies, the second certifies one of them with Learn then Test at
level delta, and the third measures its risk and cost. The fixed comparator is certified in the
same way. The table gives the fraction of splits with a certificate, risks and costs averaged
over the certified splits, and the saving with its 2.5th to 97.5th percentile range.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import binom

from stopmri import config, evaluation, records
from stopmri.calibration import cheapest_mixture, fit_score_maps, predict_scores, stopping_level, unit_mean

DATASETS = {"fastmri": "fastMRI", "m4raw": "M4Raw"}
ALPHAS = (0.05, 0.10)
SEED = 1729    # seed of the three-way splits in the paper


def p_values(risk, n, alpha):
    """Hoeffding-Bentkus p-values for the hypotheses that the risk exceeds alpha, from n units."""
    capped = np.minimum(risk, alpha)
    hoeffding = np.exp(-n * (rel_entr(capped, alpha) + rel_entr(1 - capped, 1 - alpha)))
    bentkus = np.e * binom.cdf(np.ceil(n * risk), n, alpha)
    return np.minimum(hoeffding, bentkus)


def certified(calibration, test, n, alpha, delta):
    """Test risk and cost of the cheapest certified candidate, or NaN without a certificate.

    `calibration` and `test` hold the risk and the cost of every candidate. The candidates are
    tested in their order on the calibration risks until the first p-value above delta.
    """
    risk, cost = calibration
    failed = np.flatnonzero(p_values(risk, n, alpha) > delta)
    count = failed[0] if len(failed) else len(risk)
    if count == 0:
        return np.nan, np.nan
    chosen = np.argmin(cost[:count])
    return test[0][chosen], test[1][chosen]


def by_contrast(data):
    return {contrast: data[data.contrast == contrast] for contrast in np.unique(data.contrast)}


def scaled(data, targets):
    """Errors divided by the quality target of their contrast, so a violation is an error above 1."""
    return replace(data, error=data.error / np.array([targets[c] for c in data.contrast])[:, None])


def predict(maps, data):
    """Scores of every slice from the maps of its contrast."""
    scores = np.full(data.error.shape, np.inf)
    for contrast, level_maps in maps.items():
        rows = data.contrast == contrast
        scores[rows] = predict_scores(level_maps, data.features[rows])
    return scores


def candidate_thresholds(scores):
    """Thresholds in the order of testing: the maximum acquisition, then 201 quantiles of the scores."""
    quantiles = np.unique(np.quantile(scores[np.isfinite(scores)], np.linspace(0, 1, 201)))
    return np.r_[-np.inf, quantiles, np.inf]


def adaptive_curve(data, scores, thresholds):
    """Risk and cost on `data` of stopping at each threshold."""
    stops = np.stack([stopping_level(scores, threshold) for threshold in thresholds], axis=1)
    risk = unit_mean(np.take_along_axis(data.error, stops, axis=1) > 1, data.unit)
    cost = unit_mean(np.take_along_axis(data.cost, stops, axis=1), data.unit)
    return risk, cost


def fixed_candidates(fit):
    """Randomized fixed protocols in the order of testing.

    For each of 201 risk budgets every contrast takes its cheapest two-level mixture on the
    fitting units. The list starts at the maximum acquisition and moves from each distinct
    protocol to the next in ten equal steps. Returns level probabilities (candidates, contrasts, levels).
    """
    groups = by_contrast(fit).values()
    curves = [(unit_mean(g.cost[:, 1:], g.unit), unit_mean(g.error[:, 1:] > 1, g.unit)) for g in groups]
    maximum = np.zeros((len(curves), fit.error.shape[1]))
    maximum[:, -1] = 1
    protocols = [maximum]
    for budget in np.linspace(0, 1, 201):
        protocol = np.zeros_like(maximum)
        for c, (cost, risk) in enumerate(curves):
            i, j, weight = cheapest_mixture(cost, risk, budget)
            protocol[c, i + 1] += weight
            protocol[c, j + 1] += 1 - weight
        if not np.array_equal(protocol, protocols[-1]):
            protocols.append(protocol)
    steps = np.linspace(0.1, 1.0, 10)[:, None, None]
    paths = [(1 - steps) * start + steps * end for start, end in zip(protocols[:-1], protocols[1:])]
    return np.concatenate([maximum[None], *paths])


def fixed_curve(data, candidates):
    """Expected risk and cost on `data` of each candidate protocol.

    A protocol draws the level at random. Its expected unit mean is the sum over contrasts and
    levels of the level probability times what the slices of that contrast add to the unit mean.
    """
    def shares(values):
        return np.array([unit_mean(values * (data.contrast == c)[:, None], data.unit)
                         for c in np.unique(data.contrast)])
    risk = np.einsum("kcl,cl->k", candidates, shares(data.error > 1))
    cost = np.einsum("kcl,cl->k", candidates, shares(data.cost))
    return risk, cost


def evaluate(data, splits=config.SPLITS, delta=0.05, seed=SEED):
    """One row per split and alpha. Risk and cost are NaN where the policy has no certificate."""
    units = np.unique(data.unit)
    sizes = [round(0.2 * len(units)), round(0.4 * len(units))]
    rng = np.random.default_rng(seed)
    rows = []
    for number in range(splits):
        parts = np.split(rng.permutation(units), np.cumsum(sizes))
        fit, calibration, test = (data[np.isin(data.unit, part)] for part in parts)
        targets = {c: evaluation.quality_target(group) for c, group in by_contrast(fit).items()}
        fit, calibration, test = (scaled(part, targets) for part in (fit, calibration, test))
        n = len(parts[1])

        maps = {c: fit_score_maps(group.features, group.error) for c, group in by_contrast(fit).items()}
        thresholds = candidate_thresholds(predict(maps, fit))
        adaptive = [adaptive_curve(part, predict(maps, part), thresholds) for part in (calibration, test)]
        candidates = fixed_candidates(fit)
        fixed = [fixed_curve(part, candidates) for part in (calibration, test)]

        for alpha in ALPHAS:
            risk, cost = certified(*adaptive, n, alpha, delta)
            fixed_risk, fixed_cost = certified(*fixed, n, alpha, delta)
            rows.append(dict(split=number, alpha=alpha, risk=risk, cost=cost, fixed_risk=fixed_risk,
                             fixed_cost=fixed_cost, full_cost=unit_mean(test.cost[:, -1], test.unit),
                             units="/".join(str(len(part)) for part in parts)))
    return pd.DataFrame(rows)


def summarize(results):
    def row(block):
        saving = 1 - block.cost / block.fixed_cost
        low, high = saving.quantile([0.025, 0.975])
        # A policy without a certificate acquires everything.
        fallback = 1 - block.cost.fillna(block.full_cost) / block.fixed_cost.fillna(block.full_cost)
        return pd.Series({
            ("", "Units"): block.units.iloc[0],
            ("", "Cert. (%)"): f"{100 * block.risk.notna().mean():.1f}",
            ("Adaptive", "Risk (%)"): f"{100 * block.risk.mean():.2f}",
            ("Adaptive", "Cost"): f"{block.cost.mean():.3f}",
            ("Fixed", "Risk (%)"): f"{100 * block.fixed_risk.mean():.2f}",
            ("Fixed", "Cost"): f"{block.fixed_cost.mean():.3f}",
            ("Saving (%)", "certified"): f"{100 * saving.mean():.1f} ({100 * low:.1f}--{100 * high:.1f})",
            ("Saving (%)", "failures as full acquisition"): f"{100 * fallback.mean():.1f}",
        })
    table = results.groupby(["dataset", "alpha"], sort=False).apply(row).rename_axis(["Cohort", "alpha"])
    return table.rename(index=lambda alpha: f"{100 * alpha:g}%", level="alpha")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="records of the central slices")
    p.add_argument("--delta", type=float, default=0.05, help="allowed probability of a false certificate")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    p.add_argument("--out", type=Path, help="write the result of every split to this CSV file")
    args = p.parse_args(argv)

    table = records.read(args.records)
    results = []
    for dataset, name in DATASETS.items():
        result = evaluate(evaluation.cohort(table, dataset), args.splits, args.delta)
        results.append(result.assign(dataset=name))
    results = pd.concat(results, ignore_index=True)
    if args.out:
        results.to_csv(args.out, index=False)
    print(summarize(results).to_string())


if __name__ == "__main__":
    main()
