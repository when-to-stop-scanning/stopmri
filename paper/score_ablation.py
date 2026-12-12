"""Score ablation: which scores feed the score map of the sequential stopping rule.

    python paper/score_ablation.py results/central

Every row uses probe-normalized scores, slice decisions and the same paired splits, and
changes only the features of the score map. For each dataset the table lists the held-out
violation, the saving against the optimized fixed protocol, and the number of splits whose
violation exceeds alpha.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from stopmri import config, evaluation, records

DATASETS = {"fastmri": "fastMRI", "m4raw": "M4Raw"}
LOG_FEATURES = ("spread", "change", "inverse_snr", "dc_residual")

# Rows of the table. The features enter the ridge regression in the order listed.
SCORES = {
    "SNR": ("inverse_snr",),
    "Spread": ("spread",),
    "Change": ("change",),
    "Reconstruction-only (sequential stopping)": ("spread", "change"),
    "  + trajectory": ("spread", "change", "previous_spread", "slope"),
    "All features": ("spread", "change", "inverse_snr", "dc_residual", "coils"),
}


def spread_slope(log_spread, log_cost):
    """Least-squares slope of log spread against log cost over the probe and the levels acquired so far."""
    slope = np.full(log_spread.shape, np.nan)
    for level in range(1, log_spread.shape[1]):
        x, y = log_cost[:, :level + 1], log_spread[:, :level + 1]
        x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        slope[:, level] = (x * y).sum(1) / (x ** 2).sum(1)
    return slope


def features(table, dataset):
    """The Cohort of one dataset and every feature of the ablation as an array (slices, levels).

    The scores, the inverse SNR and the data-consistency residual enter in log. The coil
    count and the slope enter linearly.
    """
    data = evaluation.cohort(table.assign(inverse_snr=1 / table.snr), dataset, LOG_FEATURES)
    _, (coils,) = evaluation.per_level(table, dataset, ["coils"])
    feature = dict(zip(LOG_FEATURES, np.moveaxis(data.features, 2, 0)), coils=coils)
    feature["previous_spread"] = np.pad(feature["spread"][:, :-1], ((0, 0), (1, 0)), constant_values=np.nan)
    feature["slope"] = spread_slope(feature["spread"], np.log(data.cost))
    return data, feature


def ablation(table, splits=config.SPLITS, alpha=config.ALPHA, seed=config.SEED):
    """One row per dataset, score set and split. Every score set sees the same splits and folds."""
    rule = {"slice": evaluation.sequential()}
    results = []
    for dataset in DATASETS:
        data, feature = features(table, dataset)
        halves = evaluation.draw_splits(data, splits, seed)
        for scores, names in SCORES.items():
            subset = replace(data, features=np.stack([feature[name] for name in names], axis=2))
            for number, split in enumerate(halves):
                outcome = evaluation.evaluate(subset, split, alpha, rule)["slice"]
                results.append(dict(dataset=dataset, scores=scores, split=number, **outcome.summary()))
    return pd.DataFrame(results)


def summarize(results, alpha=config.ALPHA):
    """Split means in percent and the number of splits whose violation exceeds alpha."""
    blocks = {}
    for dataset, name in DATASETS.items():
        by_scores = results[results.dataset == dataset].groupby("scores", sort=False)
        blocks[name] = pd.DataFrame({"Viol. (%)": 100 * by_scores.violation.mean(),
                                     "Saving (%)": 100 * by_scores.saving.mean(),
                                     "Splits": by_scores.violation.agg(lambda v: (v > alpha).sum())})
    return pd.concat(blocks, axis=1).rename_axis(None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="records of the central slices")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    p.add_argument("--out", type=Path, help="write the result of every split to this CSV file")
    args = p.parse_args(argv)

    results = ablation(records.read(args.records), args.splits, args.alpha)
    if args.out:
        results.to_csv(args.out, index=False)
    print(summarize(results, args.alpha).to_string(float_format="{:.1f}".format))


if __name__ == "__main__":
    main()
