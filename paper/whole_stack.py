"""Whole-stack row of the main table and of the split-variability table.

    python paper/whole_stack.py results/whole_stack

One stopping decision per sequence is taken over every slice of the stack, on a summary statistic
of the slice scores that each split chooses on its calibration units among the maximum, the 90th
and 75th percentiles, and the mean. The table gives saving and held-out violation as means over
the splits with 95% bootstrap intervals over held-out volumes or subjects, their 2.5th to 97.5th
percentile ranges, and the number of splits above alpha. The run takes about six minutes.
"""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from stopmri import config, evaluation, records
from stopmri.cli.evaluate import summarize

# Candidate statistics of the slice scores of a sequence. The first of equally good ones is chosen.
# A percentile is the next higher slice score, so on two or three slices it equals the maximum.
STATISTICS = {"maximum": np.max, "mean": np.mean,
              "75th percentile": partial(np.quantile, q=0.75, method="higher"),
              "90th percentile": partial(np.quantile, q=0.90, method="higher")}
RULES = {name: evaluation.sequential(statistic) for name, statistic in STATISTICS.items()}
INNER_SPLITS = 10


def stacks(table, dataset):
    """Cohort of the stack slices of one dataset, with probe-normalized scores.

    A slice whose noise-corrected reference power is not positive has no defined error and is left out.
    """
    return evaluation.cohort(table[table.signal_power > 0], dataset)


def select_statistic(calibration, seed, alpha=config.ALPHA):
    """Name of the statistic with the largest mean saving over inner splits of the calibration units."""
    saving = dict.fromkeys(RULES, 0.0)
    for split in evaluation.draw_splits(calibration, INNER_SPLITS, seed):
        for name, outcome in evaluation.evaluate(calibration, split, alpha, RULES).items():
            saving[name] += outcome.summary()["saving"]
    return max(saving, key=saving.get)


def stopping(data, splits=config.SPLITS, alpha=config.ALPHA, seed=config.SEED):
    """Selected statistic and held-out Outcome of every split, as two lists.

    Outcome.stop holds the stopping level of every held-out slice, and its entries follow the
    rows data[np.isin(data.unit, outcome.unit)].
    """
    statistics, outcomes = [], []
    for number, split in enumerate(evaluation.draw_splits(data, splits, seed)):
        calibration = data[np.isin(data.unit, split.calibration)]
        # The paper draws the inner splits of split k with seed 10,000 + k.
        name = select_statistic(calibration, 10_000 + number, alpha)
        statistics.append(name)
        outcomes.append(evaluation.evaluate(data, split, alpha, {name: RULES[name]})[name])
    return statistics, outcomes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="records of the whole stacks")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    p.add_argument("--out", type=Path, help="write the result of every split to this CSV file")
    args = p.parse_args(argv)

    table = records.read(args.records)
    results, rows = [], {}
    for dataset in sorted(table.dataset.unique()):
        data = stacks(table, dataset)
        statistics, outcomes = stopping(data, args.splits, args.alpha)
        result = pd.DataFrame([outcome.summary() for outcome in outcomes]).assign(statistic=statistics)
        # (seed, 10, number of the dataset) is the random stream behind the paper's intervals.
        interval = evaluation.bootstrap(data, outcomes, (config.SEED, 10, list(config.LEVELS).index(dataset)))
        rows[dataset] = dict(units=len(np.unique(data.unit)), slices=len(data),
                             **summarize(result, interval, args.alpha))
        results.append(result.assign(dataset=dataset, split=result.index))
    if args.out:
        pd.concat(results, ignore_index=True).to_csv(args.out, index=False)
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
