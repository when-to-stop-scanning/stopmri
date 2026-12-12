"""Calibrate the stopping rule on half of the units and test it on the other half.

    stopmri-evaluate results/central

For each dataset the command reports the saving against the optimized fixed protocol
and the held-out violation rate, as means over random splits with 95% bootstrap intervals
over the held-out units in brackets. Their 2.5th to 97.5th percentile ranges over the
splits and the number of splits whose violation exceeds alpha follow. Scores are
normalized by the probe, which a scanner can do, or by the reference image. Decisions
are taken per slice or shared by the slices of a sequence.
"""
import argparse
from pathlib import Path

import pandas as pd

from .. import config, evaluation, records

NORMALIZATIONS = {"reference": ("spread_ref", "change_ref"), "probe": ("spread", "change")}


def summarize(result, interval, alpha=config.ALPHA):
    """Table row of one policy from its result on every split and its bootstrap intervals."""
    def mean(name):
        return "{:.1f} [{:.1f}, {:.1f}]".format(100 * result[name].mean(), *100 * interval[name])

    def split_range(name):
        return "{:.1f} to {:.1f}".format(*100 * result[name].quantile([0.025, 0.975]))

    return {"saving (%)": mean("saving"), "violation (%)": mean("violation"),
            "saving range (%)": split_range("saving"), "violation range (%)": split_range("violation"),
            "splits above alpha": f"{(result.violation > alpha).sum()}/{len(result)}"}


def evaluate(table, splits=config.SPLITS, alpha=config.ALPHA, seed=config.SEED):
    """Results with one row per dataset, normalization, split and decision, and their summary table."""
    results, rows = [], {}
    for dataset in sorted(table.dataset.unique()):
        # (seed, 9, number of the dataset) is the random stream behind the paper's intervals.
        stream = seed, 9, list(config.LEVELS).index(dataset)
        for normalization, scores in NORMALIZATIONS.items():
            data = evaluation.cohort(table, dataset, scores)
            outcomes = [evaluation.evaluate(data, split, alpha)
                        for split in evaluation.draw_splits(data, splits, seed)]
            for decision in outcomes[0]:
                policy = [outcome[decision] for outcome in outcomes]
                result = pd.DataFrame([dict(split=number, decision=decision, **outcome.summary())
                                       for number, outcome in enumerate(policy)])
                interval = evaluation.bootstrap(data, policy, stream)
                rows[dataset, decision, normalization] = summarize(result, interval, alpha)
                results.append(result.assign(dataset=dataset, normalization=normalization))
    summary = pd.DataFrame(rows).T.rename_axis(["dataset", "decision", "normalization"])
    # Slice before shared and reference before probe, the row order of the paper's table.
    return pd.concat(results, ignore_index=True), summary.sort_index(ascending=[True, False, False])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="records.jsonl of a run, or the run folder")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    p.add_argument("--out", type=Path, help="write the result of every split to this CSV file")
    args = p.parse_args(argv)

    results, summary = evaluate(records.read(args.records), args.splits, args.alpha)
    if args.out:
        results.to_csv(args.out, index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
