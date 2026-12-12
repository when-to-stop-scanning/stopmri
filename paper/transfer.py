"""Probe-normalized transfer between scanners at alpha = 10% on fastMRI T2 data.

    python paper/transfer.py results/central

The stopping rule is calibrated on one group of volumes and tested on another, between 1.5 T
and 3 T and between 4 coils and at least 12 coils, with the quality target of the source group.
The table gives the violation with a 95% bootstrap interval and the cost, relative to one full
acquisition, of reconstruction-only stopping, of the transferred fixed protocol and of the SNR
rule. The last column recalibrates the fixed comparator on target data.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from stopmri import config, evaluation, records
from stopmri.calibration import fixed_protocol, unit_mean

ALPHA = 0.10
SHIFTS = (("1.5 T", "3 T"), ("3 T", "1.5 T"), ("4 coils", ">=12 coils"), (">=12 coils", "4 coils"))
FEATURES = ("spread", "change", "inverse_snr")
RULES = {"recon": ("spread", "change"), "snr": ("inverse_snr",)}
HEADERS = {"recon": "Recon.-only", "fixed": "Fixed protocol", "snr": "SNR rule"}


def scanner_groups(table):
    """The T2 slices of every scanner group as a Cohort that holds the features of both rules."""
    data = evaluation.cohort(table.assign(inverse_snr=1 / table.snr), "fastmri", FEATURES)
    data = data[data.contrast == "T2"]
    scanner = table.drop_duplicates("unit").set_index("unit").loc[data.unit]
    field, coils = scanner.field.to_numpy(), scanner.coils.to_numpy()
    rows = {"1.5 T": field < 2, "3 T": field > 2, "4 coils": coils == 4, ">=12 coils": coils >= 12}
    return {group: data[selected] for group, selected in rows.items()}


def transfer(source, target, alpha, rng):
    """Calibrate both rules on `source` and test them on `target`. Returns unit means over the target."""
    folds = {"T2": evaluation.draw_folds(np.unique(source.unit), rng)}
    row = {}
    for rule, scores in RULES.items():
        columns = [FEATURES.index(score) for score in scores]
        pair = [replace(group, features=group.features[:, :, columns]) for group in (source, target)]
        outcome = evaluation.replay(*pair, folds, alpha, {"slice": evaluation.sequential()})["slice"]
        mean = outcome.summary()
        row[f"{rule}_violation"], row[f"{rule}_cost"] = mean["violation"], mean["cost"]
    # The fixed protocol uses no scores, so it is the same next to either rule.
    row["fixed_violation"], row["fixed_cost"] = mean["fixed_violation"], mean["fixed_cost"]
    return row


def recalibrated_fixed_cost(source, target, alpha, rng, halves=100):
    """Cost of a fixed protocol calibrated on half of the target units, measured on the other half.

    The quality target stays that of the source, and the cost is averaged over random halves.
    """
    quality = evaluation.quality_target(source)
    units = np.unique(target.unit)
    costs = []
    for _ in range(halves):
        half = rng.choice(units, len(units) // 2, replace=False)
        # The paper's run also recalibrated the stopping rule on this half and drew its
        # cross-fitting folds here. The draw is kept so that the following halves are the same.
        rng.permutation(len(half))
        calibration = np.isin(target.unit, half)
        train, test = target[calibration], target[~calibration]
        i, j, weight = fixed_protocol(train.error / quality, train.cost, train.unit, alpha)
        costs.append(unit_mean(weight * test.cost[:, i] + (1 - weight) * test.cost[:, j], test.unit))
    return float(np.mean(costs))


def evaluate(table, alpha=ALPHA, resamples=200, seed=config.SEED):
    """One row per shift and replicate. Replicate 0 is the cohort itself, the others are bootstrap samples."""
    groups = scanner_groups(table)
    results = []
    for start, end in SHIFTS:
        source, target = groups[start], groups[end]
        rng = np.random.default_rng(seed)
        rows = [transfer(source, target, alpha, rng)]
        for _ in range(resamples):
            # The source is drawn before the target, and the folds after both.
            resampled = evaluation.resample(source, rng), evaluation.resample(target, rng)
            rows.append(transfer(*resampled, alpha, rng))
        recalibrated = recalibrated_fixed_cost(source, target, alpha, rng)
        block = pd.DataFrame(rows).rename_axis("replicate").reset_index()
        block.insert(0, "shift", f"{start} -> {end}")
        results.append(block.assign(recalibrated_fixed_cost=recalibrated))
    return pd.concat(results, ignore_index=True)


def summarize(results):
    def row(block):
        point, resampled = block[block.replicate == 0].iloc[0], block[block.replicate > 0]
        cells = {}
        for policy, header in HEADERS.items():
            low, high = resampled[f"{policy}_violation"].quantile([0.025, 0.975])
            violation = f"{100 * point[f'{policy}_violation']:.1f} [{100 * low:.0f}, {100 * high:.0f}]"
            cells[header, "viol. (%)"], cells[header, "cost"] = violation, f"{point[f'{policy}_cost']:.2f}"
        cells["Re-calibrated", "fixed, cost"] = f"{point.recalibrated_fixed_cost:.2f}"
        return pd.Series(cells)
    return results.groupby("shift", sort=False).apply(row).rename_axis(None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="records of the central slices")
    p.add_argument("--alpha", type=float, default=ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--resamples", type=int, default=200, help="bootstrap samples behind each interval")
    p.add_argument("--out", type=Path, help="write the result of every replicate to this CSV file")
    args = p.parse_args(argv)

    results = evaluate(records.read(args.records), args.alpha, args.resamples)
    if args.out:
        results.to_csv(args.out, index=False)
    print(summarize(results).to_string())


if __name__ == "__main__":
    main()
