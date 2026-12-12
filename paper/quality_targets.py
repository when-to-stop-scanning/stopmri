"""Stopping under three quality targets on the central slices of both cohorts.

    python paper/quality_targets.py results/central

The stopping rule (probe-normalized scores, shared decision) is calibrated against a target
on the squared error, on the structural similarity index (SSIM), or on visual information
fidelity (VIF). For each target the table gives the saving, the violation, the number of
splits whose violation exceeds alpha, and the mean PSNR, SSIM and VIF at the stopping level
of the adaptive policy and, after the slash, of the optimized fixed protocol.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stopmri import config, evaluation, records
from stopmri.calibration import unit_mean

# target -> column that takes the place of the error
TARGETS = {"Squared error": "error", "SSIM": "ssim_discrepancy", "VIF": "vif_discrepancy"}
# table header -> column of the records and printed decimals
QUALITY = {"PSNR (dB)": ("psnr_magnitude", 1), "SSIM": ("ssim", 3), "VIF": ("vif", 3)}


def with_discrepancies(table):
    """SSIM and VIF grow with quality, so 1 - SSIM and 1 - VIF stand where the squared error stood."""
    return table.assign(ssim_discrepancy=1 - table.ssim, vif_discrepancy=1 - table.vif)


def quality_at_stop(quality, outcome):
    """Unit means of one quality measure where each protocol stops and at the maximum acquisition."""
    each = np.arange(len(quality))
    (i, j), weight = outcome.fixed_levels.T, outcome.fixed_weight
    return dict(adaptive=unit_mean(quality[each, outcome.stop], outcome.unit),
                fixed=unit_mean(weight * quality[each, i] + (1 - weight) * quality[each, j], outcome.unit),
                maximum=unit_mean(quality[:, -1], outcome.unit))


def evaluate(table, splits=config.SPLITS, alpha=config.ALPHA, seed=config.SEED):
    """One row per dataset, target and split."""
    table = with_discrepancies(table)
    columns = [column for column, _ in QUALITY.values()]
    # The slices of a sequence share one decision, taken on the largest of their scores.
    rule = {"shared": evaluation.sequential(np.max)}
    results = []
    for dataset in sorted(table.dataset.unique()):
        # quality of every slice at every level, in the row order of the cohort
        _, quality = evaluation.per_level(table, dataset, columns)
        quality = dict(zip(columns, quality))
        for target, error in TARGETS.items():
            data = evaluation.cohort(table, dataset, error=error)
            # The splits depend on the units and contrasts alone, so every target sees the same ones.
            for number, split in enumerate(evaluation.draw_splits(data, splits, seed)):
                outcome = evaluation.evaluate(data, split, alpha, rule)["shared"]
                held_out = ~np.isin(data.unit, split.calibration)
                row = dict(dataset=dataset, target=target, split=number, **outcome.summary())
                for column, values in quality.items():
                    at_stop = quality_at_stop(values[held_out], outcome)
                    row.update({f"{column}_{protocol}": value for protocol, value in at_stop.items()})
                results.append(row)
    return pd.DataFrame(results)


def summarize(results, alpha=config.ALPHA):
    def row(block):
        cells = {"Saving (%)": f"{100 * block.saving.mean():.1f}",
                 "Viol. (%)": f"{100 * block.violation.mean():.1f}",
                 "Splits": f"{(block.violation > alpha).sum()}"}
        for header, (column, digits) in QUALITY.items():
            adaptive, fixed = block[f"{column}_adaptive"].mean(), block[f"{column}_fixed"].mean()
            cells[header] = f"{adaptive:.{digits}f} / {fixed:.{digits}f}"
        return pd.Series(cells)
    return results.groupby(["dataset", "target"], sort=False).apply(row)


def maximum_acquisition(results):
    """Mean quality of the held-out slices at the maximum acquisition, quoted in the caption."""
    def row(block):
        return pd.Series({header: f"{block[f'{column}_maximum'].mean():.{digits}f}"
                          for header, (column, digits) in QUALITY.items()})
    return results.groupby("dataset", sort=False).apply(row)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="central-slice records with ssim, vif and psnr_magnitude")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    p.add_argument("--out", type=Path, help="write the result of every split to this CSV file")
    args = p.parse_args(argv)

    results = evaluate(records.read(args.records), args.splits, args.alpha)
    if args.out:
        results.to_csv(args.out, index=False)
    print(summarize(results, args.alpha).to_string())
    print("\nMaximum acquisition")
    print(maximum_acquisition(results).to_string())


if __name__ == "__main__":
    main()
