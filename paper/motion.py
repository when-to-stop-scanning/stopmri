"""Simulated motion: the stopping rule on scans with a shift of half a pixel during the acquisition.

    python paper/motion.py results/central results/motion

The stopping rule (probe-normalized scores, slice decisions, alpha = 10%) is calibrated on the
clean T2 volumes outside the motion subset and applied unchanged to the subset, reconstructed
from the clean and from the motion-corrupted measurements. The list gives the violations, how
far spread and change move, and how many slices are flagged by a guard that compares the
data-consistency residual at the stopping level with the 95th percentile of the calibration scans.
The paper's motion run reconstructed the first two of the three central slices of each volume,
and the script evaluates these two.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stopmri import config, evaluation, records

ALPHA = 0.10            # the transfer experiments of the paper, motion among them, allow 10%
GUARD_QUANTILE = 0.95
RESAMPLES = 200         # bootstrap samples behind the interval of the violation


def cohort_and_residual(table):
    """Cohort of fastMRI records and their data-consistency residual as an array (slices, levels)."""
    _, (residual,) = evaluation.per_level(table, "fastmri", ["dc_residual"])
    return evaluation.cohort(table, "fastmri"), residual


def transfer(source, target, alpha, rng):
    """Outcome on `target` of the stopping rule calibrated on `source`, with slice decisions."""
    folds = {"T2": evaluation.draw_folds(np.unique(source.unit), rng)}
    return evaluation.replay(source, target, folds, alpha, {"slice": evaluation.sequential()})["slice"]


def at_stop(values, stop):
    """Value of every slice at its stopping level."""
    return values[np.arange(len(stop)), stop]


def auroc(negative, positive):
    """Probability that a positive value exceeds a negative one, with ties counted as one half."""
    difference = positive[:, None] - negative[None, :]
    return np.mean(difference > 0) + 0.5 * np.mean(difference == 0)


def compare(central, motion, alpha=ALPHA, resamples=RESAMPLES, seed=config.SEED):
    """The numbers of the list, unrounded."""
    central = central[(central.dataset == "fastmri") & (central.contrast == "T2")]
    motion = motion[motion.groupby("unit").slice.rank(method="dense") <= 2]
    source, source_residual = cohort_and_residual(central[~central.unit.isin(motion.unit)])
    clean, clean_residual = cohort_and_residual(central.merge(motion[["unit", "slice"]].drop_duplicates()))
    corrupted, corrupted_residual = cohort_and_residual(motion)

    rng = np.random.default_rng(seed)
    clean_outcome = transfer(source, clean, alpha, rng)
    # A second generator from the same seed repeats the folds, so both outcomes use one calibration.
    corrupted_outcome = transfer(source, corrupted, alpha, np.random.default_rng(seed))
    resampled = []
    for _ in range(resamples):
        # The calibration volumes are drawn before the test volumes, and the folds after both.
        pair = evaluation.resample(source, rng), evaluation.resample(clean, rng)
        resampled.append(transfer(*pair, alpha, rng).summary()["violation"])

    stop, corrupted_stop = clean_outcome.stop, corrupted_outcome.stop
    # Features are log scores, so their difference gives the relative change of spread and of change.
    moved = np.abs(np.expm1(corrupted.features[:, 1:] - clean.features[:, 1:]))
    limit = np.quantile(source_residual, GUARD_QUANTILE, axis=0)
    residual, corrupted_residual = at_stop(clean_residual, stop), at_stop(corrupted_residual, corrupted_stop)
    return {
        "volumes": len(np.unique(clean.unit)),
        "slices": len(clean),
        "violation": clean_outcome.summary()["violation"],
        "violation_interval": np.quantile(resampled, [0.025, 0.975]),
        "motion_violation": corrupted_outcome.summary()["violation"],
        "motion_fixed_violation": corrupted_outcome.summary()["fixed_violation"],
        "motion_maximum_violation": np.mean(corrupted.error[:, -1] > corrupted_outcome.target),
        "same_level": np.sum(stop == corrupted_stop),
        "spread_median": np.median(moved[..., 0]), "spread_maximum": np.max(moved[..., 0]),
        "change_median": np.median(moved[..., 1]), "change_maximum": np.max(moved[..., 1]),
        "error_growth": np.median(at_stop(corrupted.error, stop) / at_stop(clean.error, stop)),
        "flagged": np.mean(residual > limit[stop]),
        "motion_flagged": np.mean(corrupted_residual > limit[corrupted_stop]),
        "auroc": auroc(residual, corrupted_residual),
    }


def percent(value, digits=1):
    return f"{100 * value:.{digits}f}"


def report(n):
    low, high = n["violation_interval"]
    return pd.Series({
        "Volumes": n["volumes"],
        "Slices": n["slices"],
        "Violation with motion (%), maximum acquisition": percent(n["motion_maximum_violation"]),
        "Violation with motion (%), fixed protocol": percent(n["motion_fixed_violation"], 0),
        "Violation with motion (%), stopping rule": percent(n["motion_violation"]),
        "Violation without motion (%), stopping rule":
            f"{percent(n['violation'])}  [{percent(low, 0)}, {percent(high, 0)}]",
        "Slices that stop at the same level": n["same_level"],
        "Spread moves by (%), median and maximum":
            f"{percent(n['spread_median'])}, {percent(n['spread_maximum'])}",
        "Change moves by (%), median and maximum":
            f"{percent(n['change_median'])}, {percent(n['change_maximum'])}",
        "Discrepancy at the stopping level grows by (median factor)": f"{n['error_growth']:.1f}",
        "Slices flagged by the guard (%), with and without motion":
            f"{percent(n['motion_flagged'])}, {percent(n['flagged'])}",
        "AUROC of the data-consistency residual": f"{n['auroc']:.2f}",
    }).to_string()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("central", type=Path, help="records of the central slices")
    p.add_argument("motion", type=Path, help="records of the run with simulated motion")
    p.add_argument("--alpha", type=float, default=ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--resamples", type=int, default=RESAMPLES, help="bootstrap samples behind the interval")
    args = p.parse_args(argv)

    print(report(compare(records.read(args.central), records.read(args.motion), args.alpha, args.resamples)))


if __name__ == "__main__":
    main()
