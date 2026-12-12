"""Noise calibration: the coil noise covariance estimated from the probe instead of the stored k-space.

    python paper/probe_noise.py results/central results/probe_noise

The probe-noise run reconstructs 36 fastMRI volumes and all M4Raw subjects with the covariance
estimated from the probe. On fastMRI the stopping rule (probe-normalized scores, slice decisions)
is calibrated on the other volumes of the central run and applied with unchanged thresholds to
both reconstructions. On M4Raw the script gives the smallest rank correlation of spread and
change between the two runs and replays the splits on each run, calibrated on its own records.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sampler_noise import unchanged_thresholds
from stopmri import config, evaluation, records

ESTIMATES = ("stored k-space", "probe")


def lowest_rank_correlation(central, probe):
    """Smallest Spearman correlation between the two runs on M4Raw, over spread and change at every level."""
    a, b = (evaluation.cohort(table, "m4raw").features for table in (central, probe))
    a, b = pd.DataFrame(a.reshape(len(a), -1)), pd.DataFrame(b.reshape(len(b), -1))
    # The probe has no change, and min() skips the undefined correlation of that column.
    return a.corrwith(b, method="spearman").min()


def recalibrated(central, probe, splits=config.SPLITS, alpha=config.ALPHA, seed=config.SEED):
    """Results of every split on M4Raw for both estimates side by side, each calibrated on its own records."""
    results = {}
    for estimate, table in zip(ESTIMATES, (central, probe)):
        data = evaluation.cohort(table, "m4raw")
        # The splits depend on the units and contrasts alone, so both runs see the same ones.
        outcomes = [evaluation.evaluate(data, split, alpha, {"slice": evaluation.sequential()})["slice"]
                    for split in evaluation.draw_splits(data, splits, seed)]
        results[estimate] = pd.DataFrame([outcome.summary() for outcome in outcomes])
    return pd.concat(results, axis=1)


def summarize(results):
    mean = results.mean().unstack()
    return pd.DataFrame({"Cost": mean.cost.map("{:.2f}".format),
                         "Violation (%)": (100 * mean.violation).map("{:.1f}".format),
                         "Saving (%)": (100 * mean.saving).map("{:.1f}".format),
                         "Fixed cost": mean.fixed_cost.map("{:.2f}".format)}).loc[list(ESTIMATES)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("central", type=Path, help="records of the central slices")
    p.add_argument("probe_noise", type=Path, help="records of the run with the covariance from the probe")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    args = p.parse_args(argv)
    central, probe = records.read(args.central), records.read(args.probe_noise)

    stored, repeated = unchanged_thresholds(central, [probe], "fastmri", args.alpha, config.SEED)
    print(f"fastMRI, {len(np.unique(repeated.unit))} volumes, unchanged thresholds")
    print(f"  slices that stop at the same level (%)  {100 * np.mean(stored.stop == repeated.stop):.1f}")
    print(f"  violation with the probe estimate (%)   {100 * repeated.summary()['violation']:.1f}")

    results = recalibrated(central, probe, args.splits, args.alpha)
    difference = 100 * (results["probe"].saving - results["stored k-space"].saving)
    low, high = difference.quantile([0.025, 0.975])
    correlation = lowest_rank_correlation(central, probe)
    print(f"\nM4Raw, {probe[probe.dataset == 'm4raw'].unit.nunique()} subjects")
    print(f"  smallest rank correlation of spread and change  {correlation:.3f}")
    print(summarize(results).to_string())
    print(f"Difference of the saving: {difference.mean():.1f} percentage points  [{low:.1f}, {high:.1f}]")


if __name__ == "__main__":
    main()
