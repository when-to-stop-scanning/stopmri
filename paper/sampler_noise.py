"""Sampler noise: stopping decisions on reconstructions repeated with other sampler noise.

    python paper/sampler_noise.py results/central results/replicate{1,2,3}

Thirty fastMRI volumes and thirty M4Raw subjects are reconstructed three more times with other
sampler noise. The stopping rule (probe-normalized scores, slice decisions) is calibrated on the
other units of the central run and applied with unchanged thresholds to the four reconstructions
of the subset. For each dataset the table gives the share of slices on which two reconstructions
stop at the same level, averaged over the six pairs, and the range of the saving over the four.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from stopmri import config, evaluation, records

DATASETS = {"fastmri": "fastMRI", "m4raw": "M4Raw"}


def unchanged_thresholds(central, runs, dataset, alpha, seed):
    """Outcomes on the units that `runs` repeat, for the central run first and then for each run.

    The stopping rule is calibrated once, on the units of the central run outside this subset
    whose contrast occurs in it, so all outcomes share the score maps and the thresholds.
    """
    central = central[central.dataset == dataset]
    subset = central.unit.isin(runs[0].unit)
    source = evaluation.cohort(central[~subset & central.contrast.isin(central.contrast[subset])], dataset)
    # The paper drew the folds of this calibration from a generator seeded with alpha in percent.
    rng = np.random.default_rng([seed, int(100 * alpha)])
    folds = {contrast: evaluation.draw_folds(np.unique(source.unit[source.contrast == contrast]), rng)
             for contrast in np.unique(source.contrast)}
    targets = [central[subset]] + [run[run.dataset == dataset] for run in runs]
    return [evaluation.replay(source, evaluation.cohort(target, dataset), folds, alpha,
                              {"slice": evaluation.sequential()})["slice"] for target in targets]


def compare(central, replicates, alpha=config.ALPHA, seed=config.SEED):
    """One row per dataset, unrounded."""
    rows = {}
    for dataset, name in DATASETS.items():
        outcomes = unchanged_thresholds(central, replicates, dataset, alpha, seed)
        same_level = [np.mean(a.stop == b.stop) for a, b in combinations(outcomes, 2)]
        saving = [outcome.summary()["saving"] for outcome in outcomes]
        rows[name] = {"units": len(np.unique(outcomes[0].unit)), "same_level": np.mean(same_level),
                      "saving_range": np.ptp(saving)}
    return pd.DataFrame(rows).T


def summarize(result):
    return pd.DataFrame({"Units": result.units.map("{:.0f}".format),
                         "Same stopping level (%)": (100 * result.same_level).map("{:.1f}".format),
                         "Range of the saving (%)": (100 * result.saving_range).map("{:.1f}".format)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("central", type=Path, help="records of the central slices")
    p.add_argument("replicates", type=Path, nargs="+", help="records of each run with other sampler noise")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    args = p.parse_args(argv)

    result = compare(records.read(args.central), [records.read(path) for path in args.replicates], args.alpha)
    print(summarize(result).to_string())


if __name__ == "__main__":
    main()
