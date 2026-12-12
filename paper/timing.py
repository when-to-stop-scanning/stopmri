"""Timing: the duration of a full acquisition above which the shared policy saves scanner time.

    python paper/timing.py results/central results/whole_stack

The break-even duration B* of a full single-average acquisition is modeled at zero transfer and
control delays. Central rows reconstruct the evaluated slices, and whole-stack rows replay the
whole-stack decisions on every slice. A GPU reconstructs one slice of one level in the time
recorded for the central slices, and acquisition either pauses for each decision or continues
during reconstruction (overlap). The table gives the mean number of reconstructed levels per
sequence with pauses, including the probe, their mean time on one GPU, and B* for one GPU and
for one GPU per slice. The run takes about eight minutes.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import whole_stack
from stopmri import config, evaluation, records
from stopmri.calibration import calibrate_threshold, share, stopping_level

DATASETS = {"fastmri": "fastMRI", "m4raw": "M4Raw"}
# The reconstruction run shared each GPU among up to four processes, which multiplies the recorded
# times. A record below this number of seconds was reconstructed while one process held the GPU.
SINGLE_PROCESS = {"fastmri": 1.9, "m4raw": 1.2}


def single_process_seconds(table, dataset):
    """Recorded times of one slice at one level while a single process held the GPU."""
    seconds = table.seconds[table.dataset == dataset]
    return seconds[seconds < SINGLE_PROCESS[dataset]]


def shared_rule(statistic, thresholds):
    """The shared stopping rule, which also stores the threshold of every contrast in `thresholds`."""
    def rule(train, test, alpha):
        scores = [share(s.scores, s.sequence, statistic) for s in (train, test)]
        threshold = calibrate_threshold(scores[0], train.error, train.unit, alpha)
        thresholds[test.contrast[0]] = threshold
        return stopping_level(scores[1], threshold)
    return rule


def held_out_sequences(data, statistics, alpha=config.ALPHA):
    """The held-out sequences of every split under the shared policy, as a dict of arrays.

    `statistics` holds the summary statistic of the slice scores for each split. A sequence has
    the cost of every level, its stopping level, the cost of the fixed protocol, its number of
    slices, and `full`, which marks a contrast that is calibrated to acquire fully and so takes
    no decision. The weights average the sequences of a unit, then the units of a split, then
    the splits.
    """
    rows = []
    for split, statistic in zip(evaluation.draw_splits(data, len(statistics)), statistics):
        thresholds = {}
        rules = {"shared": shared_rule(statistic, thresholds)}
        outcome = evaluation.evaluate(data, split, alpha, rules)["shared"]
        held_out = data[~np.isin(data.unit, split.calibration)]
        # The slices of a sequence share the costs and the stopping level, so the first one stands for it.
        _, first, slices = np.unique(held_out.sequence, return_index=True, return_counts=True)
        _, unit, per_unit = np.unique(held_out.unit[first], return_inverse=True, return_counts=True)
        # A contrast without calibration units is acquired in full, as with a threshold of minus infinity.
        threshold = np.array([thresholds.get(contrast, -np.inf) for contrast in held_out.contrast[first]])
        rows.append({"cost": held_out.cost[first], "stop": outcome.stop[first],
                     "fixed_cost": outcome.fixed_cost[first], "slices": slices,
                     "full": np.isneginf(threshold), "weight": 1 / (len(per_unit) * per_unit[unit])})
    return {name: np.concatenate([row[name] for row in rows]) for name in rows[0]}


def reconstructed_levels(sequences):
    """Levels reconstructed before the scanner is released when acquisition pauses.

    A sequence that stops at level T waits for the reconstructions of levels 0 to T. At the
    maximum acquisition the scanner is released without the last reconstruction.
    """
    stop, last = sequences["stop"], sequences["cost"].shape[1] - 1
    return np.where(sequences["full"], 0, stop + (stop < last))


def release_with_overlap(sequences, duration, latency):
    """Release time of the scanner when acquisition continues while one worker reconstructs.

    `duration` is the time of a full single-average acquisition and `latency` the time to
    reconstruct the slices of one level. The scanner is released when the reconstruction of the
    stopping level is finished, and at the latest when the maximum acquisition is complete.
    """
    available = duration * sequences["cost"]
    finished, worker_free = np.empty(available.shape), 0
    for level in range(available.shape[1]):
        worker_free = np.maximum(available[:, level], worker_free) + latency
        finished[:, level] = worker_free
    return np.minimum(available[:, -1], finished[np.arange(len(finished)), sequences["stop"]])


def mean(sequences, values):
    """Mean over the splits of the mean over the held-out units."""
    return np.average(values, weights=sequences["weight"])


def break_even(sequences, latency):
    """Duration of a full acquisition at which the policy and the fixed protocol release the
    scanner at the same mean time, with pauses and with overlap."""
    fixed_cost = mean(sequences, sequences["fixed_cost"])
    cost = mean(sequences, sequences["cost"][np.arange(len(sequences["stop"])), sequences["stop"]])
    pauses = mean(sequences, reconstructed_levels(sequences) * latency) / (fixed_cost - cost)

    def time_saved(duration):
        return duration * fixed_cost - mean(sequences, release_with_overlap(sequences, duration, latency))

    # Overlap releases the scanner no later than pauses, so its break-even lies below theirs.
    return pauses, brentq(time_saved, 1e-9, pauses)


def table_row(sequences, seconds):
    """Row of the table for a reconstruction time of `seconds` per slice and level."""
    levels = reconstructed_levels(sequences)
    one_gpu = break_even(sequences, sequences["slices"] * seconds)
    gpu_per_slice = break_even(sequences, seconds)
    return {("", "q"): mean(sequences, levels),
            ("", "Compute (s)"): mean(sequences, levels * sequences["slices"] * seconds),
            ("One GPU, B* (s)", "Pauses"): one_gpu[0], ("One GPU, B* (s)", "Overlap"): one_gpu[1],
            ("One GPU per slice, B* (s)", "Pauses"): gpu_per_slice[0],
            ("One GPU per slice, B* (s)", "Overlap"): gpu_per_slice[1]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("central", type=Path, help="records of the central slices")
    p.add_argument("whole_stack", type=Path, help="records of the whole stacks")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="allowed fraction of violating slices")
    p.add_argument("--splits", type=int, default=config.SPLITS)
    args = p.parse_args(argv)

    central, stack = records.read(args.central), records.read(args.whole_stack)
    rows = {}
    for dataset, name in DATASETS.items():
        recorded = single_process_seconds(central, dataset)
        seconds = round(recorded.median(), 1)
        print(f"{name}: {seconds} s per slice and level, from a median of {recorded.median():.2f} s "
              f"over {len(recorded):,} records")
        # The central slices share the maximum of their scores, and a stack the statistic of its split.
        data = evaluation.cohort(central, dataset)
        sequences = held_out_sequences(data, [np.max] * args.splits, args.alpha)
        rows[f"{name}, central"] = table_row(sequences, seconds)
        data = whole_stack.stacks(stack, dataset)
        selected, _ = whole_stack.stopping(data, args.splits, args.alpha)
        sequences = held_out_sequences(data, [whole_stack.STATISTICS[s] for s in selected], args.alpha)
        rows[f"{name}, whole stack"] = table_row(sequences, seconds)
    table = pd.DataFrame(rows).T
    print(table.to_string(formatters=["{:.2f}".format, "{:.1f}".format] + ["{:.0f}".format] * 4))


if __name__ == "__main__":
    main()
