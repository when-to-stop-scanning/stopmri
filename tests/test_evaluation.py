import numpy as np

from stopmri import config, evaluation

from synthetic import records


def test_cohort_has_one_row_per_slice_and_one_column_per_level():
    data = evaluation.cohort(records(units=10), "fastmri")
    assert data.error.shape == (30, len(config.FASTMRI_LEVELS))
    assert data.features.shape == (30, len(config.FASTMRI_LEVELS), 2)
    assert (np.diff(data.cost, axis=1) > 0).all()
    assert len(np.unique(data.sequence)) == 10


def test_splits_halve_the_units_and_repeat_with_the_seed():
    data = evaluation.cohort(records(units=10), "fastmri")
    first, again = evaluation.draw_splits(data, 3), evaluation.draw_splits(data, 3)
    assert all(len(s.calibration) == 5 for s in first)
    assert all((a.calibration == b.calibration).all() and a.fold == b.fold for a, b in zip(first, again))


def test_adaptive_policy_saves_measurements_when_scores_track_the_error():
    data = evaluation.cohort(records(units=120), "fastmri")
    shared = [evaluation.evaluate(data, split, alpha=0.1)["shared"].summary()
              for split in evaluation.draw_splits(data, 5)]
    assert np.mean([s["saving"] for s in shared]) > 0
    assert np.mean([s["violation"] for s in shared]) < 0.2
    assert all(s["fixed_cost"] <= 1 for s in shared)


def test_calibration_and_test_cohorts_can_differ():
    data = evaluation.cohort(records(units=80), "fastmri")
    units = np.unique(data.unit)
    source, target = data[np.isin(data.unit, units[:50])], data[np.isin(data.unit, units[50:])]
    rng = np.random.default_rng(0)
    folds = {c: evaluation.draw_folds(np.unique(source.unit[source.contrast == c]), rng) for c in ("T1", "T2")}
    outcome = evaluation.replay(source, target, folds, alpha=0.1)["slice"]
    assert len(outcome.stop) == len(target)
    assert (outcome.cost <= 1).all() and (outcome.target > 0).all()


def test_shared_decisions_stop_all_slices_of_a_sequence_at_one_level():
    data = evaluation.cohort(records(units=60), "fastmri")
    split = evaluation.draw_splits(data, 1)[0]
    outcome = evaluation.evaluate(data, split)["shared"]
    held_out = data[~np.isin(data.unit, split.calibration)]
    for sequence in np.unique(held_out.sequence):
        assert len(set(outcome.stop[held_out.sequence == sequence])) == 1
