import numpy as np
import torch

from stopmri import config
from stopmri.acquisition import line_order, measure, random_motion, stable_seed

from synthetic import phantom


def test_seed_depends_only_on_its_arguments():
    assert stable_seed("a", 1) == stable_seed("a", 1)
    assert stable_seed("a", 1) != stable_seed("a", 2)


def test_acquisition_order_starts_with_the_central_block():
    order = line_order(np.ones(64, bool), 16, seed=0)
    assert sorted(order) == list(range(64))
    assert sorted(order[:16]) == list(range(24, 40))


def test_levels_are_nested():
    s = phantom()
    previous = set()
    for level in config.FASTMRI_LEVELS:
        lines = set(s.lines(level))
        assert previous <= lines
        previous = lines
    assert len(previous) == s.acquired.sum()


def test_cost_counts_acquired_line_repetitions():
    s = phantom(repetitions=2)
    assert measure(s, 4, 2, "cpu").cost == 0.25
    assert measure(s, 1, 2, "cpu").cost == 1.0
    assert measure(s, 0.5, 2, "cpu").cost == 2.0


def test_full_acquisition_reproduces_the_object():
    s = phantom()
    m = measure(s, 1, 1, "cpu")
    image = m.op.adjoint(m.y)[0]
    assert torch.allclose(image, torch.from_numpy(s.reference), atol=0.05)


def test_motion_changes_only_the_late_lines():
    s = phantom()
    motion = random_motion(seed=3)
    still, moved = measure(s, 1, 1, "cpu").kspace, measure(s, 1, 1, "cpu", motion).kspace
    changed = (still != moved).any(dim=(0, 1)).numpy()
    onset = int(motion["onset"] * (len(changed) - 1))
    assert not changed[:onset].any() and changed[onset:].all()
