"""Retrospective acquisition of a fully sampled slice at nested levels."""
import math
import zlib
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import torch

from .mri import fft2c, frequency_grid, ifft2c


def stable_seed(*parts):
    """A seed that depends only on its arguments, so every run draws the same masks and noise."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) % 2 ** 31


def line_order(acquired, n_center, seed):
    """Order in which phase-encode lines are acquired.

    The central block comes first. The other lines follow coarse to fine: offsets from the centre
    divisible by 64, then 32, 16 and so on, in random order within each group. Every mask is a
    prefix of this order, so the masks of all levels are nested.
    """
    width = len(acquired)
    c = width // 2
    center = np.arange(c - n_center // 2, c - n_center // 2 + n_center)
    center = center[(center >= 0) & (center < width)]
    center = center[acquired[center]]
    rest = np.setdiff1d(np.flatnonzero(acquired), center)
    coarseness = np.array([(int(d) & -int(d)).bit_length() - 1 if d else 30 for d in np.abs(rest - c)])
    tie = np.random.default_rng(seed).random(len(rest))
    return np.concatenate([center, rest[np.lexsort((tie, -coarseness))]]).astype(int)


@dataclass
class Slice:
    """A fully sampled slice with its coil maps, its reference image and the evaluation region."""
    key: str                # identifies the slice; masks and sampler noise are seeded from it
    dataset: str            # "fastmri" or "m4raw"
    unit: str               # volume (fastMRI) or subject (M4Raw): the independent unit
    acquisition: str        # sequence name, e.g. AXT2 or T1
    index: int              # position in the stack
    kspace: np.ndarray      # (repetitions, coils, H, W), whitened
    sens: np.ndarray        # (coils, H, W)
    acquired: np.ndarray    # (W,) columns that carry data
    scale: float            # images are in units of this
    n_center: int
    reference: np.ndarray   # (H, W) complex
    reference_noise: np.ndarray     # (H, W) noise variance of the reference
    region: np.ndarray      # (H, W) pixels that enter the error
    info: dict = field(default_factory=dict)    # contrast, coils, field strength, scanner

    @cached_property
    def order(self):
        return line_order(self.acquired, self.n_center, stable_seed(self.key, "order"))

    def lines(self, level):
        """Columns acquired at acceleration `level`."""
        n = int(self.acquired.sum())
        return self.order[:n if level <= 1 else max(1, round(n / level))]

    def averaged(self, averages):
        """K-space (coils, H, W) in which column w is the mean of its first averages[w] repetitions."""
        averages = np.maximum(averages, 1)
        out = np.empty(self.kspace.shape[1:], np.complex64)
        for n in np.unique(averages):
            cols = averages == n
            out[..., cols] = self.kspace[:n, ..., cols].mean(0)
        return out


class Sense:
    """Forward operator of a batch of images: coil maps, FFT, and one weight per column.

    A weight is 0 for a line that was not acquired and sqrt(n) for a line averaged n times,
    which keeps the noise variance of the weighted data equal for all lines.
    """

    def __init__(self, weights, sens):
        self.weights = weights      # (batch, 1, W)
        self.sens = sens            # (coils, H, W)

    def forward(self, x):
        return self.weights[:, None] * fft2c(self.sens[None] * x[:, None])

    def adjoint(self, y):
        return (self.sens.conj()[None] * ifft2c(self.weights[:, None] * y)).sum(1)


@dataclass
class Measurement:
    op: Sense
    y: torch.Tensor             # (samples, coils, H, W) weighted k-space
    kspace: torch.Tensor        # (coils, H, W) averaged k-space before weighting
    averages: np.ndarray        # (W,) signal averages per column, 0 where not acquired
    noise_variance: float       # complex noise variance of a sample, in image units
    cost: float                 # acquired line repetitions over the lines of one full acquisition
    n_lines: int


def measure(s, level, samples, device, motion=None):
    """The data of slice `s` at one level.

    A level of 1 or more keeps the first lines of the acquisition order. Level 0.5 keeps every
    line with two signal averages. `motion` shifts the object for the lines right of an onset
    column, see `random_motion`.
    """
    width = len(s.acquired)
    if level == 0.5:
        averages = np.where(s.acquired, 2, 0)
    else:
        averages = np.zeros(width, int)
        averages[s.lines(level)] = 1
        averages *= s.acquired
    k = s.averaged(averages).copy()
    if motion is not None:
        ky, kx = frequency_grid(*k.shape[-2:])
        ramp = np.exp(-2j * np.pi * (ky * motion["dy"] + kx * motion["dx"])).astype(np.complex64)
        columns = np.flatnonzero(s.acquired)
        late = np.arange(width) >= columns[int(motion["onset"] * (len(columns) - 1))]
        k[..., late] *= ramp[:, late]
    k = torch.from_numpy((k / s.scale).astype(np.complex64)).to(device)
    weights = np.sqrt(averages).astype(np.float32)
    weights = torch.from_numpy(np.stack([weights] * samples)).to(device)[:, None, :]
    op = Sense(weights, torch.from_numpy(s.sens).to(device))
    return Measurement(op=op, y=weights[:, None] * k[None], kspace=k, averages=averages,
                       noise_variance=1.0 / s.scale ** 2, cost=float(averages.sum() / s.acquired.sum()),
                       n_lines=int((averages > 0).sum()))


def random_motion(seed, amplitudes=(0.5,)):
    """A rigid in-plane shift by one of `amplitudes` pixels in a random direction, starting at a
    random point between 30% and 70% of a sequential phase-encode order."""
    rng = np.random.default_rng(seed)
    amplitude, angle = float(rng.choice(amplitudes)), float(rng.uniform(0, 2 * np.pi))
    return dict(onset=float(rng.uniform(0.3, 0.7)), dy=amplitude * math.sin(angle), dx=amplitude * math.cos(angle))
