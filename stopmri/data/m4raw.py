"""M4Raw low-field brain data (Lyu et al., 2023).

Every sequence was acquired several times. Repetition 0 provides the measurements, repetition 1
the second signal average, and repetition 2 the reference, which no reconstruction sees.
"""
import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize
from skimage.registration import phase_cross_correlation

from .. import config, mri
from ..acquisition import Slice

NAME = re.compile(r"(\d+)_(T1|T2|FLAIR)(\d+)\.h5$")


def find_sequences(folder):
    """{subject: {contrast: [files in order of repetition]}} of the .h5 files under `folder`."""
    found = defaultdict(lambda: defaultdict(list))
    for path in Path(folder).rglob("*.h5"):
        match = NAME.search(path.name)
        if match:
            found[match[1]][match[2]].append((int(match[3]), path))
    return {s: {c: [p for _, p in sorted(v)] for c, v in d.items()} for s, d in sorted(found.items())}


def fit_shift(k0, k):
    """Sub-pixel shift (dy, dx) and global phase that map slice `k0` onto its repetition `k`."""
    ky, kx = mri.frequency_grid(*k0.shape[-2:])
    cross = (k * k0.conj()).sum(0)
    magnitudes = [np.sqrt((np.abs(mri.ifft2c_numpy(a)) ** 2).sum(0)) for a in (k0, k)]
    start, _, _ = phase_cross_correlation(*magnitudes, upsample_factor=20, normalization=None)

    def mismatch(p):
        return -np.abs(np.sum(cross * np.exp(2j * np.pi * (ky * p[0] + kx * p[1]))))

    fit = minimize(mismatch, -np.asarray(start, float), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-10))
    dy, dx = (float(v) for v in fit.x)
    return dy, dx, float(np.angle(np.sum(cross * np.exp(2j * np.pi * (ky * dy + kx * dx)))))


def register(kspace):
    """Align every repetition to repetition 0, slice by slice. `kspace`: (rep, slice, coil, H, W)."""
    out = kspace.copy()
    ky, kx = mri.frequency_grid(*kspace.shape[-2:])
    for z in range(kspace.shape[1]):
        for r in range(1, kspace.shape[0]):
            dy, dx, phase = fit_shift(kspace[0, z], kspace[r, z])
            undo = np.exp(-2j * np.pi * (ky * -dy + kx * -dx)).astype(np.complex64)
            out[r, z] = kspace[r, z] * undo * np.complex64(np.exp(-1j * phase))
    return out


def repetition_covariance(kspace, acquired, radius=0.30):
    """Coil noise covariance from differences of consecutive registered repetitions in outer k-space."""
    reps, _, coils, height, width = kspace.shape
    fy, fx = mri.frequency_grid(height, width)
    outer = ((fy ** 2 + fx ** 2) > radius ** 2) & acquired[None, :]
    x = [((kspace[r] - kspace[r - 1]) / np.sqrt(2))[:, :, outer].transpose(1, 0, 2).reshape(coils, -1)
         for r in range(1, reps)]
    x = np.concatenate(x, axis=1)
    return (x @ x.conj().T / x.shape[1]).astype(np.complex128)


def probe_covariance(kspace, acquired, rows=0.35):
    """Coil noise covariance from repetition 0 alone: outer readout rows of the central lines."""
    height = kspace.shape[-2]
    outer = np.abs((np.arange(height) - height // 2) / height) > rows
    columns = np.flatnonzero(acquired)
    middle = (int(columns.min()) + int(columns.max()) + 1) // 2
    lo, hi = middle - config.ACS_LINES // 2, middle + config.ACS_LINES // 2
    return mri.covariance([kspace[0][:, :, outer][:, :, :, lo:hi]])


def repetition_variance(images, region):
    """Variance of one repetition around the expected image, from all pairs of repetitions."""
    pairs = [(r, s) for r in range(len(images)) for s in range(r + 1, len(images))]
    return float(np.mean([np.mean(np.abs(images[r] - images[s])[region] ** 2) / 2 for r, s in pairs]))


def read_sequence(files, subject, contrast, slices="central", noise="retrospective"):
    """Slices of one sequence from its first three repetitions.

    `slices` is "central" for the two evaluated slices or "all". `noise` picks the covariance
    estimate: "retrospective" from repetition differences, "probe" from repetition 0 alone.
    """
    files = files[:config.M4RAW_REPETITIONS]
    with h5py.File(files[0], "r") as f:
        n = f["kspace"].shape[0]
    indices = list(config.M4RAW_CENTRAL_SLICES) if slices == "central" else list(range(n))
    kspace = []
    for path in files:
        with h5py.File(path, "r") as f:
            kspace.append(f["kspace"][indices])
    kspace = np.stack(kspace).astype(np.complex64)
    acquired = np.abs(kspace).reshape(-1, kspace.shape[-1]).sum(0) > 0
    kspace = register(kspace)
    psi = repetition_covariance(kspace, acquired) if noise == "retrospective" else probe_covariance(kspace, acquired)
    whiten = mri.whitening_matrix(psi).astype(np.complex64)
    kspace = np.einsum("ij,...jhw->...ihw", whiten, kspace).astype(np.complex64)

    info = dict(contrast=contrast, coils=int(kspace.shape[2]), field=config.M4RAW_FIELD, scanner="M4Raw")
    out = []
    for z, index in enumerate(indices):
        k = kspace[:, z].astype(np.complex64)
        sens = mri.espirit(k[0], config.ACS_LINES, crop=0.0)   # the fastMRI crop removes part of the head at 0.3 T
        scale = mri.calibration_scale(k[0], config.ACS_LINES)
        images = np.stack([mri.combine(k[r] / scale, sens)[0] for r in range(len(k))]).astype(np.complex64)
        region = mri.support_region(images[0], (np.abs(sens) ** 2).sum(0))
        noise_variance = repetition_variance(images, region)
        out.append(Slice(key=f"m4raw|{subject}|{contrast}|{index}", dataset="m4raw", unit=subject,
                         acquisition=contrast, index=int(index), kspace=k, sens=sens, acquired=acquired, scale=scale,
                         n_center=config.ACS_LINES, reference=images[2], region=region, info=info,
                         reference_noise=np.full(images[2].shape, noise_variance, np.float32)))
    return out
