"""NYU fastMRI multi-coil brain volumes (Zbontar et al., 2018; Knoll et al., 2020)."""
import re
from pathlib import Path

import h5py
import numpy as np
import torch

from .. import config, mri
from ..acquisition import Slice


def central(n, count):
    start = max(0, n // 2 - count // 2)
    return list(range(start, min(n, start + count)))


def corner_covariance(kspace, patch=0.06):
    """Coil noise covariance from the signal-poor corners of k-space, over all slices.

    fastMRI has no noise prescan. Of the four corners of the acquired region, the one with the
    smallest trace is used, in case another holds object energy.
    """
    height = kspace.shape[2]
    columns = np.where(np.abs(kspace).sum(axis=(0, 1, 2)) > 0)[0]     # the rest is zero padding
    lo, hi = columns.min(), columns.max() + 1
    ph, pw = max(4, int(round(patch * height))), max(4, int(round(patch * (hi - lo))))
    corners = [kspace[:, :, :ph, lo:lo + pw], kspace[:, :, :ph, hi - pw:hi],
               kspace[:, :, -ph:, lo:lo + pw], kspace[:, :, -ph:, hi - pw:hi]]
    return min((mri.covariance([c]) for c in corners), key=lambda psi: float(np.real(np.trace(psi))))


def probe_covariance(kspace, patch=0.06):
    """Coil noise covariance from the readout edges of the central lines.

    Every probe acquires these lines, so this estimate needs no data beyond the probe.
    """
    height = kspace.shape[2]
    columns = np.where(np.abs(kspace[len(kspace) // 2]).sum(axis=(0, 1)) > 0)[0]
    middle = (int(columns.min()) + int(columns.max()) + 1) // 2
    lo, hi = middle - config.ACS_LINES // 2, middle + config.ACS_LINES // 2
    ph = max(4, int(round(patch * height)))
    return mri.covariance([kspace[:, :, :ph, lo:hi], kspace[:, :, -ph:, lo:hi]])


def prepare(kspace, key, **fields):
    """Coil maps, reference and evaluation region of one whitened slice (coils, H, W).

    The reference is the coil-combined image of the full k-space, and its noise variance per
    pixel follows from the coil maps because the data are whitened.
    """
    energy = (np.abs(kspace) ** 2).sum(axis=(0, 1))
    acquired = energy > 1e-6 * np.median(energy)
    sens = mri.espirit(kspace, config.ACS_LINES, crop=0.95)
    image, sens_power = mri.combine(kspace, sens)
    scale = mri.calibration_scale(kspace, config.ACS_LINES)
    reference = (image / scale).astype(np.complex64)
    noise = (mri.combined_noise_variance(sens_power, float(acquired.mean())) / scale ** 2).astype(np.float32)
    return Slice(key=key, kspace=kspace[None], sens=sens, acquired=acquired, scale=scale, n_center=config.ACS_LINES,
                 reference=reference, reference_noise=noise, region=mri.support_region(reference, sens_power), **fields)


def read_volume(path, slices="central", noise="retrospective"):
    """Slices of one volume, whitened and cropped to the image grid of the prior.

    `slices` is "central" for the three central slices or "all". `noise` picks the covariance
    estimate: "retrospective" from the k-space corners, "probe" from the calibration lines.
    """
    with h5py.File(path, "r") as f:
        kspace = f["kspace"][()]
        header = f["ismrmrd_header"][()].decode()
        acquisition = str(f.attrs["acquisition"])
    psi = corner_covariance(kspace) if noise == "retrospective" else probe_covariance(kspace)
    whiten = torch.from_numpy(mri.whitening_matrix(psi)).to(torch.complex64)
    info = dict(contrast=config.CONTRAST[acquisition], coils=int(kspace.shape[1]),
                field=round(float(re.search(r"<systemFieldStrength_T>([\d.]+)<", header).group(1)), 1),
                scanner=re.search(r"<systemModel>([^<]+)<", header).group(1))
    unit = Path(path).stem
    out = []
    for i in central(len(kspace), config.FASTMRI_CENTRAL_SLICES if slices == "central" else len(kspace)):
        k = torch.from_numpy(kspace[i]).to(torch.complex64)
        k = (whiten @ k.reshape(len(k), -1)).reshape(k.shape)
        k = mri.fft2c(mri.center_crop(mri.ifft2c(k), *config.GRID)).numpy().astype(np.complex64)
        out.append(prepare(k, f"fastmri|{unit}|{i}", dataset="fastmri", unit=unit, acquisition=acquisition,
                           index=i, info=info))
    return out


def find_volumes(folder):
    """{name: path} of the brain volumes under `folder` with one of the five axial acquisitions."""
    found = {}
    for path in sorted(Path(folder).rglob("file_brain_*.h5")):
        if path.stem.split("_")[2] in config.CONTRAST:
            found[path.stem] = path
    return found
