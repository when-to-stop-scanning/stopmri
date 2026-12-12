"""Small synthetic inputs shared by the tests."""
import numpy as np
import pandas as pd
import torch

from stopmri import config
from stopmri.acquisition import Slice
from stopmri.mri import fft2c


def phantom(height=32, width=24, coils=4, repetitions=1, seed=0, scale=100.0):
    """A slice with smooth coil maps and a disc as object, in k-space with unit noise variance."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j]
    image = ((x ** 2 + y ** 2) < 0.5) * np.exp(1j * x)
    angles = np.linspace(0, 2 * np.pi, coils, endpoint=False)
    sens = np.stack([np.exp(-((x - 0.8 * np.cos(a)) ** 2 + (y - 0.8 * np.sin(a)) ** 2)) for a in angles])
    sens = (sens / np.sqrt((sens ** 2).sum(0))).astype(np.complex64)
    clean = fft2c(torch.from_numpy(sens * image)).numpy()
    noise = rng.normal(scale=np.sqrt(0.5), size=(2, repetitions, *clean.shape))
    return Slice(key="phantom", dataset="fastmri", unit="phantom", acquisition="AXT2", index=0,
                 kspace=(scale * clean + noise[0] + 1j * noise[1]).astype(np.complex64), sens=sens,
                 acquired=np.ones(width, bool), scale=scale, n_center=8,
                 reference=image.astype(np.complex64), reference_noise=np.zeros((height, width), np.float32),
                 region=np.abs(image) > 0, info=dict(contrast="T2", coils=coils, field=3.0, scanner="none"))


def records(units=40, slices=3, seed=0):
    """fastMRI-like records in which the error falls with the level and both scores track it."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(units):
        contrast = "T2" if u % 2 else "T1"
        for s in range(slices):
            difficulty = rng.lognormal(sigma=0.5)
            for level in config.FASTMRI_LEVELS:
                error = 0.002 * difficulty * level * rng.lognormal(sigma=0.1)
                rows.append(dict(dataset="fastmri", unit=f"volume{u:03d}", acquisition="AX" + contrast, slice=s,
                                 contrast=contrast, level=level, cost=1 / level, error=error,
                                 spread=error * rng.lognormal(sigma=0.2), change=error * rng.lognormal(sigma=0.2),
                                 spread_ref=error * rng.lognormal(sigma=0.2),
                                 change_ref=error * rng.lognormal(sigma=0.2)))
    return pd.DataFrame(rows)
