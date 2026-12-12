"""Stopping scores of a reconstruction, and the quality labels they are calibrated against.

The scores use only what a scanner has during the acquisition. The labels compare with a fully
sampled reference and exist offline.
"""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity

from .mri import fft2c, support_region


def spread_map(samples):
    """Per-pixel disagreement of the posterior samples.

    (1 + 1/K) times their variance: the expected squared distance between the mean of K samples
    and one further draw. For two samples this is 3/4 |x1 - x2|^2.
    """
    k = len(samples)
    return (1 + 1 / k) * (samples - samples.mean(0)).abs().square().sum(0) / (k - 1)


def region_mean(image, region):
    return float(image[region].mean())


def probe_normalization(probe, sens, floor=1e-12):
    """Support region and signal power of the probe reconstruction.

    Both stay fixed for all later levels of the slice, so a score cannot change because its
    normalization did.
    """
    sens_power = np.square(np.abs(sens)).sum(0)
    support = sens_power > 1e-6
    region = support_region(probe, sens_power) & support
    if not region.any():
        region = support
    power = float(np.mean(np.square(np.abs(probe[region])), dtype=np.float64))
    return region, max(power, floor)


def data_snr(measurement):
    """Signal-to-noise ratio of the acquired samples."""
    acquired = torch.from_numpy((measurement.averages > 0).astype(np.float32)).to(measurement.kspace.device)
    n = float(acquired.sum()) * measurement.kspace.shape[1] * measurement.kspace.shape[0]
    energy = float((acquired * measurement.kspace).abs().square().sum())
    return energy / (n * measurement.noise_variance) - 1.0


def consistency_residual(measurement, mean):
    """Residual of the mean reconstruction on the acquired lines, relative to the noise power."""
    k = measurement.kspace
    averages = torch.from_numpy(measurement.averages.astype(np.float32)).to(k.device)
    per_column = averages * (k - fft2c(measurement.op.sens * mean[None])).abs().square().sum((0, 1))
    acquired = averages > 0
    n = float(acquired.sum()) * k.shape[0] * k.shape[1]
    return float(per_column[acquired].sum()) / (n * measurement.noise_variance)


def vif(reference, image, data_range, scales=4, noise=2.0):
    """Pixel-domain visual information fidelity (Sheikh and Bovik, 2006) over four scales."""
    def smooth(a, size):
        radius, sd = (size - 1) // 2, size / 5.0
        return gaussian_filter(a, sd, truncate=radius / sd, mode="constant")[radius:-radius, radius:-radius]

    ref = np.asarray(reference, np.float64) * (255.0 / data_range)
    img = np.asarray(image, np.float64) * (255.0 / data_range)
    eps, kept, total = 1e-10, 0.0, 0.0
    for scale in range(1, scales + 1):
        size = 2 ** (scales - scale + 1) + 1
        if scale > 1:
            ref, img = smooth(ref, size)[::2, ::2], smooth(img, size)[::2, ::2]
        mu_r, mu_i = smooth(ref, size), smooth(img, size)
        var_r = np.maximum(smooth(ref * ref, size) - mu_r * mu_r, 0.0)
        var_i = np.maximum(smooth(img * img, size) - mu_i * mu_i, 0.0)
        cov = smooth(ref * img, size) - mu_r * mu_i
        gain = cov / (var_r + eps)
        distortion = var_i - gain * cov
        flat = var_r < eps
        gain[flat], distortion[flat], var_r[flat] = 0.0, var_i[flat], 0.0
        empty = var_i < eps
        gain[empty], distortion[empty] = 0.0, 0.0
        negative = gain < 0
        distortion[negative], gain[negative] = var_i[negative], 0.0
        distortion = np.maximum(distortion, eps)
        kept += float(np.sum(np.log10(1.0 + gain * gain * var_r / (distortion + noise))))
        total += float(np.sum(np.log10(1.0 + var_r / noise)))
    return kept / total if total > 0 else float("nan")


def structural_labels(mean, reference, region):
    """SSIM, VIF and PSNR of the magnitude image against the reference magnitude.

    The data range is the peak of the reference inside the evaluation region. `ssim` averages
    the SSIM map over that region and `ssim_image` over the whole image.
    """
    ref, img = np.asarray(reference, np.float64), np.asarray(mean, np.float64)
    data_range = float(ref[region].max())
    whole, ssim_map = structural_similarity(ref, img, data_range=data_range, full=True)
    mse = float(np.mean(np.square(ref - img)[region]))
    return dict(ssim=float(ssim_map[region].mean()), ssim_image=float(whole), vif=vif(ref, img, data_range),
                psnr_magnitude=float(10 * np.log10(data_range ** 2 / max(mse, 1e-20))))
