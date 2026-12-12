"""Multi-coil building blocks: centred FFTs, noise whitening, coil maps and coil combination.

K-space is whitened before anything else, so every acquired sample carries complex noise of unit
variance. Images are divided by a scale taken from the calibration lines, which no mask removes.
"""
import numpy as np
import sigpy
import sigpy.mri
import torch
from scipy.ndimage import binary_fill_holes, gaussian_filter


def fft2c(x):
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    x = torch.fft.fft2(x, norm="ortho")
    return torch.fft.fftshift(x, dim=(-2, -1))


def ifft2c(x):
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    x = torch.fft.ifft2(x, norm="ortho")
    return torch.fft.fftshift(x, dim=(-2, -1))


def ifft2c_numpy(k):
    k = np.fft.ifftshift(k, axes=(-2, -1))
    return np.fft.fftshift(np.fft.ifft2(k, axes=(-2, -1), norm="ortho"), axes=(-2, -1))


def frequency_grid(height, width):
    """Centred frequencies in cycles per pixel, shaped (H, 1) and (1, W)."""
    return (np.arange(height) - height // 2)[:, None] / height, (np.arange(width) - width // 2)[None, :] / width


def center_crop(x, height, width):
    """Crop the last two axes around the centre, zero-padding where the input is smaller."""
    h, w = x.shape[-2:]
    pad_h, pad_w = max(0, height - h), max(0, width - w)
    if pad_h or pad_w:
        x = torch.nn.functional.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
        h, w = x.shape[-2:]
    top, left = (h - height) // 2, (w - width) // 2
    return x[..., top:top + height, left:left + width]


def covariance(samples):
    """Sample covariance (coils, coils) of k-space patches shaped (..., coils, h, w)."""
    v = np.concatenate([np.moveaxis(p, -3, 0).reshape(p.shape[-3], -1) for p in samples], axis=1)
    return (v @ v.conj().T) / v.shape[1]


def whitening_matrix(psi):
    """W with W psi W^H = I."""
    chol = np.linalg.cholesky(psi + 1e-12 * np.eye(len(psi)) * np.real(np.trace(psi)))
    return np.linalg.inv(chol)


def espirit(kspace, calib_width, crop):
    """ESPIRiT coil maps (coils, H, W) from the central calibration block."""
    app = sigpy.mri.app.EspiritCalib(kspace.astype(np.complex64), calib_width=calib_width, thresh=0.02,
                                     crop=crop, device=sigpy.cpu_device, show_pbar=False)
    return np.asarray(app.run()).astype(np.complex64)


def combine(kspace, sens):
    """Coil-combined image of whitened k-space, and the sum of squared coil maps."""
    coils = ifft2c_numpy(kspace)
    power = (np.abs(sens) ** 2).sum(0)
    image = np.where(power > 1e-6, (sens.conj() * coils).sum(0) / np.maximum(power, 1e-6), 0)
    return image.astype(np.complex64), power.astype(np.float32)


def combined_noise_variance(sens_power, acquired_fraction):
    """Per-pixel noise variance of `combine` on whitened, fully sampled k-space."""
    return np.where(sens_power > 1e-6, acquired_fraction / np.maximum(sens_power, 1e-6), 0).astype(np.float32)


def calibration_scale(kspace, n_lines):
    """99th percentile of the root-sum-of-squares image of the central lines."""
    w = kspace.shape[-1]
    center = slice(w // 2 - n_lines // 2, w // 2 + n_lines // 2)
    low = np.zeros_like(kspace)
    low[..., center] = kspace[..., center]
    return float(np.quantile(np.sqrt((np.abs(ifft2c_numpy(low)) ** 2).sum(0)), 0.99))


def support_region(image, sens_power, fraction=0.08, blur=2.0):
    """Pixels whose smoothed magnitude exceeds a fraction of its 99th percentile, holes filled."""
    smooth = gaussian_filter(np.abs(image), blur)
    return binary_fill_holes((smooth > fraction * np.quantile(smooth, 0.99)) & (sens_power > 1e-6))
