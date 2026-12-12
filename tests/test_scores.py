import numpy as np
import torch

from stopmri import scores
from stopmri.mri import covariance, fft2c, ifft2c, whitening_matrix


def test_fourier_transforms_invert_each_other():
    x = torch.randn(3, 16, 12, dtype=torch.complex64)
    assert torch.allclose(ifft2c(fft2c(x)), x, atol=1e-5)


def test_whitening_gives_unit_covariance():
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    noise = np.einsum("ij,jhw->ihw", mix, rng.normal(size=(4, 64, 64)) + 1j * rng.normal(size=(4, 64, 64)))
    white = np.einsum("ij,jhw->ihw", whitening_matrix(covariance([noise])), noise)
    assert np.allclose(covariance([white]), np.eye(4), atol=1e-6)


def test_spread_vanishes_for_identical_samples():
    x = torch.randn(1, 8, 8, dtype=torch.complex64).repeat(2, 1, 1)
    assert float(scores.spread_map(x).max()) == 0


def test_spread_of_two_samples_is_three_quarters_of_their_squared_difference():
    x = torch.randn(2, 8, 8, dtype=torch.complex64)
    assert torch.allclose(scores.spread_map(x), 0.75 * (x[0] - x[1]).abs().square(), atol=1e-6)


def test_structural_labels_are_perfect_for_the_reference_itself():
    rng = np.random.default_rng(0)
    image = rng.random((64, 64)).astype(np.float32)
    labels = scores.structural_labels(image, image, np.ones((64, 64), bool))
    assert np.isclose(labels["ssim"], 1) and np.isclose(labels["vif"], 1, atol=1e-3)
