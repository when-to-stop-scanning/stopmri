"""Posterior sampling with a diffusion prior and conjugate-gradient data consistency."""
import pickle
import sys
from pathlib import Path

import torch

from .mri import fft2c, ifft2c

ADPS = Path(__file__).resolve().parents[1] / "external" / "adps"


def load_prior(checkpoint, device, adps=ADPS):
    """The supervised EDM network of Aali et al. (2025).

    The checkpoint is a pickle of the network object, so their code has to be importable.
    """
    if not (Path(adps) / "torch_utils").is_dir():
        raise FileNotFoundError(f"{adps} is empty; run `git submodule update --init`")
    sys.path.insert(0, str(adps))
    with open(Path(checkpoint) / "network-snapshot.pkl", "rb") as f:
        net = pickle.load(f)["ema"]
    return net.to(device).eval().requires_grad_(False)


def complex_denoiser(net):
    """Wrap a two-channel network as a function of complex images (batch, H, W) and a noise level."""
    def denoise(x, sigma):
        sigma = torch.full((x.shape[0],), float(sigma), device=x.device)
        out = net(torch.stack([x.real, x.imag], 1).float(), sigma).float()
        return torch.complex(out[:, 0], out[:, 1])
    return denoise


def sigma_schedule(steps, sigma_max, sigma_min=0.002, rho=7.0):
    """Noise levels of Karras et al. (2022), from sigma_max down to sigma_min."""
    i = torch.arange(steps, dtype=torch.float64)
    sigmas = (sigma_max ** (1 / rho) + i / (steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return sigmas.float()


def data_consistency(op, residual, prior_variance, noise_variance, iterations):
    """Solve (A^H A + noise_variance / P) d = A^H residual for every image of the batch.

    P is the covariance of the clean image around the denoised one, diagonal in k-space with
    entries `prior_variance`, so the correction d is the posterior mean under that Gaussian.
    """
    precision = noise_variance / prior_variance.clamp(min=1e-30)

    def normal(d):
        return op.adjoint(op.forward(d)) + ifft2c(precision * fft2c(d))

    def dot(a, b):
        return (a.conj() * b).real.sum(dim=(-2, -1))

    b = op.adjoint(residual)
    x = torch.zeros_like(b)
    r = b.clone()
    d = r.clone()
    rr = dot(r, r)
    for _ in range(iterations):
        nd = normal(d)
        step = rr / dot(d, nd).clamp(min=1e-30)
        x = x + step[:, None, None] * d
        r = r - step[:, None, None] * nd
        rr_new = dot(r, r)
        d = r + (rr_new / rr.clamp(min=1e-30))[:, None, None] * d
        rr = rr_new
    return x


@torch.no_grad()
def sample(denoise, measurement, sigmas, kappa=1.0, cg_iterations=10, seed=0):
    """Draw one posterior sample per member of the measurement batch.

    Each step denoises, pulls the estimate towards the measured lines, and adds fresh noise of
    the next level. `kappa` scales the variance 2 sigma^2 assumed for the denoised estimate.
    """
    op, y = measurement.op, measurement.y
    batch, _, height, width = y.shape
    generator = torch.Generator(device=y.device).manual_seed(int(seed))

    def noise():
        return torch.complex(torch.randn((batch, height, width), generator=generator, device=y.device),
                             torch.randn((batch, height, width), generator=generator, device=y.device))

    x = float(sigmas[0]) * noise()
    for i, sigma in enumerate(sigmas):
        sigma = float(sigma)
        x0 = denoise(x, sigma)
        prior_variance = torch.full((height, width), kappa * (2.0 * sigma ** 2), device=y.device)
        x0 = x0 + data_consistency(op, y - op.forward(x0), prior_variance, measurement.noise_variance, cg_iterations)
        if i == len(sigmas) - 1:
            return x0
        x = x0 + float(sigmas[i + 1]) * noise()
