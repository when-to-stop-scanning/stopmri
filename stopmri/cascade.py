"""Reconstruct one slice at every level of its schedule and record scores and labels."""
import time

import numpy as np
import torch

from . import scores
from .acquisition import measure, stable_seed
from .sampler import sample


@torch.no_grad()
def reconstruct(s, levels, denoise, sigmas, *, samples=2, kappa=None, device="cuda", motion=None,
                replicate=None, images=None):
    """One record per level of slice `s`, from the probe (levels[0]) to the last level.

    Spread and change are stored twice: normalized by the region and power of the probe
    reconstruction, as a scanner would compute them, and by those of the reference
    (`spread_ref`, `change_ref`), which serves as a comparison. `replicate` names another draw
    of the sampler noise. If `images` is a dict, it receives the mean reconstruction per level.
    """
    kappa = kappa or {}
    reference = torch.from_numpy(np.ascontiguousarray(s.reference)).to(device)
    noise = torch.from_numpy(np.ascontiguousarray(s.reference_noise, dtype=np.float32)).to(device)
    region = torch.from_numpy(s.region).to(device)
    signal_power = scores.region_mean(reference.abs().square() - noise, region)
    peak = float(reference.abs()[region].max())
    reference_magnitude = np.abs(s.reference)

    records, previous = [], None
    for level in levels:
        started = time.time()
        m = measure(s, level, samples, device, motion)
        # The seed is built as in the runs behind the paper, where the two-average level carried no acceleration.
        seed = stable_seed(s.key, "sample", None if level == 0.5 else level, samples, *filter(None, [replicate]))
        x = sample(denoise, m, sigmas, kappa.get(level, 1.0), seed=seed)
        mean = x.mean(0)
        if previous is None:
            probe_region, probe_power = scores.probe_normalization(mean.cpu().numpy(), s.sens)
            probe_region = torch.tensor(probe_region, dtype=torch.bool, device=device)
            change = change_ref = float("nan")
        else:
            moved = (x[0] - previous).abs().square()
            change = scores.region_mean(moved, probe_region) / probe_power
            change_ref = scores.region_mean(moved, region) / max(signal_power, 1e-12)
        disagreement = scores.spread_map(x)
        mse = scores.region_mean((mean - reference).abs().square() - noise, region)
        record = dict(
            dataset=s.dataset, unit=s.unit, acquisition=s.acquisition, slice=s.index, **s.info,
            level=level, cost=m.cost, lines=m.n_lines,
            error=mse / signal_power,
            spread=scores.region_mean(disagreement, probe_region) / probe_power, change=change,
            spread_ref=scores.region_mean(disagreement, region) / signal_power, change_ref=change_ref,
            snr=scores.data_snr(m), dc_residual=scores.consistency_residual(m, mean),
            mse=mse, signal_power=signal_power, reference_noise=scores.region_mean(noise, region),
            psnr=float(10 * np.log10(peak ** 2 / max(mse, 1e-12))),
            **scores.structural_labels(mean.abs().float().cpu().numpy(), reference_magnitude, s.region),
            probe_power=probe_power, probe_pixels=int(probe_region.sum()), pixels=int(s.region.sum()),
            seed=seed, seconds=time.time() - started)
        if motion is not None:
            record.update(motion_onset=motion["onset"], motion_dx=motion["dx"], motion_dy=motion["dy"])
        records.append(record)
        if images is not None:
            images[level] = mean.cpu().numpy()
        previous = x[0]
    return records
