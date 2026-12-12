import torch

from stopmri import scores
from stopmri.acquisition import measure
from stopmri.sampler import data_consistency, sample, sigma_schedule

from synthetic import phantom


def test_sigma_schedule_runs_from_the_largest_to_the_smallest_level():
    sigmas = sigma_schedule(30, 10.0)
    assert sigmas[0] == 10.0 and abs(float(sigmas[-1]) - 0.002) < 1e-6
    assert (sigmas[1:] < sigmas[:-1]).all()


def test_data_consistency_recovers_a_fully_sampled_image():
    s = phantom()
    m = measure(s, 1, 1, "cpu")
    flat = torch.full(s.reference.shape, 1e6)
    image = data_consistency(m.op, m.y, flat, m.noise_variance, iterations=10)[0]
    assert torch.allclose(image, torch.from_numpy(s.reference), atol=0.05)


def test_samples_agree_where_the_data_decide():
    """A prior without information leaves the unmeasured lines to chance, so the spread falls with the level."""
    s = phantom()
    sigmas = sigma_schedule(4, 10.0)
    region = torch.from_numpy(s.region)
    spread = [scores.region_mean(scores.spread_map(sample(lambda x, sigma: x, measure(s, level, 2, "cpu"), sigmas)),
                                 region) for level in (8, 2, 1)]
    assert spread[0] > spread[1] > spread[2]


def test_sampling_is_deterministic_given_the_seed():
    s = phantom()
    sigmas = sigma_schedule(3, 10.0)
    m = measure(s, 4, 2, "cpu")
    a = sample(lambda x, sigma: 0.5 * x, m, sigmas, seed=7)
    b = sample(lambda x, sigma: 0.5 * x, m, sigmas, seed=7)
    assert torch.equal(a, b)
