<h1 align="center">When to Stop Scanning</h1>
<h3 align="center">Reconstruction-Guided Adaptive MRI Acquisition</h3>

<p align="center">
  Carlo Schreiber &nbsp;·&nbsp; Karanpartap Singh &nbsp;·&nbsp; Ehsan Adeli<br>
  Stanford University
</p>

<p align="center">
  <a href="https://when-to-stop-scanning.github.io/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="docs/reproduce.md"><b>Reproduction guide</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>BibTeX</b></a>
</p>

<p align="center">
  <img src="docs/headline.png" width="900"
       alt="The three steps of reconstruction-guided acquisition for one fastMRI slice: nested acquisition, reconstruction scores, and the decision to stop or continue">
</p>

Conventional MRI protocols fix the amount of data before the scan begins. This repository implements a
stopping rule that adapts the acquisition length to the patient, using feedback from the images
reconstructed so far. The figure follows one fastMRI slice through the three steps.

1. Lines are acquired in a fixed nested order, so each acquisition level keeps all earlier lines.
2. After each level, a diffusion model draws two reconstructions from the same data. Their spread and
   their change since the previous level feed a fitted map that returns one score.
3. Acquisition stops at the first level whose score is at most a threshold. The thresholds are
   calibrated on fully sampled scans so that the fraction of slices missing a quality target stays
   within a chosen level.

## Installation

The code needs Python 3.10 or newer and a CUDA build of PyTorch.

```sh
git clone --recurse-submodules https://github.com/when-to-stop-scanning/stopmri.git
cd stopmri
pip install -e .
```

The diffusion prior is the supervised EDM checkpoint released with
[ADPS](https://github.com/utcsilab/ambient-diffusion-mri) (Aali et al., 2025), whose network code is
included as a submodule.

```sh
wget -O ambient_models.zip -L https://utexas.box.com/shared/static/axofnwib9kukdpa92ge4ays87dmuvpf7.zip
unzip ambient_models.zip 'edm/supervised_R=1/*' -d checkpoints
```

## Data

| Dataset | Access | Files |
|---|---|---|
| [NYU fastMRI](https://fastmri.med.nyu.edu/) brain, multi-coil validation set | free registration | `data/fastmri/multicoil_val/*.h5` |
| [M4Raw](https://zenodo.org/records/8056074) low-field brain, training and validation sets | public on Zenodo | `data/m4raw/**/*.h5` |

Both datasets are read in the format of their download, so no preparation step is needed.

## Usage

```sh
# Reconstruct every acquisition level and record the stopping scores and quality labels (GPU)
stopmri-run --out results/central --checkpoint checkpoints/edm/supervised_R=1 \
    --fastmri data/fastmri/multicoil_val --m4raw data/m4raw

# Calibrate the stopping rule and compare it with the optimized fixed protocol (CPU, two minutes)
stopmri-evaluate results/central
```

`stopmri-run` writes one JSON line per slice and acquisition level. It resumes after an interruption, and
`--shard I/N` splits a run across GPUs. `stopmri-evaluate` prints the saving over the fixed protocol
and the held-out violation rate for slice-wise and shared decisions.

## Reproducing the paper

The [reproduction guide](docs/reproduce.md) lists every run with its command and compute budget. Each
result has one script that takes the records of the runs it needs.

| Result | Command |
|---|---|
| Savings and violations (Table 1), split variability (Table 7) | `stopmri-evaluate results/central` |
| Whole-stack decisions (Table 1, Table 7) | `python paper/whole_stack.py results/whole_stack` |
| Decision rules (Table 2, Table 5) | `python paper/decision_rules.py results/central --out results/decision_rules.csv` |
| Score ablation (Table 5) | `python paper/score_ablation.py results/central` |
| Transfer across field strength and coil count (Table 3) | `python paper/transfer.py results/central` |
| Independent certification (Table 6) | `python paper/certification.py results/central` |
| Structural quality targets (Table 8) | `python paper/quality_targets.py results/central` |
| Timing model (Table 9) | `python paper/timing.py results/central results/whole_stack` |
| Cost against violation on every split (Figure 3) | `python paper/cost_risk_figure.py results/decision_rules.csv results/cost_risk.pdf` |
| Simulated motion (Appendix B) | `python paper/motion.py results/central results/motion` |
| Sampler noise (Appendix B) | `python paper/sampler_noise.py results/central results/replicate{1,2,3}` |
| Noise covariance from the probe (Appendix A) | `python paper/probe_noise.py results/central results/probe_noise` |

## Repository

| Path | Contents |
|---|---|
| `stopmri/acquisition.py` | nested acquisition levels and the measurement model |
| `stopmri/sampler.py` | posterior sampling with the diffusion prior and data consistency |
| `stopmri/scores.py` | spread, change, probe normalization, and quality labels |
| `stopmri/cascade.py` | one slice from the probe to the full acquisition |
| `stopmri/data/` | readers for fastMRI and M4Raw with coil maps, noise whitening, and references |
| `stopmri/calibration.py` | score maps, the threshold, and the optimized fixed protocol |
| `stopmri/evaluation.py` | paired calibration and test splits |
| `paper/` | one script per table, figure, and appendix experiment of the paper |
| `cohorts/` | the volumes and subjects of the smaller experiments |
| `tests/` | unit tests on synthetic data |

## Citation

```bibtex
@misc{schreiber2026whentostop,
  title  = {When to Stop Scanning: Reconstruction-Guided Adaptive {MRI} Acquisition},
  author = {Schreiber, Carlo and Singh, Karanpartap and Adeli, Ehsan},
  year   = {2026},
  note   = {Under review at Medical Imaging with Deep Learning (MIDL) 2027}
}
```

## License and acknowledgments

The code is released under the [MIT License](LICENSE). The diffusion prior and its network code belong to
ADPS, which this repository includes as a submodule under its own terms. fastMRI and M4Raw are distributed
by their owners under their own data use agreements. We thank the NYU fastMRI and M4Raw investigators and
study participants for making these datasets available. The scanner photograph in the figure is
[“MRI” by liz west](https://www.flickr.com/photos/calliope/7694882446/), used under the
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) license and cropped.
