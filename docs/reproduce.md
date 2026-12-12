# Reproduction guide

Every result of *When to Stop Scanning* comes from two steps. `stopmri-run` reconstructs slices at
every acquisition level on a GPU and writes records, one JSON line per slice and level. The
evaluation scripts then calibrate and test stopping rules on those records on a CPU.

## Setup

```sh
git clone --recurse-submodules https://github.com/when-to-stop-scanning/stopmri.git
cd stopmri
pip install -e ".[dev]"
pytest
```

The tests run on synthetic data in a few seconds and need neither a GPU nor the datasets.

**Checkpoint.** The prior is the supervised EDM model trained on fully sampled fastMRI brain data,
released with [ADPS](https://github.com/utcsilab/ambient-diffusion-mri).

```sh
wget -O ambient_models.zip -L https://utexas.box.com/shared/static/axofnwib9kukdpa92ge4ays87dmuvpf7.zip
unzip ambient_models.zip 'edm/supervised_R=1/*' -d checkpoints
sha256sum checkpoints/edm/supervised_R=1/network-snapshot.pkl
# 3026326373be54114c847088ba24205a7e0afd454c7caaff02410cbf379c37cc
```

**fastMRI.** Download the brain multi-coil validation set from https://fastmri.med.nyu.edu to
`data/fastmri/multicoil_val`. The cohort is every volume of the five axial acquisitions (T1, T1 before
and after contrast, T2, and FLAIR), 1,378 volumes in total.

**M4Raw.** Download `multicoil_train.zip` and `multicoil_val.zip` from
[Zenodo](https://zenodo.org/records/8056074) and unpack both under `data/m4raw`. The cohort is the 158
subjects of these two sets, each with a T1 and a T2 sequence of at least three repetitions.

## Runs

All runs share the settings of the paper: two posterior samples per level, 30 denoising steps, and the
acquisition levels in `stopmri/config.py`. GPU hours were measured on one NVIDIA H100.

| Run | Content | GPU hours |
|---|---|---|
| `central` | three central slices of 1,378 fastMRI volumes, two central slices of both sequences of 158 M4Raw subjects | 40 |
| `whole_stack` | every slice of 365 fastMRI volumes and of the 158 M4Raw subjects | 90 |
| `motion` | 36 T2 volumes with a simulated shift of half a pixel during the scan | 1 |
| `replicate1` to `replicate3` | 30 volumes and 30 subjects with other sampler noise | 2 each |
| `probe_noise` | 36 volumes and all M4Raw subjects with the noise covariance estimated from probe data | 4 |

```sh
CKPT=checkpoints/edm/supervised_R=1
FASTMRI=data/fastmri/multicoil_val
M4RAW=data/m4raw

stopmri-run --out results/central --checkpoint $CKPT \
    --fastmri $FASTMRI --m4raw $M4RAW --units cohorts/central.txt

stopmri-run --out results/whole_stack --checkpoint $CKPT --slices all \
    --fastmri $FASTMRI --m4raw $M4RAW --units cohorts/whole_stack.txt

stopmri-run --out results/motion --checkpoint $CKPT --motion \
    --fastmri $FASTMRI --units cohorts/motion.txt

for n in 1 2 3; do
    stopmri-run --out results/replicate$n --checkpoint $CKPT --replicate $n \
        --fastmri $FASTMRI --m4raw $M4RAW --units cohorts/replicates.txt
done

stopmri-run --out results/probe_noise --checkpoint $CKPT --noise probe \
    --fastmri $FASTMRI --m4raw $M4RAW --units cohorts/probe_noise.txt
```

A unit is one fastMRI volume or one M4Raw subject, and the files in `cohorts/` list the units of
each run. Each finished unit is written to `<out>/units/`, and a restart skips the units that are
already there. To use several GPUs, start the same command once per GPU with `--shard 0/4`,
`--shard 1/4`, and so on. The shards share `--out`, and the last one to finish joins all units into
`<out>/records.jsonl`.

`--steps 2 --limit 2 --device cpu` gives a quick check of an installation without a GPU. Its images
are not meaningful, but every stage of the pipeline runs.

## Results

Each script takes the run folders it needs and prints its table. The scripts run on a CPU and take
between a few seconds and eight minutes each.

| Paper | Command |
|---|---|
| Table 1, central rows, and Table 7 | `stopmri-evaluate results/central` |
| Table 1, whole-stack row, and Table 7 | `python paper/whole_stack.py results/whole_stack` |
| Table 2 and Table 5, decision rules | `python paper/decision_rules.py results/central` |
| Table 5, score ablation | `python paper/score_ablation.py results/central` |
| Table 3 | `python paper/transfer.py results/central` |
| Table 6 | `python paper/certification.py results/central` |
| Table 8 | `python paper/quality_targets.py results/central` |
| Table 9 | `python paper/timing.py results/central results/whole_stack` |
| Appendix B, simulated motion | `python paper/motion.py results/central results/motion` |
| Appendix B, sampler noise | `python paper/sampler_noise.py results/central results/replicate{1,2,3}` |
| Appendix A, noise calibration | `python paper/probe_noise.py results/central results/probe_noise` |

Figure 3 is drawn from the splits of the decision rules.

```sh
python paper/decision_rules.py results/central --out results/decision_rules.csv
python paper/cost_risk_figure.py results/decision_rules.csv results/cost_risk.pdf
```

Tables 1, 2, 5, 7, 8, and 9 draw the same 200 paired calibration and test splits from the seed in
`stopmri/config.py`. The transfer, certification, and appendix scripts describe their own protocol
in their first lines.

## Records

Each record describes one slice at one acquisition level.

| Field | Meaning |
|---|---|
| `dataset`, `unit`, `acquisition`, `slice` | where the slice comes from; a unit is a fastMRI volume or an M4Raw subject |
| `contrast`, `coils`, `field`, `scanner` | contrast group used for calibration, and acquisition hardware |
| `level`, `cost`, `lines` | acceleration, acquired line repetitions relative to one full acquisition, and acquired lines |
| `error` | squared error against the reference inside the evaluation region, corrected for reference noise and divided by the signal power |
| `mse`, `signal_power`, `reference_noise`, `pixels` | numerator and denominator of `error`, noise power of the reference, and size of the evaluation region |
| `spread`, `change` | the two stopping scores, normalized by the probe reconstruction |
| `probe_power`, `probe_pixels` | signal power and region size of the probe reconstruction, which define that normalization |
| `spread_ref`, `change_ref` | the same scores normalized by the reference, for comparison |
| `snr`, `dc_residual` | signal-to-noise ratio of the measured data and data-consistency residual of the reconstruction |
| `psnr`, `ssim`, `vif` | further quality labels of the mean reconstruction |
| `ssim_image`, `psnr_magnitude` | SSIM averaged over the whole image, and PSNR of the magnitude image |
| `seed`, `seconds` | seed of the sampler noise and time to reconstruct this level |
| `motion_onset`, `motion_dx`, `motion_dy` | with `--motion`, the fraction of the phase-encode lines after which the object shifts, and the shift in pixels |
