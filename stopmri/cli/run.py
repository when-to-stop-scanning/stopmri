"""Reconstruct every acquisition level of a cohort and record stopping scores and quality labels.

    stopmri-run --out results/central --checkpoint checkpoints/edm/supervised_R=1 \\
        --fastmri data/fastmri/multicoil_val --m4raw data/m4raw

Each fastMRI volume and each M4Raw subject is written to <out>/units/ when it is finished, and
a finished unit is skipped on the next start. Shards of one run can therefore share --out.
Once all units exist they are joined into <out>/records.jsonl.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .. import config, records
from ..acquisition import random_motion, stable_seed
from ..cascade import reconstruct
from ..data import fastmri, m4raw
from ..sampler import complex_denoiser, load_prior, sigma_schedule

MOTION_SALT = "motion_v2"   # seeds the motion of each slice; kept from the run behind the paper


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="folder with network-snapshot.pkl")
    p.add_argument("--fastmri", type=Path, help="folder with fastMRI multi-coil brain .h5 files")
    p.add_argument("--m4raw", type=Path, help="folder with M4Raw .h5 files")
    p.add_argument("--units", type=Path, help="text file with the volumes or subjects to run, one per line")
    p.add_argument("--slices", choices=("central", "all"), default="central",
                   help="central: three slices per fastMRI volume, two per M4Raw sequence")
    p.add_argument("--noise", choices=("retrospective", "probe"), default="retrospective",
                   help="coil noise covariance from the stored k-space or from probe data only")
    p.add_argument("--motion", action="store_true", help="shift the object by half a pixel during the scan")
    p.add_argument("--replicate", type=int, default=0, help="n > 0 draws another sampler noise")
    p.add_argument("--images", action="store_true", help="also save the mean reconstruction of every level")
    p.add_argument("--steps", type=int, default=config.STEPS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--shard", default="0/1", metavar="I/N", help="run every N-th unit, starting at I")
    p.add_argument("--limit", type=int, help="stop after this many units per dataset")
    return p.parse_args(argv)


def cohort(args):
    """[(dataset, unit, function that loads its slices)] in a fixed order."""
    wanted = set(args.units.read_text().split()) if args.units else None
    units = []
    if args.fastmri:
        volumes = [(name, path) for name, path in fastmri.find_volumes(args.fastmri).items()
                   if wanted is None or name in wanted]
        for name, path in volumes[:args.limit]:
            units.append(("fastmri", name, lambda path=path: fastmri.read_volume(path, args.slices, args.noise)))
    if args.m4raw:
        subjects = [(subject, sequences) for subject, sequences in m4raw.find_sequences(args.m4raw).items()
                    if (wanted is None or subject in wanted)
                    and all(len(sequences.get(c, [])) >= config.M4RAW_REPETITIONS for c in config.M4RAW_CONTRASTS)]
        for subject, sequences in subjects[:args.limit]:
            units.append(("m4raw", subject, lambda subject=subject, sequences=sequences: [
                s for c in config.M4RAW_CONTRASTS
                for s in m4raw.read_sequence(sequences[c], subject, c, args.slices, args.noise)]))
    return units


def settings(args):
    snapshot = (args.checkpoint / "network-snapshot.pkl").read_bytes()
    return dict(steps=args.steps, samples=config.SAMPLES, sigma_max=config.SIGMA_MAX, slices=args.slices,
                noise=args.noise, motion=args.motion, replicate=args.replicate,
                fastmri_levels=config.FASTMRI_LEVELS, m4raw_levels=config.M4RAW_LEVELS,
                checkpoint_sha256=hashlib.sha256(snapshot).hexdigest())


def main(argv=None):
    args = parse(argv)
    index, count = map(int, args.shard.split("/"))
    units = cohort(args)
    if not units:
        raise SystemExit("no units found: give --fastmri and/or --m4raw")

    args.out.mkdir(parents=True, exist_ok=True)
    current = json.loads(json.dumps(settings(args)))
    saved = args.out / "settings.json"
    if saved.exists() and json.loads(saved.read_text()) != current:
        raise SystemExit(f"{args.out} holds a run with other settings; use another --out")
    saved.write_text(json.dumps(current, indent=2) + "\n")

    # TF32 and the seeds are those of the paper's runs.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    denoise = complex_denoiser(load_prior(args.checkpoint, args.device))
    sigmas = sigma_schedule(args.steps, config.SIGMA_MAX).to(args.device)

    mine = units[index::count]
    for n, (dataset, unit, load) in enumerate(mine, 1):
        target = args.out / "units" / f"{unit}.jsonl"
        if target.exists():
            continue
        rows = []
        for s in load():
            if not s.region.any():
                print(f"skipped {s.key}: no signal inside the coil-map support", flush=True)
                continue
            motion = random_motion(stable_seed(s.key, MOTION_SALT)) if args.motion else None
            images = {} if args.images else None
            rows += reconstruct(s, config.LEVELS[dataset], denoise, sigmas, samples=config.SAMPLES,
                                kappa=config.FASTMRI_KAPPA if dataset == "fastmri" else None, device=args.device,
                                motion=motion, replicate=f"S{args.replicate}" if args.replicate else None,
                                images=images)
            if images:
                folder = args.out / "images"
                folder.mkdir(exist_ok=True)
                np.savez_compressed(folder / f"{unit}_{s.acquisition}_{s.index}.npz", reference=s.reference,
                                    region=s.region, **{f"R{level:g}": image for level, image in images.items()})
        records.write(target, rows)
        print(f"{n}/{len(mine)} {dataset} {unit}: {len(rows)} records", flush=True)

    finished = sorted((args.out / "units").glob("*.jsonl"))
    if {f.stem for f in finished} >= {unit for _, unit, _ in units}:
        (args.out / "records.jsonl").write_text("".join(f.read_text() for f in finished))
        print(f"wrote {args.out / 'records.jsonl'} with {len(finished)} units")


if __name__ == "__main__":
    main()
