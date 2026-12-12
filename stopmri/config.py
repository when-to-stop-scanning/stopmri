"""Acquisition schedules and reconstruction settings of the paper."""

SEED = 2027
STEPS = 30            # denoising steps per reconstruction
SAMPLES = 2           # posterior samples per level
SIGMA_MAX = 10.0
CG_ITERATIONS = 10
GRID = (384, 320)     # image grid of the diffusion prior
ACS_LINES = 16        # central lines that every level acquires; ESPIRiT calibrates on them

# A level is the acceleration R of a nested mask. The first level is the probe, which is
# always acquired and never a stopping level.
FASTMRI_LEVELS = (16, 8, 6, 4, 3, 2, 1.5, 1)
M4RAW_LEVELS = (8, 4, 3, 2, 1.5, 1, 0.5)    # 0.5 is every line with a second signal average

# Posterior-variance factor of the data-consistency step; 1 for levels not listed and on M4Raw.
FASTMRI_KAPPA = {16: 3.0, 8: 3.0, 6: 2.0}

FASTMRI_CENTRAL_SLICES = 3
M4RAW_CENTRAL_SLICES = (7, 10)              # of 18 per sequence
M4RAW_CONTRASTS = ("T1", "T2")
M4RAW_REPETITIONS = 3                       # 0 is acquired, 1 is the second average, 2 the reference
M4RAW_FIELD = 0.3

# fastMRI acquisition name -> contrast that shares a quality target and a threshold
CONTRAST = {"AXT2": "T2", "AXT1POST": "T1POST", "AXT1": "T1", "AXT1PRE": "T1", "AXFLAIR": "FLAIR"}

LEVELS = {"fastmri": FASTMRI_LEVELS, "m4raw": M4RAW_LEVELS}
TARGET_LEVEL = {"fastmri": 4, "m4raw": 2}   # the target is the median error at this level
ALPHA = 0.05
SPLITS = 200
