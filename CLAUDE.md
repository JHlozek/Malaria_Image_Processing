# Project context for Claude

This repository preprocesses malaria-parasite microscope images and trains CNN models that
predict a compound's mechanism of action (MoA). It runs on a SLURM cluster. The person using it
is usually a new user with limited command-line experience: explain commands in plain language,
give copy-pasteable commands one at a time, and say which folder to be in.

## Two steps
1. **Step 1 – preprocessing** (`step1_preprocessing/`): `.czi` files -> 160x160 16-bit `.png` crops, one per cell x channel x z-slice.
2. **Step 2 – training** (`step2_training/`): trains the CNN on those images (GPU job).

## How it fits together
- `config.sh` is the single place for cluster settings and for the replicate Step 1 processes. All shell scripts `source` it. Paths are built from `$USER` and `WORK_DIR` (`/scratch/$USER/malaria_moa`).
- `submit_compound.sh <compound...>` checks inputs and runs `sbatch preprocess_job.sh` once per compound. `preprocess_job.sh` copies the raw files to scratch, (DMSO only) runs `preprocessing_dmso_metrics_images.py`, then `preprocessing_dmso_scaling.py`, then optionally zips and deletes the raw copy.
- **DMSO must be processed first.** The DMSO run writes per-well metrics CSVs and a `metrics_complete` marker to `$METRICS_DIR`; `preprocessing_dmso_scaling.py` combines the CSVs and uses the median 1st/99th intensity percentile per channel to scale every compound. `submit_compound.sh` refuses non-DMSO compounds until the marker exists.
- Compounds are submitted a few at a time on purpose: scratch cannot hold all raw files at once. Do not convert to a SLURM job array or submit everything at once.
- `czi_helpers.py` holds the cell-finding logic and its thresholds (area, size, focus cut-off, crop size). Both Step 1 scripts must use the same logic, so change thresholds only there.
- Images are written to `$IMAGE_DIR/<concentration>/<replicate>/<compound>/well_<well>_tile_<n>_img_<n>_channel_<c>_z<z>.png`. Older data may have `well__B2` (double underscore); `train_moa.py` accepts both.
- `submit_training.sh <replicate_split|well_split>` runs `training_job.sh`, which runs `train_moa.py` with `training_config.yaml`. Every run writes to a new folder in `$RESULTS_DIR` (curves, confusion matrices, UMAP, predictions, `model.keras`, `settings_used.yaml`).
- Two conda environments (installed with `conda env create -p`): preprocessing (small) and training (TensorFlow 2.14 / Keras 2.14, CUDA).

## When asked to change things
- Prefer changing `config.sh` / `training_config.yaml` over editing Python.
- Keep scripts readable for non-programmers: plain comments, small functions, clear error messages.
- Never run heavy work on a login node; use `sbatch` (or `srun --pty` for an interactive session).

## Converting to a laptop
- Step 2: `python step2_training/train_moa.py --split <well_split|replicate_split> --config step2_training/training_config.yaml --images-dir <folder> --results-dir <folder>`. Needs the training environment (`environment_training.yaml`; drop `cudatoolkit`/`cudnn` and use `tensorflow` without GPU if the laptop has no NVIDIA GPU). Images must be in the layout above. On Windows, use Anaconda Prompt or WSL.
- Step 1: `preprocess_job.sh` is bash + SLURM specific. For a laptop, write a plain loop that calls the two Python scripts (metrics first for DMSO, then scaling for every compound), or a Python/PowerShell equivalent. Raw `.czi` files are large; processing is slow without a cluster.
- Always ask the person's operating system and whether they have an NVIDIA GPU first.

## Known caveats (check before changing results-affecting code)
- `replicate_split` splits images **randomly** within the chosen replicate(s), so images from the same well can be in both training and test sets. `well_split` is the stricter test.
- In `well_split`, the held-out wells are divided 20% test / 80% validation (`heldout_test_fraction`), matching the original notebook. The validation share steers early stopping and learning-rate reduction.
- Cluster-specific values the maintainer must fill in `config.sh`: `EMAIL`, `SLURM_GPU_PARTITION`, `SLURM_GPU_OPTION`.
