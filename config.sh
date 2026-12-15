#!/bin/bash
# =============================================================================
# config.sh  -  the settings file for the whole project
# =============================================================================
# This is the only file you normally need to edit (use:  nano config.sh).
#
# Rules:  * NO spaces around the "=" sign
#         * keep the "quote marks"
#         * lines starting with # are notes for humans and are ignored
#
# Sections 1 and 2: set once, the first time you use the project.
# Section 3:        change for every new replicate (Step 1).
# Section 4:        used by Step 2 (model training).
# =============================================================================


# ---- 1. About you (set once) ------------------------------------------------
EMAIL="your.name@uct.ac.za"     # SLURM can email you when a job finishes or fails
MAIL_TYPE="END,FAIL"            # use NONE if you do not want emails
SLURM_ACCOUNT="h3d"             # the accounting group your jobs are charged to


# ---- 2. Where things live on the cluster (set once) -------------------------
# $USER is filled in automatically with your own cluster username.
WORK_DIR="/scratch/$USER/malaria_moa"      # everything the pipeline creates goes here
ENV_DIR="/scratch/$USER/conda_envs"        # where the two conda environments are installed
CONDA_MODULE="python/miniconda3-py3.12"    # the cluster module that provides conda


# ---- 3. Step 1 (preprocessing) - CHANGE THESE FOR EVERY NEW REPLICATE --------
REPLICATE="rep6"                # "rep" followed by the number, e.g. rep1 ... rep6
CONCENTRATION="10xIC50"         # e.g. 3xIC50 or 10xIC50

# The folder on the shared drive that contains one sub-folder per compound
# (DMSO, MMV048, ...). Each compound sub-folder holds the .czi files.
RAW_DATA_DIR="/scratch/ami/visitors/H3D/Hannah Asiki/Large panels_fixed cells_Nov2026/REP6_reimage/10xIC50"

SLURM_PARTITION="ada"           # ordinary (CPU) nodes
TIME_PREPROCESS="10:00:00"      # maximum run time of ONE compound job (hh:mm:ss)

# Scratch space is limited, so by default the copy of the raw .czi files is
# deleted once a compound has finished. (The originals on the shared drive are
# never touched.) The finished .png images are always kept.
DELETE_RAW_COPY="yes"           # "yes" or "no"
MAKE_ZIP="no"                   # "yes" also makes a .zip of each compound's images (for downloading)


# ---- 4. Step 2 (model training) ---------------------------------------------
# Training needs a GPU node. Ask the cluster helpdesk (or look in the cluster
# documentation) for the GPU partition name and how to request one GPU.
SLURM_GPU_PARTITION="CHANGE_ME"       # name of the GPU partition
SLURM_GPU_OPTION="--gres=gpu:1"       # how this cluster asks for one GPU (may differ!)
TIME_TRAIN="12:00:00"                 # maximum run time of a training job (hh:mm:ss)


# =============================================================================
# DO NOT EDIT BELOW THIS LINE  (folder names worked out from the settings above)
# =============================================================================
IMAGE_DIR="$WORK_DIR/images"                                  # Step 1 output = Step 2 input
METRICS_DIR="$WORK_DIR/metrics/$CONCENTRATION/$REPLICATE"     # DMSO intensity targets
RAW_COPY_ROOT="$WORK_DIR/raw_copy/$CONCENTRATION/$REPLICATE"  # temporary copy of the .czi files
ZIP_DIR="$WORK_DIR/zips/$CONCENTRATION/$REPLICATE"
RESULTS_DIR="$WORK_DIR/results"                               # Step 2 output
LOG_DIR="$WORK_DIR/logs"
PREPROCESS_ENV="$ENV_DIR/malaria-preprocessing"
TRAINING_ENV="$ENV_DIR/malaria-training"
