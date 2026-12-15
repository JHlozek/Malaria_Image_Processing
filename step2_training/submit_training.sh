#!/bin/bash
# =============================================================================
# submit_training.sh  -  start Step 2 (model training) as a SLURM job
# =============================================================================
# Run this from the step2_training folder.
#
#   ./submit_training.sh replicate_split     train on all images of a replicate, random split
#   ./submit_training.sh well_split          hold out one well per compound as the test data
#
# All choices are in training_config.yaml. Cluster settings are in ../config.sh
# Make sure Step 1 has finished for the replicate(s) you want to use.
# =============================================================================
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="$(cd "$SCRIPT_DIR/.." && pwd)/config.sh"
source "$CONFIG_FILE"

SPLIT="$1"
if [[ "$SPLIT" != "replicate_split" && "$SPLIT" != "well_split" ]]; then
    sed -n '3,10p' "${BASH_SOURCE[0]}"
    exit 1
fi

if [[ "$SLURM_GPU_PARTITION" == "CHANGE_ME" ]]; then
    echo "ERROR: set SLURM_GPU_PARTITION (and check SLURM_GPU_OPTION) in config.sh first."
    echo "       Ask the cluster helpdesk which partition has the GPU nodes."
    exit 1
fi
if [[ ! -d "$TRAINING_ENV" ]]; then
    echo "ERROR: the training conda environment is not installed yet: $TRAINING_ENV"
    echo "       Follow 'One-time setup' in the README."
    exit 1
fi
if [[ ! -d "$IMAGE_DIR" ]]; then
    echo "ERROR: no images found in $IMAGE_DIR - run Step 1 first."
    exit 1
fi

mkdir -p "$LOG_DIR" "$RESULTS_DIR"

# $SLURM_GPU_OPTION is deliberately NOT in quotes (it may hold more than one word, or be empty)
sbatch --job-name="train_${SPLIT}" \
       --account="$SLURM_ACCOUNT" \
       --partition="$SLURM_GPU_PARTITION" \
       $SLURM_GPU_OPTION \
       --nodes=1 --ntasks=1 \
       --time="$TIME_TRAIN" \
       --mail-user="$EMAIL" --mail-type="$MAIL_TYPE" \
       --output="$LOG_DIR/%x-%j.out" \
       --export=ALL,CONFIG_FILE="$CONFIG_FILE",SCRIPT_DIR="$SCRIPT_DIR",SPLIT="$SPLIT" \
       "$SCRIPT_DIR/training_job.sh"

echo
echo "Training job submitted. Check progress with:  squeue -u \$USER"
echo "Log file appears in: $LOG_DIR"
echo "Results will appear in: $RESULTS_DIR"
