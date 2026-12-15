#!/bin/bash
# =============================================================================
# submit_compound.sh  -  start Step 1 (preprocessing) for one or more compounds
# =============================================================================
# Run this from the step1_preprocessing folder.
#
#   ./submit_compound.sh --list              show the compound folders on the shared drive
#   ./submit_compound.sh DMSO                process DMSO  (ALWAYS DO THIS FIRST)
#   ./submit_compound.sh MMV048              process one compound
#   ./submit_compound.sh MMV048 O3 TCMDC     process several (each becomes its own job)
#
# Why DMSO first? The DMSO (control) cells decide how bright "normal" is for this
# replicate. Every other compound is scaled using those DMSO numbers, so they
# can only be processed after DMSO has finished.
#
# Why not everything at once? The raw .czi files are huge and scratch space is
# limited. Do a few compounds, let them finish, then do the next few.
#
# Settings (replicate, folders, email ...) are in ../config.sh
# =============================================================================
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="$(cd "$SCRIPT_DIR/.." && pwd)/config.sh"

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "ERROR: cannot find $CONFIG_FILE"
    exit 1
fi
source "$CONFIG_FILE"

if [[ $# -eq 0 ]]; then
    sed -n '3,16p' "${BASH_SOURCE[0]}"
    exit 1
fi

# ---- checks before anything is submitted -------------------------------------
if [[ ! -d "$RAW_DATA_DIR" ]]; then
    echo "ERROR: RAW_DATA_DIR does not exist: $RAW_DATA_DIR"
    echo "       Check the path in config.sh."
    exit 1
fi

if [[ "$1" == "--list" ]]; then
    echo "Compound folders in: $RAW_DATA_DIR"
    ls -1 "$RAW_DATA_DIR"
    exit 0
fi

if [[ ! -d "$PREPROCESS_ENV" ]]; then
    echo "ERROR: the conda environment is not installed yet: $PREPROCESS_ENV"
    echo "       Follow 'One-time setup' in the README first."
    exit 1
fi

mkdir -p "$LOG_DIR"
echo "Replicate: $REPLICATE   Concentration: $CONCENTRATION"

# ---- submit one job per compound ---------------------------------------------
n_submitted=0
for COMPOUND in "$@"; do
    echo "--- $COMPOUND"

    if [[ ! -d "$RAW_DATA_DIR/$COMPOUND" ]]; then
        echo "    NOT submitted: no folder called '$COMPOUND' in the raw data folder."
        echo "    (Names are case-sensitive. Use ./submit_compound.sh --list to see them.)"
        continue
    fi

    if [[ "$COMPOUND" != "DMSO" && ! -e "$METRICS_DIR/metrics_complete" ]]; then
        echo "    NOT submitted: DMSO has not finished yet for $REPLICATE."
        echo "    Run './submit_compound.sh DMSO' and wait until it is done (check with: squeue -u \$USER)."
        continue
    fi

    JOB_NAME="prep_${REPLICATE}_${COMPOUND}"
    if [[ -n "$(squeue -u "$USER" -h -n "$JOB_NAME" 2>/dev/null)" ]]; then
        echo "    NOT submitted: a job called $JOB_NAME is already queued or running."
        continue
    fi

    sbatch --job-name="$JOB_NAME" \
           --account="$SLURM_ACCOUNT" \
           --partition="$SLURM_PARTITION" \
           --nodes=1 --ntasks=1 \
           --time="$TIME_PREPROCESS" \
           --mail-user="$EMAIL" --mail-type="$MAIL_TYPE" \
           --output="$LOG_DIR/%x-%j.out" \
           --export=ALL,CONFIG_FILE="$CONFIG_FILE",SCRIPT_DIR="$SCRIPT_DIR",COMPOUND="$COMPOUND" \
           "$SCRIPT_DIR/preprocess_job.sh"
    n_submitted=$((n_submitted + 1))
done

echo
echo "$n_submitted job(s) submitted. Check progress with:  squeue -u \$USER"
echo "Log files appear in: $LOG_DIR"
