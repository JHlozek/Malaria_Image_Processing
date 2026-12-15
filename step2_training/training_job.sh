#!/bin/bash
# =============================================================================
# training_job.sh  -  the job that SLURM runs for Step 2
# =============================================================================
# Do not run this file yourself - submit_training.sh submits it for you.
set -eo pipefail

for v in CONFIG_FILE SCRIPT_DIR SPLIT; do
    if [[ -z "${!v}" ]]; then
        echo "ERROR: $v is not set. Submit this job with submit_training.sh."
        exit 1
    fi
done
source "$CONFIG_FILE"

module load "$CONDA_MODULE"
# If your cluster also needs a CUDA module for GPUs, add the line here, e.g.:  module load cuda/11.8
export PYTHONUNBUFFERED=1                                          # show progress in the log straight away
export LD_LIBRARY_PATH="$TRAINING_ENV/lib:${LD_LIBRARY_PATH:-}"    # lets TensorFlow find the GPU libraries

echo "=== $(date)  Training: $SPLIT"
nvidia-smi || echo "(nvidia-smi not available - no GPU on this node?)"

conda run --no-capture-output -p "$TRAINING_ENV" python "$SCRIPT_DIR/train_moa.py" \
    --split "$SPLIT" \
    --config "$SCRIPT_DIR/training_config.yaml" \
    --images-dir "$IMAGE_DIR" \
    --results-dir "$RESULTS_DIR"

echo "=== $(date)  Finished"
