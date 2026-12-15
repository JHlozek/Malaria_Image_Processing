#!/bin/bash
# =============================================================================
# preprocess_job.sh  -  the job that SLURM runs for ONE compound
# =============================================================================
# Do not run this file yourself - submit_compound.sh submits it for you.
#
# For the compound it is given, this job:
#   1. copies the raw .czi files to scratch
#   2. (DMSO only) measures the DMSO cell brightness           -> Step 1a
#   3. crops, scales and saves every cell as .png images       -> Step 1b
#   4. optionally zips the images, and deletes the raw copy
# =============================================================================
set -eo pipefail

for v in CONFIG_FILE SCRIPT_DIR COMPOUND; do
    if [[ -z "${!v}" ]]; then
        echo "ERROR: $v is not set. Submit this job with submit_compound.sh."
        exit 1
    fi
done
source "$CONFIG_FILE"

module load "$CONDA_MODULE"
export PYTHONUNBUFFERED=1      # show progress in the log file straight away

# Run a python script inside the preprocessing conda environment
run_python() {
    conda run --no-capture-output -p "$PREPROCESS_ENV" python "$@"
}

RAW_COPY="$RAW_COPY_ROOT/$COMPOUND"
OUT_DIR="$IMAGE_DIR/$CONCENTRATION/$REPLICATE/$COMPOUND"

echo "=== $(date)  Compound: $COMPOUND   Replicate: $REPLICATE   Concentration: $CONCENTRATION"

# ---- 1. copy the raw files ----------------------------------------------------
echo "=== Copying raw files to $RAW_COPY"
mkdir -p "$RAW_COPY"
rsync -r "$RAW_DATA_DIR/$COMPOUND/" "$RAW_COPY/"

shopt -s nullglob
czi_files=("$RAW_COPY"/*.czi)
if [[ ${#czi_files[@]} -eq 0 ]]; then
    echo "ERROR: no .czi files found in $RAW_DATA_DIR/$COMPOUND"
    exit 1
fi
echo "Found ${#czi_files[@]} .czi file(s)."

# ---- 2. DMSO only: measure brightness ------------------------------------------
if [[ "$COMPOUND" == "DMSO" ]]; then
    if [[ -e "$METRICS_DIR/metrics_complete" ]]; then
        echo "=== DMSO metrics already exist - skipping (delete $METRICS_DIR to recalculate)"
    else
        echo "=== Step 1a: measuring DMSO brightness"
        rm -rf "$METRICS_DIR"
        mkdir -p "$METRICS_DIR"
        for file in "${czi_files[@]}"; do
            echo "--- $file"
            run_python "$SCRIPT_DIR/preprocessing_dmso_metrics_images.py" "$file" "$METRICS_DIR"
        done
        touch "$METRICS_DIR/metrics_complete"     # tells submit_compound.sh that DMSO is done
    fi
fi

if [[ ! -e "$METRICS_DIR/metrics_complete" ]]; then
    echo "ERROR: DMSO metrics are missing. Process DMSO first."
    exit 1
fi

# ---- 3. crop, scale and save the images ----------------------------------------
echo "=== Step 1b: cropping, scaling and saving images to $OUT_DIR"
mkdir -p "$OUT_DIR"
for file in "${czi_files[@]}"; do
    echo "--- $file"
    run_python "$SCRIPT_DIR/preprocessing_dmso_scaling.py" "$file" "$OUT_DIR" "$METRICS_DIR"
done

# ---- 4. tidy up ------------------------------------------------------------------
if [[ "$MAKE_ZIP" == "yes" ]]; then
    echo "=== Zipping images"
    mkdir -p "$ZIP_DIR"
    (cd "$(dirname "$OUT_DIR")" && zip -rq "$ZIP_DIR/$COMPOUND.zip" "$COMPOUND")
fi

if [[ "$DELETE_RAW_COPY" == "yes" && "$RAW_COPY" == "$RAW_COPY_ROOT/"* ]]; then
    echo "=== Deleting the temporary raw copy to free scratch space"
    rm -rf "$RAW_COPY"
fi

echo "=== $(date)  Finished $COMPOUND"
