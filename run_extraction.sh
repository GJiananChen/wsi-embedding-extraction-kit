#!/usr/bin/env bash
# Extract UNI_v2 and H-optimus-0 patch embeddings with the exact settings our classifier was trained on.
#
# Usage:  ./run_extraction.sh /path/to/slides /path/to/output [gpu_index] [batch_size]
#   slides  : folder of WSIs (flat, no sub-folders), already renamed to pseudonymised IDs
#   output  : working folder (needs ~40 MB per slide for both models, plus thumbnails/contours)
#   gpu     : CUDA device index (default 0)
#   batch   : patches per GPU batch (default 256; use 64 on 12 GB cards - output is unaffected)
#
# Do not change --mag, --patch_size or the segmentation defaults: the classifier was trained
# on exactly these settings and embeddings made any other way are not comparable.
set -euo pipefail

WSI_DIR=$(realpath "${1:?slide folder}")
JOB_DIR=$(realpath -m "${2:?output folder}")
GPU=${3:-0}
BATCH=${4:-256}
TRIDENT_DIR=${TRIDENT_DIR:-$(cd "$(dirname "$0")" && pwd)/trident}   # installed by setup.sh

cd "$TRIDENT_DIR"
for ENCODER in uni_v2 hoptimus0; do
    echo "=== $ENCODER  ($(date -Is))"
    # --task all = tissue segmentation -> 512 px patch grid at 20x -> features.
    # The second encoder reuses the segmentation and patch grid from the first.
    python run_batch_of_slides.py \
        --task all \
        --wsi_dir "$WSI_DIR" \
        --job_dir "$JOB_DIR" \
        --patch_encoder "$ENCODER" \
        --mag 20 \
        --patch_size 512 \
        --gpu "$GPU" \
        --batch_size "$BATCH" \
        --skip_errors
done

echo "=== done ($(date -Is))"
for ENCODER in uni_v2 hoptimus0; do
    n=$(find "$JOB_DIR/20x_512px_0px_overlap/features_$ENCODER" -name '*.h5' 2>/dev/null | wc -l)
    echo "$ENCODER: $n slides with embeddings"
done
echo "Slides that failed are listed in $JOB_DIR/_logs_*.txt"
