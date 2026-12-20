#!/bin/bash
#SBATCH --job-name=mt_df_imgsize_sweep
#SBATCH --output=/home/b.weinstein/logs/%x_%j.out
#SBATCH --error=/home/b.weinstein/logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --partition=hpg-milan

# Env overrides: SPLIT, CKPT (absolute path; fine-tuned weights instead of release),
# ARM (output subdir suffix, required with CKPT), PER_SOURCE.
# DeepForest RetinaNet on TreeBoxes test (30 imgs/source by default): how the loader image_size
# (and model min_size default-800 vs matched) moves F1 and confidence scores.
set -euo pipefail
export OMP_NUM_THREADS=12  # CPU run: GPU QOS is saturated; leaves 4 cores for loader workers
REPO=/blue/ewhite/b.weinstein/src/MillionTrees
SPLIT=${SPLIT:-within-distribution}
CKPT=${CKPT:-}
OUT=$REPO/existing_models/deepforest/outputs_image_size/$SPLIT
if [ -n "$CKPT" ]; then OUT=${OUT}_${ARM:?set ARM with CKPT}; fi
export PYTHONPATH=$REPO:${PYTHONPATH:-}
cd $REPO/existing_models/deepforest
uv run python image_size_sweep.py \
  --root-dir "${MT_ROOT:-/orange/ewhite/web/public/MillionTrees}" \
  --split-scheme "$SPLIT" \
  --image-sizes 256,448,640,800,1024 \
  --modes default,matched \
  --per-source "${PER_SOURCE:-30}" --num-workers 4 \
  ${CKPT:+--checkpoint "$CKPT"} \
  --output-dir "$OUT"
