#!/bin/bash
#SBATCH --job-name=mt_E001_canopyrs_neon_res
#SBATCH --output=/home/b.weinstein/logs/%x_%j.out
#SBATCH --error=/home/b.weinstein/logs/%x_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

# E001 (experiments/ideas/E001-canopyrs-eval-resolution.md): released CanopyRS DINO Swin-L
# on NEON MultiTemporal boxes only, varying (a) the size the MillionTrees loader resizes
# to and (b) the size CanopyRS resizes to internally. Inference only. Each setting emits
# its full score range (--score-threshold 0.01), dumps predictions, and writes a
# threshold sweep so recall/precision can be read at any operating point.
set -euo pipefail

REPO=/blue/ewhite/b.weinstein/src/MillionTrees
ROOT_DIR=${MT_ROOT:-/orange/ewhite/web/public/MillionTrees}
OUT_BASE=$REPO/experiments/runs/E001/outputs

module load cuda/12.8.1 gdal/3.7.0
export CUDA_HOME=/apps/compilers/cuda/12.8.1
export PATH="$CUDA_HOME/bin:$PATH"

cd "$REPO/existing_models/canopyrs"
source .venv/bin/activate
nvidia-smi -L

# "<loader image size>:<CanopyRS input size>"; 0 = that script's default
# (loader 448; CanopyRS shortest edge clamped into [1024, 1777]).
# NEON MultiTemporal images are 400 px natively (40 m plots at 10 cm).
SETTINGS=(
  "0:0"        # leaderboard configuration: 448 -> 1024
  "400:0"      # native -> 1024
  "1024:0"     # loader upsamples to 1024, CanopyRS leaves it
  "400:400"    # native, no upsampling
  "400:600"
  "400:800"
  "400:1333"
  "400:1777"
)

for SETTING in "${SETTINGS[@]}"; do
  IMG=${SETTING%%:*}
  MODEL_IN=${SETTING##*:}
  TAG="loader${IMG}_model${MODEL_IN}"
  OUT="$OUT_BASE/$TAG"
  mkdir -p "$OUT"
  rm -f "$OUT/threshold_sweep.csv"   # run_threshold_sweep appends
  EXTRA=()
  [ "$IMG" != "0" ] && EXTRA+=(--image-size "$IMG")
  [ "$MODEL_IN" != "0" ] && EXTRA+=(--model-input-size "$MODEL_IN")

  echo "=== E001 $TAG ==="
  python eval_boxes.py \
    --root-dir "$ROOT_DIR" \
    --split-scheme out-of-distribution \
    --eval-sources "NEON MultiTemporal" \
    --device cuda \
    --batch-size 1 \
    --score-threshold 0.01 \
    --sweep \
    --save-predictions "$OUT/preds_boxes.pkl" \
    --output-dir "$OUT" \
    "${EXTRA[@]}"
done

echo "=== E001 done. Results in $OUT_BASE ==="
