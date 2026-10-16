#!/bin/bash
#SBATCH --job-name=mt_E002_retinanet_neon_infer
#SBATCH --output=/home/b.weinstein/logs/%x_%j.out
#SBATCH --error=/home/b.weinstein/logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

# E002 (experiments/ideas/E002-retinanet-resolution.md), inference-only stage: the
# fine-tuned out-of-distribution DeepForest RetinaNet on NEON MultiTemporal boxes only,
# varying NMS IoU threshold and input size. No retraining. Each setting emits its full
# score range, dumps predictions, and writes a threshold sweep.
set -euo pipefail

REPO=/blue/ewhite/b.weinstein/src/MillionTrees
ROOT_DIR=${MT_ROOT:-/orange/ewhite/web/public/MillionTrees}
OUT_BASE=$REPO/experiments/runs/E002/outputs
export PYTHONPATH=$REPO:${PYTHONPATH:-}
cd "$REPO"

# The v0.25 leaderboard checkpoint (same pick as training/slurm/eval_boxes.sbatch).
CKPT=$(ls -t training/boxes/outputs/out-of-distribution/checkpoints/boxes-best*.ckpt | head -1)
echo "Checkpoint: $CKPT"
nvidia-smi -L

# "<nms thresh>:<loader image size>:<model min size>"; 0 = default
# (nms 0.05, loader 448, RetinaNet internal resize to 800).
SETTINGS=(
  "0:0:0"       # leaderboard configuration
  "0.2:0:0"
  "0.4:0:0"
  "0.6:0:0"
  "0:0:448"     # no internal upsampling
  "0:0:1200"
  "0.4:0:1200"
  "0:800:0"     # loader upsamples instead of the model
)

for SETTING in "${SETTINGS[@]}"; do
  IFS=: read -r NMS IMG MIN <<< "$SETTING"
  TAG="nms${NMS}_loader${IMG}_model${MIN}"
  OUT="$OUT_BASE/$TAG"
  mkdir -p "$OUT"
  rm -f "$OUT/threshold_sweep.csv"   # run_threshold_sweep appends
  EXTRA=()
  [ "$NMS" != "0" ] && EXTRA+=(--nms-thresh "$NMS")
  [ "$IMG" != "0" ] && EXTRA+=(--image-size "$IMG")
  [ "$MIN" != "0" ] && EXTRA+=(--model-min-size "$MIN")

  echo "=== E002 $TAG ==="
  uv run python training/boxes/eval.py \
    --checkpoint "$CKPT" \
    --root-dir "$ROOT_DIR" \
    --split-scheme out-of-distribution \
    --eval-sources "NEON MultiTemporal" \
    --batch-size 4 \
    --num-workers 4 \
    --score-threshold 0.01 \
    --sweep \
    --save-predictions "$OUT/preds_boxes.pkl" \
    --output-dir "$OUT" \
    "${EXTRA[@]}"
done

echo "=== E002 inference stage done. Results in $OUT_BASE ==="
