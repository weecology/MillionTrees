#!/bin/bash
#SBATCH --job-name=mt_eval_deepforest_dinov3
#SBATCH --output=/home/b.weinstein/logs/%x_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/%x_%A_%a.err
#SBATCH --array=0-1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

# Zero-shot eval of weecology/deepforest-tree-dinov3 (private HF repo, needs HF token)
# on TreeBoxes. Runs in its own venv built from the DeepForest retinanet-dinov3-backbone
# branch (jveitchmichaelis fork, pinned 8f411e7); the main .venv stays on PyPI deepforest.
# MT_EXTRA="--max-batches 3" for a smoke test.
set -euo pipefail

REPO=/blue/ewhite/b.weinstein/src/MillionTrees
ROOT_DIR=${MT_ROOT:-/orange/ewhite/web/public/MillionTrees}
SPLITS=(within-distribution out-of-distribution)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}
OUT_BASE=$REPO/existing_models/deepforest/${MT_OUT_SUBDIR:-outputs_dinov3}/$SPLIT

cd $REPO/existing_models/deepforest

echo "=== DeepForest DINOv3 eval (boxes): split=$SPLIT ==="

.venv-dinov3/bin/python eval_boxes.py \
  --model-name weecology/deepforest-tree-dinov3 \
  --architecture retinanet_dinov3 \
  --root-dir "$ROOT_DIR" \
  --split-scheme "$SPLIT" \
  --batch-size 12 \
  --num-workers 4 \
  --score-threshold 0.1 \
  --output-dir "$OUT_BASE" ${MT_EXTRA:-}

echo "=== done. Results in $OUT_BASE ==="
