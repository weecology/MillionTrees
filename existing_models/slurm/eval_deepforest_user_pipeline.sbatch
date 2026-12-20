#!/bin/bash
#SBATCH --job-name=mt_df_user_eval
#SBATCH --output=/home/b.weinstein/logs/%x_%j.out
#SBATCH --error=/home/b.weinstein/logs/%x_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

# Score deepforest-tree (HF release) vs the E007 DINOv3 RetinaNet on TreeBoxes v0.25 test the way a
# DeepForest user runs them: predict_image on the native crop, or predict_tile (400 px, 0.05 overlap).
# Same scoring as the leaderboard (scripts/deepforest_user_eval.py maps boxes into the 448 frame).
# Each model keeps its own NMS (0.05 DeepForest default), so the benchmark-protocol twins are
# E007 eval/<split>/deepforest_release and dinov3_nms0.05.
#   sbatch --export=ALL,ARM=<release|dinov3>,MODE=<image|tile>,SPLIT=<within-distribution|out-of-distribution> \
#     existing_models/slurm/eval_deepforest_user_pipeline.sbatch
set -euo pipefail
: "${ARM:?set ARM}" "${MODE:?set MODE}" "${SPLIT:?set SPLIT}"
MAIN=/blue/ewhite/b.weinstein/src/MillionTrees
EXP=/blue/ewhite/b.weinstein/experiments/E007
OUT=$EXP/user_eval/$SPLIT/${ARM}_${MODE}
mkdir -p "$OUT"; rm -f "$OUT/threshold_sweep.csv"
cd "$MAIN"
source scripts/slurm_mem_probe.sh
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
export PYTHONPATH=$MAIN:$MAIN/src${PYTHONPATH:+:$PYTHONPATH}
COMMON=(--mode "$MODE" --split-scheme "$SPLIT" --score-threshold 0.01 --sweep
        --save-predictions "$OUT/preds_boxes.pkl" --output-dir "$OUT")
echo "=== user-pipeline eval arm=$ARM mode=$MODE split=$SPLIT out=$OUT ==="
case $ARM in
  release) existing_models/deepforest/.venv/bin/python scripts/deepforest_user_eval.py "${COMMON[@]}" \
             --model weecology/deepforest-tree --model-label deepforest-tree ;;
  dinov3)  .venv-dinov3/bin/python scripts/deepforest_user_eval.py "${COMMON[@]}" \
             --model "$EXP/dinov3_${SPLIT}/checkpoints/boxes-best.ckpt" --model-label dinov3-retinanet ;;
  *) echo "unknown ARM=$ARM"; exit 2 ;;
esac
echo "=== done: $OUT ==="
