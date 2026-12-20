#!/bin/bash
#SBATCH --job-name=mt_train_boxes_dinov3web
#SBATCH --output=/home/b.weinstein/logs/%x_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/%x_%A_%a.err
#SBATCH --array=0-1
#SBATCH --time=12:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=b200:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G

# SUPERSEDED: the leaderboard row now comes from train_boxes_dinov3web_simplefpn.sbatch (adamw
# arm, 54175317). Kept to reproduce 53697151.
#
# DeepForest RetinaNet with a
# DINOv3 ViT-L/16 encoder pretrained on web images (facebook/dinov3-vitl16-pretrain-lvd1689m),
# fine-tuned on the TreeBoxes train split. Array: 0 = within-distribution, 1 = out-of-distribution.
#
# Recipe = E007 arm 3 (experiments/runs/E007/train_dinov3.sbatch, BACKBONE=web, jobs
# 53547087_{0,1}): SGD lr 0.02 (batch 2 x 16), cosine to 1e-5 over 30 epochs, bf16-mixed,
# gradient clip 1.0, flip/rot90 --augment, encoder unfrozen, early stop patience 10 and
# checkpoint selection on the validation split (Allen 2025 + Frey 2026), so the test split
# is unseen until the final scored eval. Web vs sat493m tied in E007 (F1 0.779/0.775 WD,
# 0.861/0.861 OOD); web converges in fewer epochs.
#
# Model code: jveitchmichaelis/DeepForest retinanet-dinov3-backbone @ 8f411e70, installed
# ONLY in the frozen .venv-dinov3 (the shared .venv's DeepForest has no retinanet_dinov3).
# train.py writes training/boxes/outputs/dinov3web/<split>/results_<split>.txt at the end
# (model score_thresh 0.10, NMS 0.05 -- same protocol as the ResNet RetinaNet row).
set -euo pipefail

MAIN=/blue/ewhite/b.weinstein/src/MillionTrees
VENV=$MAIN/.venv-dinov3
SPLITS=(within-distribution out-of-distribution)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}
LR=0.02
OUT=training/boxes/outputs/dinov3web/$SPLIT

cd "$MAIN"
source scripts/slurm_mem_probe.sh

export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
export PYTHONPATH="$MAIN:$MAIN/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -L
"$VENV/bin/python" -c "import json,glob; d=json.load(open(glob.glob('$VENV/lib/python*/site-packages/deepforest-*/direct_url.json')[0])); assert d['vcs_info']['commit_id'].startswith('8f411e70'), d; print('deepforest commit OK:', d['vcs_info']['commit_id'])"
mkdir -p "$OUT"
echo "=== leaderboard DINOv3-web RetinaNet split=$SPLIT out=$OUT ==="

srun "$VENV/bin/python" training/boxes/train.py \
  --root-dir /orange/ewhite/web/public/MillionTrees \
  --split-scheme "$SPLIT" \
  --init-mode dinov3 \
  --dinov3-weights facebook/dinov3-vitl16-pretrain-lvd1689m \
  --batch-size 16 \
  --max-epochs 30 \
  --lr "$LR" \
  --cosine \
  --precision bf16-mixed \
  --gradient-clip-val 1.0 \
  --augment \
  --val-split validation \
  --early-stop-patience 10 \
  --num-workers 10 \
  --gpus 2 \
  --output-dir "$OUT" \
  --comet --comet-name "boxes-${SPLIT}-pretrained-lr${LR}-dinov3web-leaderboard"
