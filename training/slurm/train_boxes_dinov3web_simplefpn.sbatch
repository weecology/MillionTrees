#!/bin/bash
#SBATCH --job-name=mt_train_boxes_dinov3simplefpn
#SBATCH --output=/home/b.weinstein/logs/%x_%A_%a.out
#SBATCH --error=/home/b.weinstein/logs/%x_%A_%a.err
#SBATCH --array=0-3
#SBATCH --time=12:00:00
#SBATCH --partition=hpg-b200
#SBATCH --gpus=b200:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G

# DeepForest RetinaNet + DINOv3 ViT-L/16 web encoder, rebuilt on Josh's dinov3-simplefpn branch
# (jveitchmichaelis/DeepForest @ e7aba1e: LayerNorm ViTDet simple pyramid, inputs padded to a
# multiple of 64). Compares against the leaderboard run train_boxes_dinov3web.sbatch
# (53697151, old pyramid @ 8f411e70). Dataset, augmentation, batch, epochs, checkpoint
# selection (validation split) and scoring are identical to that run.
#
# Array: 0 = sgd WD, 1 = sgd OOD, 2 = adamw WD, 3 = adamw OOD
#   sgd   = old recipe unchanged (SGD lr 0.02), so only the DeepForest code differs
#   adamw = Josh's fine-tune optimizer: AdamW, lr 1e-4 pyramid + heads, 1e-5 encoder, wd 0.01
# Smoke test: sbatch --export=ALL,SMOKE=1 --array=2 ...
#
# .venv-dinov3-simplefpn = .venv-dinov3's exact package versions with only deepforest swapped.
set -euo pipefail

MAIN=/blue/ewhite/b.weinstein/src/MillionTrees
VENV=$MAIN/.venv-dinov3-simplefpn
SPLITS=(within-distribution out-of-distribution)
ARMS=(sgd adamw)
SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 2))]}
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID / 2))]}

if [ "$ARM" = sgd ]; then
  LR=0.02
  OPT=(--cosine-eta-min 1e-5)
else
  LR=0.0001
  OPT=(--optimizer AdamW --backbone-lr 1e-5 --weight-decay 0.01 --cosine-eta-min 1e-6)
fi
OUT=training/boxes/outputs/dinov3web_simplefpn_$ARM/$SPLIT
NAME=boxes-${SPLIT}-pretrained-lr${LR}-dinov3web-simplefpn-$ARM
EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then
  OUT=training/boxes/outputs/dinov3web_simplefpn_smoke/$ARM/$SPLIT
  EXTRA=(--smoke-test)
  NAME=$NAME-smoke
fi

cd "$MAIN"
source scripts/slurm_mem_probe.sh

export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/blue/ewhite/b.weinstein/.cache/huggingface
export PYTHONPATH="$MAIN:$MAIN/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -L
"$VENV/bin/python" -c "import json,glob; d=json.load(open(glob.glob('$VENV/lib/python*/site-packages/deepforest-*/direct_url.json')[0])); assert d['vcs_info']['commit_id'].startswith('e7aba1e5'), d; print('deepforest commit OK:', d['vcs_info']['commit_id'])"
mkdir -p "$OUT"
echo "=== DINOv3-web simplefpn RetinaNet arm=$ARM split=$SPLIT out=$OUT ==="

srun "$VENV/bin/python" training/boxes/train.py \
  --root-dir /orange/ewhite/web/public/MillionTrees \
  --split-scheme "$SPLIT" \
  --init-mode dinov3 \
  --dinov3-weights facebook/dinov3-vitl16-pretrain-lvd1689m \
  --batch-size 16 \
  --max-epochs 30 \
  --lr "$LR" \
  --cosine \
  "${OPT[@]}" \
  --precision bf16-mixed \
  --gradient-clip-val 1.0 \
  --augment \
  --val-split validation \
  --early-stop-patience 10 \
  --num-workers 10 \
  --gpus 2 \
  --output-dir "$OUT" \
  --comet --comet-name "$NAME" \
  ${EXTRA[@]+"${EXTRA[@]}"}
