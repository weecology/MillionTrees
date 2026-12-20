#!/bin/bash
# Save every step of the v0.25 TreeFormer -> SAM2 cross-geometry pipeline (density map,
# peak points, SAM2 masks, ground truth) for a few crossgeometry test images, for the
# cross-geometry figure. Same checkpoint and thresholds as eval_treeformer_sam2_crossgeom_v025.
#SBATCH --job-name=mt_tf_sam2_capture_steps
#SBATCH --output=/home/b.weinstein/logs/%x_%j.out
#SBATCH --error=/home/b.weinstein/logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

set -euo pipefail
REPO=/blue/ewhite/b.weinstein/src/MillionTrees
cd $REPO/existing_models/treeformer_sam2
[ -f $REPO/.hf_token ] && export HF_TOKEN=$(cat $REPO/.hf_token)

./.venv/bin/python capture_steps.py \
  --checkpoint "$REPO/training/points/outputs/within-distribution_896_countfix/checkpoints/treeformer-epoch=19-val_loss=1.8175.ckpt" \
  --sources "Lefebvre et al. 2024" "Troles et al. 2024" "NEON MultiTemporal" "Takeshige et al. 2025" \
  --per-source 3 \
  --out-dir /blue/ewhite/b.weinstein/experiments/crossgeometry_figure/steps
