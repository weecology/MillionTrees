---
id: E003
title: DINO Swin-L (CanopyRS recipe) trained on MillionTrees boxes — the anchor
status: ready
axis: architecture
parent: none
depends_on: [E000, E001]
jobs: []
dev_recall:
---
**Hypothesis.** The CanopyRS recipe trained on the MillionTrees out-of-distribution train
split (12 sources, ~900k boxes, a superset of most of CanopyRS's data) matches or beats the
released CanopyRS weights on the dev set. If it does not, the difference is in the data
(tiling, annotation completeness, source mix), not the model.

**Design.** Train `dino_swin_large_384_5scale` from COCO weights with the settings in
`canopyrs/config/detectors/dino_swinL_multi_NQOS.yaml` (AdamW 1e-4, 80 epochs, crops
666-2666 px resized to 1024-1777, flips, +-30 deg rotation, colour jitter, 500 detections
per image). Needs an adapter exporting the MillionTrees train split to the COCO-style
tiles that CanopyRS's detrex trainer reads. Runs in the CanopyRS venv.

Open design points: train through CanopyRS's own trainer (fastest to a faithful
reproduction) or port the model into `training/boxes/` (cleaner long term); and how to
handle `complete=False` sources, which CanopyRS never had to.

**Decisions (2026-10-16, approved by user).** Train through CanopyRS's own detrex trainer in
the existing CanopyRS venv (`existing_models/canopyrs/.venv`, do not rebuild). Train on
`complete=False` sources as-is, faithful to the recipe; loss masking stays in the backlog.
Checkpoint selection on the MillionTrees out-of-distribution validation split, never on NEON
MultiTemporal. Dev eval through `existing_models/canopyrs/eval_boxes.py` in the E001 leaderboard
frame (loader 448 -> model 1024), `--sweep --save-predictions`, then `scripts/dev_recall_curve.py`.

**Cost.** 4 GPUs (48 GB class; L4 is too small) x up to 3 days. Budget exception approved:
4x RTX Pro 6000 (hpg-rtx6000), up to 72 h wall. If the smoke-timed 80 epochs do not fit, cut
epochs to fit and record it. The most expensive Stage 0
card; run a 1-epoch smoke first.

**Result.**
