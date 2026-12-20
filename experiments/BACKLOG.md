# Idea backlog

One line per idea. Promote an idea to a card in `ideas/` when it is next in line; delete the
line here when you do. Stage 0 (E000-E004) must finish before anything below is promoted,
because every item is measured against the E003 anchor.

## Architectures
- Backbone under DINO: DINOv3 ViT-L, SAM 3 image encoder, a remote-sensing foundation backbone (e.g. SatMAE / DOFA class).
- Detector: Co-DETR; RT-DETR or D-FINE as a fast variant for nightly sweeps.
- Query count 900 -> 1500+ and detections per image 500 -> 1000 for dense tiles (SelvaBox p99 ~300 crowns).
- Polygons: Mask DINO or Mask2Former end to end vs the current detector + SAM 3 pipeline.

## Training techniques
- Multi-resolution crop range sweep; tighter range centred on NEON's 10 cm imagery.
- Ground-sample-distance conditioning: rescale every source to a common cm/px, or feed GSD as an input token.
- Checkpoint selection on dev F1 instead of last iterate; EMA weights.
- Objects365 vs COCO initialisation; layer-wise learning-rate decay for Swin/ViT.
- Schedule length: 12 / 36 / 80 epochs, to find where the dev metric saturates.
- Inference: overlapping tiles with weighted box fusion or Soft-NMS instead of NMS; flip test-time augmentation.
- RetinaNet: Soft-NMS or weighted box fusion in place of hard NMS (E002: NMS 0.05 caps recall at 0.63; 0.2 gives 0.74).
- RetinaNet: retrain with NMS 0.2 active during validation, so checkpoint selection sees the better operating point.
- DeepForest release weights and SAM 3 at a matched prediction budget on the dev set (only leaderboard-threshold numbers exist).
- Score calibration per source, since one global threshold trades recall differently per dataset.

## Harnessing the data
- Source-balanced sampling: SelvaBox + OAM-TCD are 77 % of out-of-distribution train boxes.
- Incomplete annotations: mask the no-object loss outside annotated regions for `complete=False` sources.
- Leave-one-source-out training to rank sources by their effect on dev F1.
- NEON-specific: add NEON unsupervised tiles by self-training with the anchor as teacher.
- Self-training on the full unsupervised release, confidence-filtered, teacher-student with EMA.
- Fix the 6 box sources that packaging silently drops (~183k annotations) and measure the gain.
- Label-noise audit: train on high-agreement boxes only (anchor vs annotation IoU).

## Joint geometry
- RetinaNet joint-geometry program is carded as E006-E013 (`notes/experiments/joint_geometry_plan.md`); port the winner to DINO with box, point and mask heads.
- Stage D: cross-geometry pseudo-labels. The joint model proposes boxes on point-only images and keeps those containing exactly one labelled point; retrain on them (after E009).
- Boxes -> masks with SAM 3 pseudo-labels, then train a mask head on them (extends polygon training data ~10x).
- NEON MultiTemporal has all three geometries on the same plots: use it to measure cross-geometry consistency (does the box contain the point; does the mask fill the box).

## Infrastructure
- `--eval-sources` filter on all eval scripts (part of E000).
- Export of MillionTrees splits to COCO-style tiles for detectron2/detrex trainers (part of E003).
- Comet names for this program: existing scheme with the card ID as the purpose token, e.g. `boxes-out-of-distribution-pretrained-lr0.0001-E003`.
