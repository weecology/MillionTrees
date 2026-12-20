---
id: E007
title: Cross-loader baselines — single-geometry models scored on all three NEON MultiTemporal geometries
status: proposed
axis: diagnostic
parent: E005
depends_on: [E005, E006]
jobs: []
dev_recall:
---
**Hypothesis.** A box-only RetinaNet scored as points (box centres) and as polygons (box →
SAM) already sits close to the native point and polygon models on NEON MultiTemporal. If it
does, the conversion route in Stage A is a fair comparison. If it is far behind, the gap
comes from the conversion and Stage B (native heads) moves up.

**Design.** Inference only, with the E006 harness. Score the E005 checkpoint (box-only, OOD,
NMS 0.2) on NEON MultiTemporal boxes, points and polygons. Score the native references on
their own geometry at the same matched budget (30 predictions per image): fine-tuned
TreeFormer (points), the checkpoint-selected Detectron2 Mask R-CNN (polygons), and CanopyRS
(boxes, plus boxes → SAM as polygons). Also record SAM prompted with *ground-truth* boxes on
the polygon task. That is the ceiling of the box → SAM route, and it separates detector
error from SAM error.

**Cost.** 1 GPU x ~4 h.

**Result.**
