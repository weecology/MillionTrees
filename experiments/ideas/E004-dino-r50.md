---
id: E004
title: DINO ResNet-50 on MillionTrees boxes (backbone vs detector head)
status: proposed
axis: architecture
parent: E003
depends_on: [E003]
jobs: []
dev_recall:
---
**Hypothesis.** Most of the gain over RetinaNet comes from the DINO detector and the
high-resolution multi-scale training, not from the Swin-L backbone. DINO ResNet-50 4-scale
at the same resolution lands close to the Swin-L anchor at a fraction of the cost.

**Design.** Identical to E003 except the backbone (`dino_r50_4scale`). Together with E002
this gives a 2x2 reading: RetinaNet-R50 vs DINO-R50 isolates the detector; DINO-R50 vs
DINO-Swin-L isolates the backbone.

**Cost.** 2-4 GPUs x ~1.5 days. If it is close to E003, it becomes the cheap base model for
the nightly sweeps.

**Result.**
