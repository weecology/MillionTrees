---
id: E008
title: RetinaNet on boxes + polygon-derived boxes (Stage A1)
status: proposed
axis: joint-geometry
parent: E005
depends_on: [E006, E007]
jobs: []
dev_recall:
---
**Hypothesis.** Adding the TreePolygons train sources as exact bounding boxes brings new
backgrounds the box sources lack, and raises dev recall on all three NEON MultiTemporal
geometries over E005 at the same prediction budget. If it does not, source diversity is not
the bottleneck for this detector.

**Design.** Same recipe as E005 (RetinaNet, OOD, lr 0.01, batch 32, `--augment`, NMS 0.2 in
validation, same checkpoint selection). The only change is the training set: TreeBoxes train
plus TreePolygons train as boxes, through E006's `--target-loader boxes` (box OOD test
sources and their twins excluded in both geometries, NEON MultiTemporal excluded).
Natural sampling. Report the three dev metrics, mean predictions per image, and per-source
recall, so a gain can be traced to the polygon sources it came from. Comet
`boxes-out-of-distribution-pretrained-lr0.01-E008`. Following the plan's cost-control
proposal, train the point- and polygon-target variants only if the box-target arm beats
E005.

**Cost.** 2 L4 x ~36 h (about 1.5x E005's images per epoch). Run `slurm_mem_audit.py --check`.

**Result.**
