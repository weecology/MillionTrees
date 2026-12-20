---
id: E006
title: Multi-geometry training set, leak audit and three-loader eval harness
status: proposed
axis: infra
parent: none
depends_on: [E000]
jobs: []
dev_recall:
---
**Hypothesis.** Infrastructure card. Plan and decisions: `notes/experiments/joint_geometry_plan.md`.
Done when one box model can be trained on the union of box, polygon and point train data for a
named target loader, with that loader's OOD test sources and their locality twins excluded.
The same model must also be scored on all three loaders. A leak audit must show zero
filename overlap and zero locality overlap with each target's test set.

**Design.**
(1) A combined train dataset for `training/boxes/train.py`. TreeBoxes train is used as is,
TreePolygons train is converted to bounding boxes (exact), and TreePoints train is kept as
points. Each image carries a `geometry` tag and the path to its tree-coverage mask. A
`--target-loader {boxes,points,polygons}` flag applies that target's exclusion list in every
geometry. NEON MultiTemporal is always excluded. Use `train_sources`/`exclude_sources`
(train-only filters), never `include_sources`.
(2) A leak audit script that writes `notes/experiments/E006_leak_audit.md`: per target, list
the excluded sources, the filename overlap (must be 0) and locality twins. Check at least
SelvaMask↔SelvaBox, NEON combined crowns and NEON weak boxes ↔ NEON_benchmark/NEON_points,
and OFO CHM ↔ OFO field.
(3) Eval adapters that score a box checkpoint on TreePoints (box centres) and on TreePolygons
(box-prompted SAM, from `existing_models/sam3` and `existing_models/treeformer_sam2`), with
`--eval-sources "NEON MultiTemporal" --save-predictions`. Extend `scripts/dev_recall_curve.py`
to the point (4 m) and polygon dev metrics.
(4) A smoke run of 1 epoch with capped batches. `--mini` is ignored by the loaders, so cap
with `--limit-train-batches`.

**Cost.** CPU plus one ~2 h GPU smoke.

**Result.**
