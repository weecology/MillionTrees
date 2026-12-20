---
id: E012
title: Learned mask head vs box → SAM on the shared backbone (Stage B2)
status: proposed
axis: joint-geometry
parent: E010
depends_on: [E007, E010]
jobs: []
dev_recall:
---
**Hypothesis.** A mask head trained on the polygon sources, on top of the joint backbone,
beats box → SAM on the NEON MultiTemporal polygons and on TreePolygons OOD. Read E007's
SAM-with-GT-boxes ceiling first. If SAM is already near that ceiling, this card is not
worth running.

**Design (open — settle before approval).** Two routes:
(a) A single-stage instance mask head on RetinaNet (CondInst-style dynamic mask head on
FPN P3). It keeps one model, but needs the most new code.
(b) Detectron2 Mask R-CNN initialised from the E010 backbone. This is Detectron2-only, per
project convention. It must avoid the architecture-mismatch confound that sank Table 6
(`notes/weak_supervision_experiment_plan.md`, confound 3): only `backbone.body` transfers
cleanly, and BatchNorm types differ.
Whichever route is chosen, mask loss comes from polygon images only and the box and point
losses stay as in E010/E011. Checkpoints are selected on validation, never by last iterate.
This card is the polygon loader's candidate: train the polygon-target backbone variant,
then do the final report on TreePolygons OOD and the validation split, once.

**Cost.** 2–4 GPUs x ~48 h.

**Result.**
