---
id: E013
title: Weak → supervised → per-geometry curriculum vs joint training (Stage C)
status: proposed
axis: joint-geometry
parent: E010
depends_on: [E010]
jobs: []
dev_recall:
---
**Hypothesis.** Weak labels help when they add scenery. AutoArborist points did that (+0.05
OOD validation F1), the NEON LiDAR boxes did not. Under the joint-geometry recipe, a
weak-first curriculum beats E010 on the dev metrics only if its weak sources are
background-diverse. This is the manuscript Discussion's "weak labels first, then large
annotated data, then the highest-quality data".

**Design.** Three arms, each scored at its validation-selected checkpoint, on the E010
recipe:
(a) Joint, i.e. weak sources mixed into E010's training set.
(b) Sequential: weak-only stage (to convergence, checked against supervised held-out images,
which the old stage 1 never did) → E010 recipe.
(c) (b) followed by a per-geometry fine-tune on the target loader's own geometry.
The weak sources are AutoArborist and OFO CHM treetops (points, through the E009 loss), and
NEON LiDAR boxes. Optionally SPREAD polygons as boxes, as a separate sub-arm because it is
synthetic. Watch the locality twins from the E006 audit, especially OFO CHM ↔ OFO field
(points OOD test).
Compare per epoch, never per step: datasets differ in steps per epoch
(`notes/weak_supervision_boxes_converged_ood.md`).

**Cost.** ~3 arms x 2 L4 x 48 h, plus the weak stage.

**Result.**
