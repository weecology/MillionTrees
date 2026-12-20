---
id: E010
title: Source-balanced sampling on the best Stage A training set (Stage A3)
status: proposed
axis: joint-geometry
parent: E009
depends_on: [E008, E009]
jobs: []
dev_recall:
---
**Hypothesis.** Under natural sampling, a few dense sources (SelvaBox, OAM-TCD, AutoArborist
scale) dominate the gradient. That masks the background diversity the extra geometries add.
Temperature-scaled source sampling raises dev recall over the better of E008/E009 on the same
data.

**Design.** Identical to the better of E008 and E009 (by box dev_recall, with the point and
polygon dev metrics as tie-breakers). The only change is the sampler: source weights
proportional to n_images^T with T = 0.5. Epoch length is unchanged, so steps match the
parent. Report per-source dev recall against the parent to show which sources gained or
lost. Comet `boxes-out-of-distribution-pretrained-lr0.01-E010`.

**Cost.** Same as the parent (2 L4 x 36–48 h).

**Result.**
