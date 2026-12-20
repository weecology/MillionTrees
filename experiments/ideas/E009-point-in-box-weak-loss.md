---
id: E009
title: Add point-only images through a point-in-box classification loss (Stage A2)
status: proposed
axis: joint-geometry
parent: E008
depends_on: [E008]
jobs: []
dev_recall:
---
**Hypothesis.** Point sources can teach RetinaNet with no invented box sizes. On point-only
images, (a) predictions that contain exactly one labelled point are positives, (b)
predictions that contain two or more points are penalised, and (c) anchors over
tree-coverage background are negatives. Adding the point train sources this way raises dev
recall, mostly on the NEON MultiTemporal point and box geometries, over E008. Rule (b) is
the lumping signal that boxes cannot give.

**Design.** Start from the E008 checkpoint so predictions are meaningful at the first step.
Add the TreePoints train sources (point-target exclusions do not apply, since this is the
box-target backbone). Point images contribute **classification loss only**, assigned
dynamically each step from the model's own predictions. For each point, the top-k
predictions that contain only that point are positives (k = 1 and 3, as two sub-arms).
Predictions that contain at least 2 points are negatives. Anchors whose centre falls on a
background pixel of the tree-coverage mask are negatives. Everything else on point images
is ignored, because point sources are incomplete. Box regression comes from box and polygon
images only. Hold out a fixed weight for the point loss (0.5 relative to box images) and
sweep it only if the arm is positive. Natural sampling. Comet
`boxes-out-of-distribution-pretrained-lr0.01-E009`.

Check before submitting: on a dozen point images, render the positives, the lumping
negatives and the mask negatives over the image (`notes/experiments/E009_assignment_viz/`).
The assignment is the new code and is where it can go silently wrong.

**Cost.** 2 L4 x ~48 h (TreePoints adds ~26k train images). Run `slurm_mem_audit.py --check`.

**Result.**
