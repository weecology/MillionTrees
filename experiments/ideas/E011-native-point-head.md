---
id: E011
title: Native centre-heatmap point head on the shared backbone (Stage B1)
status: proposed
axis: joint-geometry
parent: E010
depends_on: [E007, E010]
jobs: []
dev_recall:
---
**Hypothesis.** A centre-heatmap head (CenterNet-style, on FPN P3) trained jointly with the
RetinaNet box head predicts points better than box centres. Field stems are offset from
crown centres, so it beats E010's box-centre points on the NEON MultiTemporal point task
and on TreePoints, without losing box dev recall.

**Design.** E010's backbone, data and sampler. Add a heatmap head. Its targets are Gaussian
peaks at labelled points (point images) and at box or polygon centroids (box and polygon
images), with a size-adaptive sigma where a box exists and a fixed sigma per GSD for
point-only images. The loss is masked with the tree-coverage mask, as in E009. Point
predictions come from heatmap peaks. Report points from the heatmap and from box centres
side by side, and box dev recall against E010. The point-target backbone variant is
trained for the final report, since this card is the point loader's candidate. Final report:
TreePoints OOD test and the Allen/Frey validation split, once.

**Cost.** 2 L4 x ~48 h.

**Result.**
