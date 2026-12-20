---
id: E000
title: Establish NEON MultiTemporal as the dev set
status: done
axis: infra
parent: none
depends_on: []
jobs: []
dev_recall: 
---
**Hypothesis.** The low AP40 on NEON MultiTemporal (0.19-0.26 at recall 0.64-0.84) comes from
plot-level annotation: predictions on real but unannotated trees count against AP but are
excused by mask-aware precision. If so, F1 is the right selection metric and AP is not.

**Design.** No training. (1) Add an `--eval-sources` filter to the box eval scripts so a dev
evaluation scores NEON MultiTemporal alone and never touches the other test sources.
(2) From existing prediction dumps, split CanopyRS and DeepForest false positives into
inside / outside the annotated region and re-score AP inside only. (3) Record per-site and
per-year dev numbers so later cards can report where they gain.

**Cost.** CPU only, plus one short eval job per model if no dump exists.

**Result.** `--eval-sources` is in `milliontrees.common.eval_sweep` (all eval scripts). The AP explanation was already documented in `scripts/make_neon_multitemporal_figure.py`, so step (2) was not repeated. The dev tool is `scripts/dev_recall_curve.py`: pooled recall at IoU 0.4 / 0.6 against predictions per image, with per-site and per-year tables. Headline dev number: R40 at 30 predictions per image.
