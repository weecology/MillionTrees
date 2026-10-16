---
id: E005
title: Retrain RetinaNet with NMS 0.2 active during validation
status: running
axis: training
parent: E002
depends_on: [E002]
jobs: [46242436, 46242623, 46242627]
dev_recall:
---
**Hypothesis.** E002 showed NMS 0.05 caps RetinaNet's recall on closed canopy and 0.2 lifts it
with no retraining. If validation (and so checkpoint selection and early stopping) also runs at
NMS 0.2, training picks a checkpoint tuned to that operating point and dev_recall rises above
E002's 0.469 (R40 at 30 predictions per image), with a higher recall ceiling than 0.744.

**Design.** Same as `training/slurm/train_boxes.sbatch`, out-of-distribution split only
(lr 0.01, batch 32, 2x L4, `--augment`, patience 15, same data version). The only change is
the DeepForest `nms_thresh` = 0.2 for validation and the saved model, instead of 0.05.
Dev eval on NEON MultiTemporal at NMS 0.2 exactly as E002 (`--eval-sources "NEON MultiTemporal"
--score-threshold 0.01 --sweep --save-predictions`), then `scripts/dev_recall_curve.py`
against E002's NMS 0.2 row and CanopyRS.

**Cost.** 2 L4 x ~24 h (hpg-turin).

**Result.**
