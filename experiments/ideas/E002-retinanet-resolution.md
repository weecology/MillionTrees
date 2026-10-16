---
id: E002
title: Our RetinaNet at 1024 px with CanopyRS-style augmentation
status: done
axis: training
parent: none
depends_on: [E000]
jobs: [45717711]
dev_recall: 0.469
---
**Hypothesis.** Input resolution, not architecture, is the largest single cause of the gap.
The fine-tuned DeepForest RetinaNet trains and predicts at 448x448; raising that to 1024 px
recovers most of the recall deficit on dense small-crown imagery.

**Design.** Two arms on the out-of-distribution split, same model and data as
`training/slurm/train_boxes.sbatch`:
(a) image_size 1024, existing flip/rotate90 augmentation;
(b) image_size 1024 plus colour jitter and random-scale crops matching the CanopyRS config.
Batch size drops to fit memory; hold total images seen roughly equal to the 448 px run.

**Cost.** 2 GPUs x ~24 h per arm.

**Result.** Job 45717711, inference-only stage. The resolution hypothesis is refuted: RetinaNet already upsamples to 800 px, and 448 or 1200 px are worse. The lever is NMS: IoU 0.05 -> 0.2 lifts leaderboard recall 0.640 -> 0.759 and F1 0.770 -> 0.848. At a matched 30 predictions per image CanopyRS leads by 3-5 points at IoU 0.4 and 5-8 at IoU 0.6 (dev_recall is R40 at 30 predictions per image, NMS 0.2). The retrain arms were not run; they are not justified by this result. Report: `notes/experiments/E002.md`.
