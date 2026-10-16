---
id: E001
title: CanopyRS box eval at 448 px vs 1024 px vs native resolution
status: done
axis: diagnostic
parent: none
depends_on: [E000]
jobs: [45712357]
dev_recall: 0.502
---
**Hypothesis.** The leaderboard CanopyRS box row was scored on images resized to 448x448
(`existing_models/canopyrs/eval_boxes.py` does not pass `image_size`, and `TreeBoxes`
defaults to 448), then upsampled inside CanopyRS to >=1024. Its score at 1024 px or native
resolution is higher, so the true gap to our models is larger than Table 3 shows.

**Design.** First confirm by reading one batch that the loader hands CanopyRS 448 px tensors.
Then evaluate the released weights at image_size 448, 1024 and native, everything else
fixed. Inference only.

The dev set is 400 px native, so on NEON MultiTemporal this card measures the effect of the
448 px round trip and of upsampling, not of lost detail. To see the downsampling effect it
must also report one high-resolution source; use SelvaBox from the *train* split so no
final-report source is touched.

**Cost.** 1 GPU (hpg-b200) x ~1 h per setting.

**Result.** Job 45712357. Leaderboard frame reproduces (R 0.838 / P 0.878 at t=0.30); loader size 400 / 448 / 1024 is irrelevant. Model input 600-1024 px is a flat optimum (R40 at 30 predictions per image 0.50-0.51); no upsampling drops it to 0.43 and 1777 px to 0.47. Resolution does not explain the lead over RetinaNet on this source. Report: `notes/experiments/E001.md`.
