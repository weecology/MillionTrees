# Loader `image_size` sensitivity: TreeBoxes RetinaNet (v0.25)

Jobs 53929014 (release, WD), 54032704 (release, OOD), 54032705 (fine-tuned, WD), 54032706
(fine-tuned, OOD). Fine-tuned = `training/boxes/outputs/<split>/checkpoints/boxes-best-v4.ckpt`.
Test split, fixed subsample: up to 30 images/source WD (386 images, 16 sources), 100/source OOD
(400 images, 4 sources). Score threshold 0.1, NMS 0.05. Script:
`existing_models/deepforest/image_size_sweep.py`; per-source values and raw results:
`existing_models/deepforest/outputs_image_size/`.

The loader squashes each crop to `image_size` (default 448); RetinaNet then resizes to 800.

## F1, model input fixed at 800 (leaderboard behaviour)

| `image_size` | Release, WD | Release, OOD | Fine-tuned, WD | Fine-tuned, OOD |
|--:|--:|--:|--:|--:|
| 256 | 0.458 | 0.596 | 0.696 | 0.769 |
| 448 | 0.499 | 0.640 | 0.725 | 0.766 |
| 640 | 0.502 | 0.647 | 0.717 | 0.744 |
| 800 | 0.493 | 0.652 | 0.691 | 0.676 |
| 1024 | 0.506 | 0.651 | 0.711 | 0.713 |

## AP40, same runs

| `image_size` | Release, WD | Release, OOD | Fine-tuned, WD | Fine-tuned, OOD |
|--:|--:|--:|--:|--:|
| 256 | 0.215 | 0.242 | 0.465 | 0.491 |
| 448 | 0.259 | 0.293 | 0.527 | 0.493 |
| 640 | 0.268 | 0.312 | 0.521 | 0.465 |
| 800 | 0.264 | 0.319 | 0.484 | 0.379 |
| 1024 | 0.267 | 0.318 | 0.517 | 0.420 |

## AP60, same runs

| `image_size` | Release, WD | Release, OOD | Fine-tuned, WD | Fine-tuned, OOD |
|--:|--:|--:|--:|--:|
| 256 | 0.068 | 0.097 | 0.344 | 0.284 |
| 448 | 0.088 | 0.119 | 0.411 | 0.335 |
| 640 | 0.102 | 0.125 | 0.405 | 0.321 |
| 800 | 0.101 | 0.129 | 0.371 | 0.249 |
| 1024 | 0.098 | 0.128 | 0.399 | 0.282 |

## F1, model input = `image_size` (no internal resize to 800)

| `image_size` | Release, WD | Release, OOD | Fine-tuned, WD | Fine-tuned, OOD |
|--:|--:|--:|--:|--:|
| 256 | 0.218 | 0.278 | 0.413 | 0.420 |
| 448 | 0.382 | 0.549 | 0.532 | 0.447 |
| 640 | 0.469 | 0.644 | 0.624 | 0.577 |
| 800 | 0.493 | 0.652 | 0.691 | 0.676 |
| 1024 | 0.478 | 0.610 | 0.699 | 0.715 |

## Reading

- **448 is the best or tied-best loader size for the fine-tuned model**, which was trained at 448.
  OOD F1 falls 0.766 -> 0.676 at 800, almost all from Radogoshi (1500 px native; plain recall
  0.64 -> 0.23). The 400 px NEON sources do not move.
- **Release weights gain slightly from larger sizes**: at most +0.007 F1 WD and +0.013 OOD
  (AP40 +0.009 / +0.026). 448 slightly understates them.
- The fine-tuned lead over release weights therefore depends on the setting: OOD F1 gap is
  0.127 at 448 and 0.024 at 800. This is a train/eval mismatch, not evidence that 448 is the
  best resolution to train at; that needs a retrain at a larger size.
- Model input size matters much more than loader size: without the resize to 800, 448 px
  input costs 0.09-0.32 F1.
- Hypothesis, not tested: the fine-tuned model has adapted to the blur of 448 -> 800 upsampling,
  so sharper input from large native crops is out of domain.

## Limits

Subsampled, one checkpoint per split, no confidence intervals: differences near 0.01 are not
interpretable. Covers the ResNet RetinaNet only, not DINOv3, CanopyRS, SAM3 or the polygon models.
