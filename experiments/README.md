# Experiment program: closing the gap to CanopyRS and beyond

Working area for the post-submission model experiments. The goal is to understand why the
CanopyRS DINO Swin-L detector outscores our fine-tuned models, reproduce that result on
MillionTrees data, and then build past it. Boxes first; polygons and joint-geometry models
follow once the box anchor reproduces.

This directory tracks *ideas and their state*. Code lives in `training/` and
`existing_models/`, job history in `JOB_LEDGER.md`, write-ups in `notes/experiments/`.

## Layout

| Path | What it holds | Who edits it |
|---|---|---|
| `experiments/ideas/E###-<slug>.md` | One card per idea: hypothesis, status, design, result | Orchestrator session only |
| `experiments/BACKLOG.md` | One-line ideas not yet promoted to a card | Anyone |
| `experiments/BOARD.md` | Generated status table. Do not hand-edit | `scripts/experiment_board.py` |
| `experiments/runs/E###/` | Config, sbatch script and result files for that experiment | The experiment's agent |
| `notes/experiments/E###.md` | Report: what ran, numbers, interpretation, next idea | The experiment's agent |
| `JOB_LEDGER.md` | One entry per SLURM job, prefixed with the experiment ID in `Why:` | Whoever submits |

Idea cards are one file each so that agents working in separate worktrees never edit the
same file. Card status is changed only from the main checkout on `canopyrs-sota-experiments`.

## Idea card

```markdown
---
id: E003
title: DINO Swin-L (CanopyRS recipe) trained on MillionTrees boxes
status: proposed        # proposed | ready | running | done | rejected | blocked
axis: architecture      # diagnostic | architecture | training | data | joint-geometry | infra
parent: E000            # card whose result this builds on, or none
depends_on: [E000]      # cards that must be done first
jobs: []                # SLURM job IDs, appended at submit
dev_recall:             # filled when done (see Dev metric)
---
**Hypothesis.** One sentence that a result can confirm or refute.
**Design.** What changes relative to the parent, and what is held fixed.
**Cost.** GPUs x hours, partition.
**Result.** Filled when done: numbers versus parent, one-line conclusion, link to the report.
```

A card moves `proposed` -> `ready` when a human approves it. Agents only pick up `ready`
cards. Negative results are `done`, not `rejected`; `rejected` means we decided not to run it.

## Dev metric

Experiments are selected on **NEON MultiTemporal** (152 images, annotated as boxes, points
and polygons over the same plots; test-only in every split, so never in training). This
ties the program to the NEON application work.

- **Rank on recall.** The source labels ~17 field-linked crowns per 40 m plot, so a correct
  detection of an unlabelled neighbour is a false positive to AP, and mask-aware precision
  is close to vacuous under closed canopy (`scripts/make_neon_multitemporal_figure.py`,
  `notes/neon_multitemporal_models.csv`). AP40 is 0.19-0.26 for every box model.
- Recall alone rewards over-prediction, so every dev result also reports mean predictions
  per image and is compared at a matched prediction budget (the recall vs predictions per
  image curve from a `--save-predictions` dump), plus recall at IoU 0.6 for localisation.
- Evaluate with `--eval-sources "NEON MultiTemporal"` so a dev run never scores the other
  test sources.
- **Only models trained on the out-of-distribution split may be scored on it.** The
  within-distribution split puts 137 of the 152 images in train.
- Every row is `complete=False` (plot-level annotation: trees outside the plot are real but
  unlabelled), which is the likely cause of the AP gap above.
- The images are 400 px NEON plots at 10 cm. The 448 px default resize therefore does not
  downsample the dev set; resolution effects here come from *upsampling* (CanopyRS runs
  these at >=1024 px), unlike SelvaBox or Radogoshi where 448 px is a real loss of detail.
- Because we select on it, the NEON MultiTemporal cell of the leaderboard is no longer a
  clean held-out number for models from this program. The other out-of-distribution test
  sources (Radogoshi, Zamboni, NEON_benchmark) and the Allen/Frey validation split are
  **final-report only**: evaluate a model on them once, when its card is closed as a
  candidate for the leaderboard, not during iteration.

## Nightly loop (manual kick-off)

Run `/nightly` in the main checkout in the evening. It:

1. Reads the morning state: finished jobs for `running` cards, fills their reports and
   card results, regenerates `BOARD.md`.
2. Picks up to the nightly budget of `ready` cards whose `depends_on` are all `done`.
3. For each, starts an agent in its own git worktree and branch (`exp/E###-<slug>`) that
   implements the change, runs the memory check, submits, and writes the ledger entry.
4. Sets those cards to `running` with their job IDs and stops. No queue polling.

Agents may edit code and submit jobs inside their worktree. They do not merge into
`canopyrs-sota-experiments`, do not change card status, and do not touch `main`.

### Budget (placeholder, to confirm)

- At most 2 new experiments per night.
- At most 4 GPUs and 48 h wall time per experiment.
- QOS `ewhite` allows 10 GPUs and 1187.5 GB memory in total; follow CLAUDE.md section 6.

## Baselines every card is compared against

Out-of-distribution test, NEON MultiTemporal rows, v0.25:

`dev_recall` on a card is **pooled recall at IoU 0.4 at 30 predictions per image**
(`scripts/dev_recall_curve.py`). Leaderboard recall is shown for reference only; it is not
comparable across models that emit different numbers of boxes.

| Model | dev_recall (R40 @ 30) | R60 @ 30 | R40 @ 60 | Max R40 | Leaderboard recall |
|---|--:|--:|--:|--:|--:|
| CanopyRS DINO Swin-L (released weights) | 0.502 | 0.405 | 0.735 | 0.938 | 0.838 |
| DeepForest RetinaNet fine-tuned, NMS 0.2 | 0.469 | 0.354 | 0.686 | 0.744 | 0.759 |
| DeepForest RetinaNet fine-tuned, NMS 0.05 (leaderboard) | 0.457 | 0.343 | – | 0.628 | 0.640 |

At leaderboard settings, fine-tuning DeepForest on MillionTrees did not improve it on this
source (recall 0.666 -> 0.640); the release weights have not been run at a matched budget. The scope for now is this source only, not the wider leaderboard.
