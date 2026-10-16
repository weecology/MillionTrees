# MillionTrees SLURM job ledger

Project-local ledger read by `checklog`. Append-only; one entry per job ID:

```
## <JOBID> — <YYYY-MM-DD HH:MM> — <script name>
Why: <one line — goal/hypothesis>
Next: <one line — log to read / dependent job / table to update>
```

Jobs submitted before 2026-09-30 are recorded in the shared `/home/b.weinstein/logs/job_ledger.md`
(v0.25 leaderboard refresh: 42874753–42874768, plus resubmits 43652099–43652101).
Open items carried over from there:

## 43652099 — 2026-09-28 13:21 — training/slurm/pretrain_detectron2.sbatch (--array=1, OOD stage 1, --mem=64G)
Why: rerun of 42874764 (OOM at 40G); fresh v0.25 OOD stage-1 export needed for the box_pretrained_full arm.
Next: mt_pretrain_d2_43652099_1.{out,err}; unblocks 43652100. Result: PENDING

## 43652100 — 2026-09-28 13:21 — training/slurm/train_polygons_d2_ablation.sbatch (OOD, --array=1, afterok:43652099)
Why: replacement for cancelled 42874766; OOD box_pretrained_full Table 6 arm.
Next: training/polygons/outputs/detectron2_ablation/out-of-distribution/box_pretrained_full/; then val-F1 checkpoint sweep before Table 6. Result: PENDING

## 43652101 — 2026-09-28 13:21 — existing_models/slurm/eval_detectree2.sbatch (--array=1, OOD, --mem=400G)
Why: rerun of 42874759_1 (OOM at 200G); the OOD detectree2 row in docs/leaderboard.md is still the stale v0.24 number.
Next: existing_models/detectree2/outputs/out-of-distribution/results_polygons_out-of-distribution.txt, then regenerate leaderboard. Result: PENDING

## 43652099 — RESULT (pretrain_detectron2 OOD stage 1, COMPLETED 2026-09-28 16:04, 2h41)
Result: "Verified COCO init" present; box_recall 0.176 before -> best ~0.36 (final 0.347); 295-tensor export + merged pkl written 2026-09-28. Gates pass. Entry above still reads PENDING (filled in 2026-09-30 via checklog).

## 43652100 — RESULT (d2 ablation OOD arm 1 box_pretrained_full, COMPLETED 2026-09-28 19:34, 3h30)
Result (LAST ITERATE, not for Table 6): R 0.399 / P 0.946 / AP40 0.273 / AP60 0.209 (COCO control last-iterate 0.396 / 0.945 / 0.270 / 0.204, so no gain). Comet viz uploads fail (file name > 100 chars); results unaffected. Checkpoint sweep + val-F1 selection still required.

## 43652101 — RESULT (eval_detectree2 OOD, COMPLETED 2026-09-28 14:11, 50 min, --mem=400G)
Result: R 0.617 / P 0.640 / AP40 0.306 / AP60 0.222, bit-identical to the v0.24 backup (inference is deterministic; plausible since the OOD test set is unchanged). counting_mae is nan. No OOM at 400G.

## 45712357 — 2026-10-12 18:31 — experiments/runs/E001/eval_canopyrs_neon_resolution.sbatch
Why: [E001] released CanopyRS DINO Swin-L on NEON MultiTemporal boxes only, 8 loader-size x model-input-size settings, to learn whether the 448 px leaderboard frame and CanopyRS's internal upsampling change recall on this source.
Next: mt_E001_canopyrs_neon_res_45712357.{out,err}; experiments/runs/E001/outputs/*/threshold_sweep.csv + preds_boxes.pkl; write notes/experiments/E001.md and decide E002/E003 input sizes.

## 45712357 — RESULT (E001 CanopyRS NEON MultiTemporal resolution, COMPLETED 2026-10-12 18:51, 19 min, 1 L4)
Result: leaderboard frame reproduces (448->1024: R 0.838 / P 0.878 at t=0.30). Loader size is irrelevant (400 / 448 / 1024 -> R 0.838-0.839). Model input 600-1777 px is flat (R 0.817-0.837 at t=0.30; max recall 0.92-0.94 at t=0.05); only native 400 px with no upsampling hurts (R 0.631 at t=0.30, best F1 0.828). Resolution does not explain CanopyRS's lead on this source. Report notes/experiments/E001.md still to write.

## 45717711 — 2026-10-12 19:36 — experiments/runs/E002/eval_retinanet_neon_inference.sbatch
Why: [E002] inference-only: fine-tuned OOD DeepForest RetinaNet on NEON MultiTemporal boxes, 8 settings of NMS IoU threshold (default 0.05) x input size, to test whether its recall deficit vs CanopyRS (0.64 vs 0.84) is an inference setting rather than the weights.
Next: mt_E002_retinanet_neon_infer_45717711.{out,err}; experiments/runs/E002/outputs/*/threshold_sweep.csv + preds_boxes.pkl; write notes/experiments/E002.md; decides whether a retrain arm is needed before E003.

## 45717711 — RESULT (E002 RetinaNet NEON MultiTemporal inference sweep, COMPLETED 2026-10-12, 4 min, 1 L4)
Result: NMS IoU 0.05 -> 0.2 lifts recall 0.640 -> 0.759, F1 0.770 -> 0.848, precision 0.965 -> 0.960, no retraining (CanopyRS: 0.838 / 0.857). At a matched 30 predictions per image the true gap is small: R40 CanopyRS 0.502 vs RetinaNet 0.457 (NMS 0.05) / 0.469 (NMS 0.2); R60 0.405 vs 0.343 / 0.354. Model input 448 collapses (R 0.210), 1200 hurts (0.576). Report notes/experiments/E002.md.

## 46242436 — 2026-10-16 — experiments/runs/E005/train_boxes_ood_nms02.sbatch (SMOKE=1)
Why: [E005] smoke test of the --nms-thresh 0.2 OOD RetinaNet retrain on 2x L4 (DDP, 2 train + 2 val batches).
Next: COMPLETED exit 0 in 1m41s; NMS 0.2 confirmed in config, model, validation and the reloaded checkpoint. Gates 46242623. Result: PASS

## 46242623 — 2026-10-16 — experiments/runs/E005/train_boxes_ood_nms02.sbatch (worktree exp/E005-retinanet-nms02-retrain @96892bd)
Why: [E005] retrain OOD RetinaNet identical to train_boxes.sbatch except nms_thresh 0.2 during validation/checkpoint selection, to test whether dev_recall beats E002's 0.469.
Next: mt_E005_train_boxes_ood_nms02_46242623.{out,err}; ckpt in .claude/worktrees/agent-ad9310234cb86065e/experiments/runs/E005/outputs/train/checkpoints/; unblocks 46242627. Result: PENDING

## 46242627 — 2026-10-16 — experiments/runs/E005/eval_neon_nms02.sbatch (afterok:46242623)
Why: [E005] dev eval of the E005 best checkpoint on NEON MultiTemporal at NMS 0.2 (--sweep --save-predictions), same protocol as E002.
Next: .../agent-ad9310234cb86065e/experiments/runs/E005/outputs/nms0.2/; run scripts/dev_recall_curve.py vs E001 CanopyRS + E002 NMS 0.2 dumps -> notes/experiments/E005_recall_curve.csv, write notes/experiments/E005.md. Result: PENDING
