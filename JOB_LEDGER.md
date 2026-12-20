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

## 46243408 / 46243414 / 46248124 — 2026-10-16 — E003 export + smoke (backfilled from shared ledger 2026-10-19)
Result: export COMPLETED (5 min); smoke 46243414 FAILED in val (COCOEvaluator max_dets ListConfig), fixed in a24e5d0; smoke rerun 46248124 COMPLETED: 0.53 s/iter on 4x B200, val + model_best + resume (400->450) all work, 54 GB peak. Comet e8b9c7c686b844be8c25aeae4399d842.

## 46712607 — 2026-10-19 15:18 — experiments/runs/E003/train_dino.sbatch (worktree exp/E003-dino-swinl-anchor @a24e5d0, 4x B200, 72h, --mem=96G)
Why: [E003] train CanopyRS DINO Swin-L (COCO init, dino_swinL_multi_NQOS recipe) on MillionTrees v0.25 OOD boxes, 80 ep, model_best on OOD val bbox/AP, to test whether the CanopyRS architecture/recipe (not its training data) explains its NEON MultiTemporal lead.
Next: mt_E003_dino_train_46712607.{out,err}; ckpts in /blue/ewhite/b.weinstein/experiments/E003/train/ (resubmit same script to resume if it hits 72h); Comet name boxes-out-of-distribution-pretrained-lr0.0001-E003; unblocks 46712608. Result: PENDING

## 46712608 — 2026-10-19 15:18 — experiments/runs/E003/eval_dev.sbatch (afterok:46712607)
Why: [E003] dev eval of model_best + model_final on NEON MultiTemporal in the E001 frame, --sweep + prediction dumps, then dev_recall_curve vs released CanopyRS (E001 dump).
Next: experiments/runs/E003/outputs/{model_best,model_final}_loader0_model0/ + dev_recall_curve.csv; write notes/experiments/E003.md. If train needs a resume, this dependency breaks — resubmit eval afterok the resume job. Result: PENDING

## 46242623 + 46242627 — RESULT (E005 NMS-0.2 retrain + NEON MultiTemporal dev eval, checked 2026-10-20)
Result: train COMPLETED 13h21m (exit 0:0), NMS 0.2 confirmed in val + reloaded best ckpt; eval COMPLETED 1m (exit 0:0). E005 does NOT beat E002 on the dev set: pooled R40 @30 preds/img 0.450 vs E002 NMS 0.2 0.469 (E002 NMS 0.05 0.457; CanopyRS 0.502); max R40 0.711 vs 0.744; R40 @60 0.656 vs 0.686. Leaderboard-style NEON MT (best F1, thr 0.10): recall 0.724 / precision 0.953 / F1 0.823 vs E002 NMS 0.2 0.759 / 0.960 / 0.848. Retraining at NMS 0.2 is slightly worse than just raising NMS at inference on the released ckpt. E005 OOD-split test (train-end results): recall 0.760, maskaware precision 0.851, AP40 0.525, AP60 0.370 (released leaderboard OOD row: 0.701 / 0.846 / 0.495 / 0.335, but that row is at NMS 0.05). Per-site R40@30: E005 beats E002 NMS 0.2 at ABBY/HARV/MLBS, loses TEAK/BART.
Next: write notes/experiments/E005.md, set dev_recall 0.450 on the card and mark done; curve csv (scratch) /tmp/claude-4736/-blue-ewhite-b-weinstein-src-BOEM/f099a0d3-e6ea-43de-ade4-9b6179748201/scratchpad/e005_curve.csv -> notes/experiments/E005_recall_curve.csv. Comet run not verified against the 8b882ef016a84475a1ee01a01b425fe9 link.

## 47042609_0 — 2026-10-21 13:48 — experiments/runs/E006/eval_full_ood.sbatch (arm dino_model_best, worktree agent-a91b9b10de210f040)
Why: [E006] full TreeBoxes OOD test eval (all sources, --sweep + preds dump) to compare the E003 DINO model_best checkpoint to DeepForest (fine-tuned RetinaNet at NMS 0.05/0.2, and release weights) on every source.
Next: mt_E006_full_ood_47042609_0.{out,err}; experiments/runs/E006/outputs/dino_model_best/{threshold_sweep.csv,preds_boxes.pkl,viz}; build per-source table (recall/maskaware precision/AP40/AP60 + R40@matched preds) -> notes/experiments/E006.md. Result: PENDING

## 47042609_1 — 2026-10-21 13:48 — experiments/runs/E006/eval_full_ood.sbatch (arm retinanet_nms0.05, worktree agent-a91b9b10de210f040)
Why: [E006] full TreeBoxes OOD test eval (all sources, --sweep + preds dump) to compare the E003 DINO model_best checkpoint to DeepForest (fine-tuned RetinaNet at NMS 0.05/0.2, and release weights) on every source.
Next: mt_E006_full_ood_47042609_1.{out,err}; experiments/runs/E006/outputs/retinanet_nms0.05/{threshold_sweep.csv,preds_boxes.pkl,viz}; build per-source table (recall/maskaware precision/AP40/AP60 + R40@matched preds) -> notes/experiments/E006.md. Result: PENDING

## 47042609_2 — 2026-10-21 13:48 — experiments/runs/E006/eval_full_ood.sbatch (arm retinanet_nms0.2, worktree agent-a91b9b10de210f040)
Why: [E006] full TreeBoxes OOD test eval (all sources, --sweep + preds dump) to compare the E003 DINO model_best checkpoint to DeepForest (fine-tuned RetinaNet at NMS 0.05/0.2, and release weights) on every source.
Next: mt_E006_full_ood_47042609_2.{out,err}; experiments/runs/E006/outputs/retinanet_nms0.2/{threshold_sweep.csv,preds_boxes.pkl,viz}; build per-source table (recall/maskaware precision/AP40/AP60 + R40@matched preds) -> notes/experiments/E006.md. Result: PENDING

## 47042609_3 — 2026-10-21 13:48 — experiments/runs/E006/eval_full_ood.sbatch (arm deepforest_release, worktree agent-a91b9b10de210f040)
Why: [E006] full TreeBoxes OOD test eval (all sources, --sweep + preds dump) to compare the E003 DINO model_best checkpoint to DeepForest (fine-tuned RetinaNet at NMS 0.05/0.2, and release weights) on every source.
Next: mt_E006_full_ood_47042609_3.{out,err}; experiments/runs/E006/outputs/deepforest_release/{threshold_sweep.csv,preds_boxes.pkl,viz}; build per-source table (recall/maskaware precision/AP40/AP60 + R40@matched preds) -> notes/experiments/E006.md. Result: PENDING

## 49330243 — 2026-11-03 13:10 — experiments/runs/E007/export_coco_wd.sbatch (worktree exp/E007-deepforest-default-vs-canopyrs @80e468a)
Why: [E007] export v0.25 within-distribution train+validation to CanopyRS COCO layout (incl. NEON MultiTemporal, which is WD train) so released CanopyRS can be fine-tuned on the WD split.
Next: mt_E007_export_coco_wd_49330243.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/coco_wd/manifest.json; gates the WD task of the canopyrs_ft array. Result: PENDING

## 49330244 — 2026-11-03 13:10 — experiments/runs/E007/eval.sbatch (ARM=deepforest_release, SPLIT=within-distribution)
Why: [E007] arm 4 "before" model: weecology/deepforest-tree zero-shot on the WD test split, sweep + preds dump + viz, for the per-source comparison against CanopyRS and the DINOv3 candidate.
Next: mt_E007_eval_deepforest_release_wit_49330244.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/eval/within-distribution/deepforest_release/; feeds make_report.py. Result: PENDING

## 49330245 — 2026-11-03 13:10 — experiments/runs/E007/eval.sbatch (ARM=retinanet_ft_nms0.05, SPLIT=within-distribution)
Why: [E007] reference row: v0.25 leaderboard DeepForest ResNet-50 fine-tuned (boxes-best-v4) at default NMS 0.05, WD test, same protocol as the new arms.
Next: mt_E007_eval_retinanet_ft_nms0.05_wit_49330245.{out,err}; .../E007/eval/within-distribution/retinanet_ft_nms0.05/; feeds make_report.py. Result: PENDING

## 49330247 — 2026-11-03 13:10 — experiments/runs/E007/eval.sbatch (ARM=retinanet_ft_nms0.2, SPLIT=within-distribution)
Why: [E007] same checkpoint at NMS 0.2 (E002's recall lever), WD test.
Next: mt_E007_eval_retinanet_ft_nms0.2_wit_49330247.{out,err}; .../E007/eval/within-distribution/retinanet_ft_nms0.2/; feeds make_report.py. Result: PENDING

## 49330248 — 2026-11-03 13:10 — experiments/runs/E007/eval.sbatch (ARM=deepforest_release, SPLIT=out-of-distribution)
Why: [E007] arm 4 "before" model on the OOD test split (reruns E006 task 3 into the E007 tree so every arm uses one protocol).
Next: mt_E007_eval_deepforest_release_out_49330248.{out,err}; .../E007/eval/out-of-distribution/deepforest_release/; should match E006 47042609_3 (F1 0.638 at t=0.10). Result: PENDING

## 49330249 — 2026-11-03 13:10 — experiments/runs/E007/eval.sbatch (ARM=retinanet_ft_nms0.05, SPLIT=out-of-distribution)
Why: [E007] reference row, OOD, NMS 0.05 (should reproduce E006 47042609_1, F1 0.776).
Next: mt_E007_eval_retinanet_ft_nms0.05_out_49330249.{out,err}; .../E007/eval/out-of-distribution/retinanet_ft_nms0.05/. Result: PENDING

## 49330250 — 2026-11-03 13:10 — experiments/runs/E007/eval.sbatch (ARM=retinanet_ft_nms0.2, SPLIT=out-of-distribution)
Why: [E007] reference row, OOD, NMS 0.2 (should reproduce E006 47042609_2, F1 0.816).
Next: mt_E007_eval_retinanet_ft_nms0.2_out_49330250.{out,err}; .../E007/eval/out-of-distribution/retinanet_ft_nms0.2/. Result: PENDING

## 49330527 — 2026-11-03 13:20 — experiments/runs/E007/eval.sbatch (ARM=canopyrs_release, SPLIT=within-distribution)
Why: [E007] arm 1: released CanopyRS DINO Swin-L (local copy of HF rev b7fba7c) zero-shot on WD test with sweep + preds dump, so it can be compared per source / at matched budget (the leaderboard row has no dump).
Next: mt_E007_eval_canopyrs_release_wit_49330527.{out,err}; .../E007/eval/within-distribution/canopyrs_release/; should reproduce leaderboard WD row (R 0.711 / P 0.758 at t=0.30). Result: PENDING

## 49330528 — 2026-11-03 13:20 — experiments/runs/E007/eval.sbatch (ARM=canopyrs_release, SPLIT=out-of-distribution)
Why: [E007] arm 1 on OOD test (never run with a dump on the full OOD split; E001 was NEON MultiTemporal only).
Next: mt_E007_eval_canopyrs_release_out_49330528.{out,err}; .../E007/eval/out-of-distribution/canopyrs_release/; should reproduce leaderboard OOD row (R 0.842 / P 0.864). Result: PENDING

## 49330529 — 2026-11-03 13:20 — experiments/runs/E007/train_canopyrs_ft.sbatch (SMOKE=1, --array=1 OOD, 300 iters, 4x B200)
Why: [E007] smoke: released CanopyRS checkpoint loads into train_detrex_mt.py as init, val + model_best + checkpointing work.
Next: mt_E007_canopyrs_ft_smoke_49330529_1.{out,err}; look for "Loading from ... canopyrs_model_best.pth" with no missing-key warnings for the backbone/transformer; gates 49330530 + 49330531. Result: PENDING

## 49330530 — 2026-11-03 13:20 — experiments/runs/E007/train_canopyrs_ft.sbatch (--array=0 WD, afterok:49330529:49330243)
Why: [E007] arm 2: fine-tune released CanopyRS on MT v0.25 WD train, 20 epochs, CanopyRS recipe, model_best on validation split.
Next: mt_E007_canopyrs_ft_49330530_0.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/canopyrs_ft_wd/model_best.pth; Comet boxes-within-distribution-pretrained-lr0.0001-E007-canopyrs-ft; resubmit same script --array=0 to resume if it hits 30h; unblocks 49330532. Result: PENDING

## 49330531 — 2026-11-03 13:20 — experiments/runs/E007/train_canopyrs_ft.sbatch (--array=1 OOD, afterok:49330529)
Why: [E007] arm 2 on the OOD train split (reuses E003's coco_ood export).
Next: mt_E007_canopyrs_ft_49330531_1.{out,err}; .../E007/canopyrs_ft_ood/model_best.pth; unblocks 49330533. Result: PENDING

## 49330532 — 2026-11-03 13:20 — experiments/runs/E007/eval.sbatch (ARM=canopyrs_ft, SPLIT=within-distribution, afterok:49330530)
Why: [E007] score fine-tuned CanopyRS on WD test, same protocol as all arms.
Next: .../E007/eval/within-distribution/canopyrs_ft/; feeds make_report.py. If 49330530 needs a resume, this dependency breaks: resubmit afterok the resume job. Result: PENDING

## 49330533 — 2026-11-03 13:20 — experiments/runs/E007/eval.sbatch (ARM=canopyrs_ft, SPLIT=out-of-distribution, afterok:49330531)
Why: [E007] score fine-tuned CanopyRS on OOD test.
Next: .../E007/eval/out-of-distribution/canopyrs_ft/; feeds make_report.py. Result: PENDING

## 49331380 — 2026-11-03 13:45 — experiments/runs/E007/train_dinov3.sbatch (SMOKE=1, --array=1 OOD, 2x B200, worktree @9111567)
Why: [E007] smoke: DeepForest retinanet_dinov3 (Josh's retinanet-dinov3-backbone @8f411e70, .venv-dinov3) builds through train.py --init-mode dinov3, init guard passes, DDP + bf16 + cosine + box_f1 checkpointing + final eval run.
Next: mt_E007_dinov3_smoke_49331380_1.{out,err}; look for "Verified DINOv3 init" and "deepforest commit OK"; gates 49331381 + 49331382. Result: PENDING

## 49331381 — 2026-11-03 13:45 — experiments/runs/E007/train_dinov3.sbatch (--array=0 WD, afterok:49331380)
Why: [E007] arm 3: DeepForest RetinaNet + DINOv3 ViT-L sat493m (unfrozen) trained on MT v0.25 WD train, 30 ep cosine lr 0.02, bs 2x16, flip/rot90 aug, best box_f1 on validation split; the candidate new DeepForest default tree model.
Next: mt_E007_dinov3_49331381_0.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/dinov3_within-distribution/checkpoints/boxes-best.ckpt; Comet boxes-within-distribution-pretrained-lr0.02-E007-dinov3; unblocks 49331383, 49331385. Result: PENDING

## 49331382 — 2026-11-03 13:45 — experiments/runs/E007/train_dinov3.sbatch (--array=1 OOD, afterok:49331380)
Why: [E007] arm 3 on the OOD train split.
Next: mt_E007_dinov3_49331382_1.{out,err}; .../E007/dinov3_out-of-distribution/checkpoints/boxes-best.ckpt; unblocks 49331384, 49331386. Result: PENDING

## 49331383 / 49331385 — 2026-11-03 13:45 — experiments/runs/E007/eval.sbatch (ARM=dinov3_nms0.05 / dinov3_nms0.2, SPLIT=within-distribution, afterok:49331381)
Why: [E007] score the DINOv3 WD checkpoint at DeepForest's default NMS 0.05 and at NMS 0.2; the report keeps the better as the "after" arm.
Next: .../E007/eval/within-distribution/dinov3_nms{0.05,0.2}/; then run make_report.py. Result: PENDING

## 49331384 / 49331386 — 2026-11-03 13:45 — experiments/runs/E007/eval.sbatch (ARM=dinov3_nms0.05 / dinov3_nms0.2, SPLIT=out-of-distribution, afterok:49331382)
Why: [E007] same, OOD.
Next: .../E007/eval/out-of-distribution/dinov3_nms{0.05,0.2}/; then run make_report.py. Result: PENDING

## 49331413 — 2026-11-03 13:55 — experiments/runs/E007/report.sbatch (afterok: the 8 zero-shot/reference evals)
Why: [E007] preliminary per-source report from the arms that need no training (CanopyRS release, DeepForest release, ResNet fine-tuned), and first test of make_report.py; also builds the GT+mask cache for the final run.
Next: mt_E007_report_49331413.{out,err}; notes/experiments/E007/E007_{per_source,summary}.csv + docs/public/E007/*.png; rerun report.sbatch after the canopyrs_ft and dinov3 evals land. Result: PENDING

## 49330243 — RESULT (E007 WD COCO export, COMPLETED 2026-11-03, 2m21s)
Result: 15 train locations (incl. neon_multitemporal 137, radogoshi 1380), 13,627 images / 795,768 boxes = the WD train split exactly; + allen/frey valid fold. 47 GB at /blue/ewhite/b.weinstein/experiments/E007/coco_wd. All 15 names match canopyrs_ft_wd.yaml.

## 49330249 + 49330250 — RESULT (E007 ResNet-50 fine-tuned reference, OOD, COMPLETED 2026-11-03, ~5.5 min each)
Result: best F1 NMS 0.05 t=0.20 R 0.674 / P 0.916 / F1 0.776; NMS 0.2 t=0.20 R 0.738 / P 0.913 / F1 0.816. Identical to E006 47042609_1/_2, so the E007 eval path reproduces earlier runs.

## 49330529 — RESULT — CanopyRS FT smoke
Result: PASS. Released CanopyRS checkpoint loaded with no missing/unexpected-key warnings; 300 iters, val bbox/AP 11.5 -> 12.4, model_best saved. Full FT chain released (49330530 WD running, 49330531 OOD queued on QOSGrpGRES).

## 49331380 — RESULT — DINOv3 smoke
Result: PASS. deepforest commit 8f411e70 asserted; "Verified DINOv3 init: all 415 encoder tensors match sat493m"; DDP on 2 GPUs OK; box_f1 logged (0.0 after 1 smoke epoch, expected).

## 49331381 / 49331382 — RESULT — DINOv3 train WD / OOD
Result: COMPLETED in 1h23 / 1h34 (~2.5 min/epoch on 2xB200, not the 36h budgeted). WD early-stopped ep 26 (val_loss patience 10), OOD ran all 30. Best-ckpt (val_loss on validation split) test: WD R 0.705 / MAP 0.757 / AP40 0.544 / AP60 0.426; OOD R 0.753 / MAP 0.863 / AP40 0.560 / AP60 0.405 (score thresh 0.4, NMS 0.05).

## 49330244 49330245 49330247 49330248 49330527 49330528 49331413 — RESULT — zero-shot/reference evals + preliminary report
Result: all COMPLETED. Best-F1 macro F1 — WD: CanopyRS release 0.733, ResNet-FT(nms0.2) 0.767, DeepForest release 0.503. OOD: CanopyRS release 0.853, ResNet-FT 0.816, DeepForest release 0.638. Outputs: notes/experiments/E007/E007_summary.csv (worktree).

## 49352870 — 2026-11-03 — experiments/runs/E007/report.sbatch
Why: Re-score E007 with the DINOv3 arm added (both splits) so the candidate default model sits beside CanopyRS release and the DeepForest release.
Next: afterok 49331384+49331386 (DINOv3 OOD evals); read notes/experiments/E007/E007_summary.csv; rerun again once canopyrs_ft evals 49330532/49330533 land.

## 49532741 — 2026-11-04 11:48 — experiments/runs/E007/report.sbatch
Why: [E007] rerun report with canopyrs_ft evals (49330532/33) landed, so AP40/AP60 for the fine-tuned CanopyRS row can go on the leaderboard.
Next: mt_E007_report_49532741.{out,err}; .claude/worktrees/E007/notes/experiments/E007/E007_summary.csv; then add DINOv3 + CanopyRS-FT TreeBoxes rows to scripts/make_benchmark_table.py and regenerate docs/leaderboard.md. Result: PENDING

## 49532741 — RESULT — E007 report (2026-11-04)
Result: FAILED exit 120 after 27m48s; logs no longer on disk so cause unknown. E007_summary.csv unchanged (no canopyrs_ft row). Resubmitted as 49812972.

## 49812972 — 2026-11-05 13:46 — experiments/runs/E007/report.sbatch
Why: [E007] rerun of failed 49532741 so canopyrs_ft + DINOv3 + DeepForest-release rows exist side by side; needed before planning the DeepForest checkpoint PR.
Next: mt_E007_report_49812972.{out,err}; .claude/worktrees/E007/notes/experiments/E007/E007_summary.csv (expect canopyrs_ft rows); if it fails again read .err first. Result: PENDING

## 49814435 — 2026-11-05 13:50 — experiments/runs/E007/train_dinov3.sbatch (SEED=1, --array=0-1 WD/OOD, 2x B200)
Why: [E014] seed variance for the DINOv3 RetinaNet (seed 0 = 49331381/82); needed to say whether DINOv3 beats the R50 RetinaNet beyond noise before the DeepForest checkpoint PR.
Next: mt_E007_dinov3_49814435_{0,1}.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/dinov3_<split>_seed1/checkpoints/boxes-best.ckpt; then eval.sbatch per seed (needs ARM path for seeded dirs) and a seed-spread figure. Result: PENDING

## 49814436 — 2026-11-05 13:50 — experiments/runs/E007/train_dinov3.sbatch (SEED=2, --array=0-1 WD/OOD, 2x B200)
Why: [E014] seed variance for the DINOv3 RetinaNet (seed 0 = 49331381/82); needed to say whether DINOv3 beats the R50 RetinaNet beyond noise before the DeepForest checkpoint PR.
Next: mt_E007_dinov3_49814436_{0,1}.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/dinov3_<split>_seed2/checkpoints/boxes-best.ckpt; then eval.sbatch per seed (needs ARM path for seeded dirs) and a seed-spread figure. Result: PENDING

## 49814435 / 49814436 — RESULT — CANCELLED 2026-11-05 while PENDING
Result: DINOv3 seed-variance arms cancelled before starting; essentials (report, shipping threshold/NMS, license, final checkpoints) come first. SEED option in train_dinov3.sbatch kept for later.

## 51037898 — 2026-11-12 12:22 — existing_models/slurm/capture_treeformer_sam2_steps.sbatch
Why: Save each step (density map, peak points, SAM2 masks, GT) of the v0.25 TreeFormer->SAM2 cross-geometry pipeline for 12 crossgeometry test images (median-count tiles from Lefebvre, Troles, NEON MultiTemporal, Takeshige) to build the cross-geometry concept + steps figure.
Next: mt_tf_sam2_capture_steps_51037898.{out,err}; npz files in /blue/ewhite/b.weinstein/experiments/crossgeometry_figure/steps/; then build the figure with scripts/make_crossgeometry_figure.py. Result: PENDING

## 51037898 — RESULT — TreeFormer->SAM2 step capture
Result: COMPLETED in 1m09s; 12 npz written to /blue/ewhite/b.weinstein/experiments/crossgeometry_figure/steps/. Figure: docs/public/blog/crossgeometry_treeformer_sam2.png (scripts/make_crossgeometry_figure.py). Side finding: 9 Lefebvre et al. 2024 crossgeometry test tiles (all from the afcagauthier ortho, cog_494-565) are pure white but carry 145 GT crowns (0.7% of Lefebvre's 21,546) — packaging/nodata bug, scored as misses for every model.

## 52010713 / 52010715 — RESULT — E007 eval deepforest_release_nms0.2 WD / OOD (unlogged at submit, 2026-11-19; backfilled 2026-11-30 by checklog)
Result: COMPLETED 30 / 21 min. Best F1 WD t=0.10 R 0.437 / P 0.632 / AP40 0.267 / F1 0.517; OOD t=0.05 R 0.606 / P 0.729 / AP40 0.320 / F1 0.662 (vs NMS 0.05: 0.503 / 0.638). Not yet in E007_summary.csv; picked up by report 53547092.

## 53547087 — 2026-11-30 14:11 — experiments/runs/E007/train_dinov3.sbatch (BACKBONE=web, --array=0-1 WD/OOD, 2x B200, --mem=32G)
Why: [E007] backbone ablation: DINOv3 ViT-L/16 web (lvd1689m) vs the sat493m arm (49331381/82), identical recipe; a DINOv3 author says web pretraining beats satellite for detection.
Next: mt_E007_dinov3_53547087_{0,1}.{out,err} (check "Verified DINOv3 init ... lvd1689m"); ckpts /blue/ewhite/b.weinstein/experiments/E007/dinov3web_<split>/checkpoints/boxes-best.ckpt; Comet boxes-<split>-pretrained-lr0.02-E007-dinov3web; unblocks 53547088-91. Result: PENDING

## 53547088 / 53547089 — 2026-11-30 14:11 — experiments/runs/E007/eval.sbatch (ARM=dinov3web_nms0.05 / dinov3web_nms0.2, SPLIT=within-distribution, afterok:53547087_0)
Why: [E007] score the web-backbone WD checkpoint at NMS 0.05 and 0.2, same protocol as dinov3 (sat) arms.
Next: /blue/ewhite/b.weinstein/experiments/E007/eval/within-distribution/dinov3web_nms{0.05,0.2}/; feeds report 53547092. Result: PENDING

## 53547090 / 53547091 — 2026-11-30 14:11 — experiments/runs/E007/eval.sbatch (ARM=dinov3web_nms0.05 / dinov3web_nms0.2, SPLIT=out-of-distribution, afterok:53547087_1)
Why: [E007] same, OOD.
Next: /blue/ewhite/b.weinstein/experiments/E007/eval/out-of-distribution/dinov3web_nms{0.05,0.2}/; feeds report 53547092. Result: PENDING

## 53547092 — 2026-11-30 14:11 — experiments/runs/E007/report.sbatch (afterok:53547088:53547089:53547090:53547091)
Why: [E007] re-score all arms with dinov3web beside dinov3 (sat) + deepforest_release_nms0.2; answers web vs sat (single seed each — differences under ~0.01-0.02 F1 are not readable).
Next: mt_E007_report_53547092.{out,err}; .claude/worktrees/E007/notes/experiments/E007/E007_summary.csv; add web-vs-sat paragraph to notes/experiments/E007.md. Result: PENDING

## 53547087 – 53547092 — RESULT — DINOv3 web (lvd1689m) vs sat493m backbone (checked 2026-12-01)
Result: all COMPLETED exit 0 (train 61 / 46 min; "Verified DINOv3 init: all 415 encoder tensors match ...lvd1689m" on both). Early-stopped; best ckpt epoch 7 WD / 3 OOD (sat: 15 / 19). Best F1 at NMS 0.2: WD web 0.779 (R 0.750 / P 0.811 / AP40 0.570 / AP60 0.449) vs sat 0.775 (0.749 / 0.802 / 0.580 / 0.456); OOD web 0.861 (0.804 / 0.926 / 0.607 / 0.445) vs sat 0.861 (0.816 / 0.912 / 0.606 / 0.445). Tie within single-seed noise. Report did not add a deepforest_release_nms0.2 row (resolve_arm prefers the exact deepforest_release dir).

## 53697151 — 2026-12-01 15:00 — training/slurm/train_boxes_dinov3web.sbatch (--array=0-1 WD/OOD, 2x B200, --mem=32G)
Why: leaderboard row "DeepForest (RetinaNet, DINOv3 ViT-L web)" for TreeBoxes v0.25, canonical rerun from the main checkout of the E007 web arm (53547087, best F1 0.779 WD / 0.861 OOD), checkpoint on validation split.
Next: mt_train_boxes_dinov3web_53697151_{0,1}.{out,err} (check "Verified DINOv3 init ... lvd1689m"); training/boxes/outputs/dinov3web/<split>/results_<split>.txt; then scripts/make_benchmark_table.py -> docs/leaderboard.md. Result: PENDING

## 53697151_0 — RESULT — leaderboard DINOv3-web RetinaNet, within-distribution (checked 2026-12-02)
Result: COMPLETED 09:38, 1h06, exit 0; commit 8f411e70 + "Verified DINOv3 init ... lvd1689m" OK; best ckpt epoch 7. Leaderboard protocol (score 0.10, NMS 0.05): R 0.700 / MAP 0.778 / F1 0.737 / AP40 0.522 / AP60 0.410 / counting MAE 10.28 — reproduces E007 web 53547087_0 (0.698 / 0.781 / 0.737 / 0.529 / 0.418) and sat 49331381 (F1 0.730). 17 COMET viz-upload errors (filename >100 chars) only. 53697151_1 (OOD) still PENDING on QOSGrpGRES.

## 53914727 — 2026-12-02 18:55 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=release MODE=image SPLIT=within-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: weecology/deepforest-tree via predict_image on native crops (leaderboard uses predict_step on 448-squashed crops), same TreeBoxes scoring.
Next: mt_df_user_eval_53914727.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/within-distribution/release_image/threshold_sweep.csv; compare to E007 eval/within-distribution/deepforest_release and the dinov3_image twin, then build the DeepForest-user figure.

## 53914729 — 2026-12-02 18:55 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=release MODE=tile SPLIT=within-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: weecology/deepforest-tree via predict_tile on native crops (leaderboard uses predict_step on 448-squashed crops), same TreeBoxes scoring.
Next: mt_df_user_eval_53914729.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/within-distribution/release_tile/threshold_sweep.csv; compare to E007 eval/within-distribution/deepforest_release and the dinov3_tile twin, then build the DeepForest-user figure.

## 53914842 — 2026-12-02 18:55 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=release MODE=image SPLIT=out-of-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: weecology/deepforest-tree via predict_image on native crops (leaderboard uses predict_step on 448-squashed crops), same TreeBoxes scoring.
Next: mt_df_user_eval_53914842.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/out-of-distribution/release_image/threshold_sweep.csv; compare to E007 eval/out-of-distribution/deepforest_release and the dinov3_image twin, then build the DeepForest-user figure.

## 53914843 — 2026-12-02 18:55 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=release MODE=tile SPLIT=out-of-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: weecology/deepforest-tree via predict_tile on native crops (leaderboard uses predict_step on 448-squashed crops), same TreeBoxes scoring.
Next: mt_df_user_eval_53914843.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/out-of-distribution/release_tile/threshold_sweep.csv; compare to E007 eval/out-of-distribution/deepforest_release and the dinov3_tile twin, then build the DeepForest-user figure.

## 53915326 — 2026-12-02 18:59 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=dinov3 MODE=image SPLIT=within-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: E007 DINOv3 RetinaNet (dinov3_within-distribution boxes-best.ckpt, NMS 0.05) via predict_image on native crops, twin of the release_image run.
Next: mt_df_user_eval_53915326.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/within-distribution/dinov3_image/threshold_sweep.csv; then build the DeepForest-user figure (benchmark vs predict_image vs predict_tile).

## 53915327 — 2026-12-02 18:59 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=dinov3 MODE=tile SPLIT=within-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: E007 DINOv3 RetinaNet (dinov3_within-distribution boxes-best.ckpt, NMS 0.05) via predict_tile on native crops, twin of the release_tile run.
Next: mt_df_user_eval_53915327.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/within-distribution/dinov3_tile/threshold_sweep.csv; then build the DeepForest-user figure (benchmark vs predict_image vs predict_tile).

## 53915328 — 2026-12-02 18:59 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=dinov3 MODE=image SPLIT=out-of-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: E007 DINOv3 RetinaNet (dinov3_out-of-distribution boxes-best.ckpt, NMS 0.05) via predict_image on native crops, twin of the release_image run.
Next: mt_df_user_eval_53915328.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/out-of-distribution/dinov3_image/threshold_sweep.csv; then build the DeepForest-user figure (benchmark vs predict_image vs predict_tile).

## 53915329 — 2026-12-02 18:59 — existing_models/slurm/eval_deepforest_user_pipeline.sbatch (ARM=dinov3 MODE=tile SPLIT=out-of-distribution)
Session: milliontrees-14
Why: user-perspective benchmark: E007 DINOv3 RetinaNet (dinov3_out-of-distribution boxes-best.ckpt, NMS 0.05) via predict_tile on native crops, twin of the release_tile run.
Next: mt_df_user_eval_53915329.{out,err}; /blue/ewhite/b.weinstein/experiments/E007/user_eval/out-of-distribution/dinov3_tile/threshold_sweep.csv; then build the DeepForest-user figure (benchmark vs predict_image vs predict_tile).

## 53929014 — 2026-12-02 19:47 — existing_models/slurm/image_size_sweep_deepforest.sbatch (CPU, hpg-milan)
Session: milliontrees-a5
Why: how the TreeBoxes loader image_size (256/448/640/800/1024 x model min_size default-800 vs matched) moves pretrained DeepForest F1 and score distribution; WD test, 30 imgs/source.
Next: existing_models/deepforest/outputs_image_size/within-distribution/{summary,per_source,native_sizes}.csv; mt_df_imgsize_sweep_53929014.{out,err}; OOD twin with SPLIT=out-of-distribution if the effect is real.

## 54032704 — 2026-12-03 15:27 — existing_models/slurm/image_size_sweep_deepforest.sbatch (SPLIT=out-of-distribution PER_SOURCE=100, release weights; CPU, hpg-milan)
Session: milliontrees-15
Why: TreeBoxes loader image_size sensitivity (256/448/640/800/1024 x model min_size 800 vs matched): OOD twin of 53929014, where 448 vs 640-1024 was worth <=0.01 F1.
Next: mt_df_imgsize_sweep_54032704.{out,err}; existing_models/deepforest/outputs_image_size/out-of-distribution/summary.csv; write notes/image_size_sensitivity.md.

## 54032705 — 2026-12-03 15:27 — existing_models/slurm/image_size_sweep_deepforest.sbatch (SPLIT=within-distribution PER_SOURCE=30 ARM=finetuned; CPU, hpg-milan)
Session: milliontrees-15
Why: TreeBoxes loader image_size sensitivity (256/448/640/800/1024 x model min_size 800 vs matched) on the fine-tuned v0.25 leaderboard RetinaNet (boxes-best-v4.ckpt), which was trained at 448 -> 800.
Next: mt_df_imgsize_sweep_54032705.{out,err}; existing_models/deepforest/outputs_image_size/within-distribution_finetuned/summary.csv; compare with release weights in notes/image_size_sensitivity.md.

## 54032706 — 2026-12-03 15:27 — existing_models/slurm/image_size_sweep_deepforest.sbatch (SPLIT=out-of-distribution PER_SOURCE=100 ARM=finetuned; CPU, hpg-milan)
Session: milliontrees-15
Why: TreeBoxes loader image_size sensitivity (256/448/640/800/1024 x model min_size 800 vs matched) on the fine-tuned v0.25 leaderboard RetinaNet (boxes-best-v4.ckpt), which was trained at 448 -> 800.
Next: mt_df_imgsize_sweep_54032706.{out,err}; existing_models/deepforest/outputs_image_size/out-of-distribution_finetuned/summary.csv; compare with release weights in notes/image_size_sensitivity.md.

## RESULTS for 53929014, 54032704, 54032705, 54032706 — 2026-12-03 — image_size_sweep_deepforest.sbatch
Session: milliontrees-15 (53929014 was submitted by milliontrees-a5)
Result: all COMPLETED. TreeBoxes v0.25 test subsample, F1 at loader image_size 256/448/640/800/1024, model input 800:
  53929014 release WD 0.458/0.499/0.502/0.493/0.506; 54032704 release OOD 0.596/0.640/0.647/0.652/0.651
  54032705 fine-tuned WD 0.696/0.725/0.717/0.691/0.711; 54032706 fine-tuned OOD 0.769/0.766/0.744/0.676/0.713
Next: write-up in notes/image_size_sensitivity.md. Follow-up (patch-size tolerance on trees) is a proposal awaiting the user; nothing submitted.

## 54064515 — 2026-12-03 18:57 — experiments/runs/E015/train.sbatch (SMOKE=1, array 0, worktree .claude/worktrees/E015)
Session: deepforest-07
Why: [E015] two-batch smoke test of the DINOv3-web RetinaNet with scale jitter 0.5-2x, before the with/without jitter runs.
Next: mt_E015_train_54064515_0.{out,err}; if it ends cleanly submit the full array.

## 54064516 — 2026-12-03 18:57 — experiments/runs/E015/eval.sbatch (MAX_IMAGES=3, array 0, worktree .claude/worktrees/E015)
Session: deepforest-07
Why: [E015] smoke test of the patch-size sweep (400-1500 px) on the existing no-jitter checkpoint 53697151_0.
Next: mt_E015_eval_54064516_0.{out,err}; outputs in /blue/ewhite/b.weinstein/experiments/E015/smoke_eval.

## 54064515 / 54064516 — RESULT — E015 smoke tests
Session: deepforest-07
Result: both COMPLETED, exit 0. Full E015 training was not submitted: one seed is enough for now (user), and deepforest-models/trees/dinov3_treeboxes trains the seed-0 jitter arm.

## 54066518 — 2026-12-03 19:12 — experiments/runs/E015/eval.sbatch (array 0-1, no-jitter WD/OOD, worktree .claude/worktrees/E015)
Session: deepforest-07
Why: [E015] no-jitter half of the scale-jitter comparison: full TreeBoxes test accuracy plus predict_tile at patch 400-1500 px, on the 53697151 checkpoints.
Next: mt_E015_eval_54066518_{0,1}.{out,err}; when the jitter checkpoints exist, submit array 2-3 with JITTER_RUN=<run folder>, then run experiments/runs/E015/summarize.py.

## 54081745 — 2026-12-03 20:28 — experiments/runs/E015/eval.sbatch (array 2-3, jitter WD/OOD, afterok:54081283, worktree .claude/worktrees/E015)
Session: deepforest-07
Why: [E015] jitter half of the scale-jitter comparison, on the checkpoints of deepforest-models job 54081283 (jitter_0.5_2, seed 0); twin of 54066518. Cancelled automatically if training fails.
Next: mt_E015_eval_54081745_{2,3}.{out,err}; then experiments/runs/E015/summarize.py -> /blue/ewhite/b.weinstein/experiments/E015/eval/{benchmark,by_patch,smoothness}.csv.

## 54066518 / 54081745 — RESULT — E015 scale jitter vs no jitter, TreeBoxes v0.25
Session: deepforest-07
Result: all 4 tasks COMPLETED, exit 0. No jitter -> jitter, one seed:
- Benchmark (full test split, score 0.10): F1 WD 0.737 -> 0.722, OOD 0.823 -> 0.798; AP40 WD 0.529 -> 0.504, OOD 0.565 -> 0.540.
- predict_tile F1 at patch 400 / 600 / 800 / 1000 / 1200 / 1500, validation-chosen thresholds:
  WD (303 crops) 0.523 0.662 0.724 0.750 0.738 0.746 -> 0.650 0.710 0.748 0.735 0.726 0.719
  OOD (200 crops, Radogoshi only) 0.752 0.874 0.910 0.911 0.890 0.812 -> 0.848 0.901 0.902 0.897 0.878 0.789
- F1 spread (1 - worst / best): WD 0.302 -> 0.130, OOD 0.174 -> 0.125. Count CV: WD 0.413 -> 0.273, OOD 0.563 -> 0.299.
- The validation-chosen threshold (0.10) is low for WD test; at 0.20 for both arms the WD spread is 0.281 -> 0.138.
Next: user decides whether the release model uses jitter. Tables: /blue/ewhite/b.weinstein/experiments/E015/eval/{benchmark,by_patch,smoothness}.csv.

## 54175316 — 2026-12-04 11:45 — training/slurm/train_boxes_dinov3web_simplefpn.sbatch (SMOKE=1, --array=0,2: sgd WD, adamw WD)
Session: milliontrees-77
Why: smoke test of Josh's dinov3-simplefpn DeepForest branch (@ e7aba1e, .venv-dinov3-simplefpn) through train.py, including the new AdamW / --backbone-lr options.
Next: mt_train_boxes_dinov3simplefpn_54175316_{0,2}.{out,err}: "deepforest commit OK", "Verified DINOv3 init", three or four "Param group" lines on task 2, final eval; gates 54175317.

## 54175317 — 2026-12-04 11:45 — training/slurm/train_boxes_dinov3web_simplefpn.sbatch (--array=0-3: sgd WD, sgd OOD, adamw WD, adamw OOD; afterok:54175316)
Session: milliontrees-77
Why: does the LayerNorm ViTDet pyramid (dinov3-simplefpn) beat the old-pyramid DINOv3-web run 53697151 (F1 0.737 WD / 0.823 OOD)? sgd arm = same recipe, code only; adamw arm = Josh's AdamW 1e-4 / encoder 1e-5.
Next: training/boxes/outputs/dinov3web_simplefpn_{sgd,adamw}/<split>/results_<split>.txt vs outputs/dinov3web; one seed, F1 gaps under 0.01-0.02 are ties; then choose the leaderboard row in scripts/make_benchmark_table.py.

## 54175316 — RESULT — dinov3-simplefpn smoke
Session: milliontrees-77
Result: PASS, both tasks COMPLETED exit 0. Commit e7aba1e asserted, encoder init verified, AdamW groups correct (encoder 1e-5, pyramid + heads 1e-4), checkpoint reload + eval OK (scores 0.0 after 2 batches, expected). 54175317 released.

## 54181546 — 2026-12-04 12:30 — existing_models/slurm/eval_canopygis_repro.sbatch (worktree pr-184; MAX_BATCHES=20, --array=0)
Session: milliontrees-ef
Why: smoke test of outside PR #184 (CanopyGIS v1.8.1 zero-shot TreePolygons) with offline SAM3 weights and audited commit 1209cf2.
Next: mt_eval_canopygis_repro_54181546_0.{out,err}: loads, finishes 20 tiles, prints s/tile; gates 54181547.

## 54181547 — 2026-12-04 12:30 — existing_models/slurm/eval_canopygis_repro.sbatch (worktree pr-184; --array=0-1 WD, OOD; afterok:54181546)
Session: milliontrees-ef
Why: reproduce PR #184's claimed v0.25 polygon rows (WD F1 0.604 / AP40 0.243 / AP60 0.156; OOD F1 0.744 / AP40 0.439 / AP60 0.350) before merging a leaderboard row.
Next: MillionTrees-worktrees/pr-184/existing_models/canopygis/outputs/<split>/results_polygons_<split>.txt vs the claims; then reply on PR #184.

## 54175317 — RESULT — dinov3-simplefpn vs old pyramid, DINOv3-web RetinaNet, TreeBoxes v0.25
Session: milliontrees-77
Result: all 4 tasks COMPLETED exit 0 (67-89 min). One seed, score 0.10, NMS 0.05. R / MAP / F1 / AP40 / AP60 / counting MAE:
- WD  old 53697151 0.700 / 0.778 / 0.737 / 0.522 / 0.410 / 10.28; sgd 0.699 / 0.779 / 0.737 / 0.524 / 0.415 / 10.63; adamw 0.716 / 0.773 / 0.743 / 0.551 / 0.439 / 10.55
- OOD old 53697151 0.754 / 0.905 / 0.823 / 0.563 / 0.434 / 9.78; sgd 0.742 / 0.902 / 0.814 / 0.556 / 0.427 / 10.42; adamw 0.762 / 0.915 / 0.832 / 0.566 / 0.430 / 10.29
- Best validation box_f1 (59 images): old 0.517 / 0.511, sgd 0.505 / 0.482, adamw 0.505 / 0.482 (WD / OOD). sgd-adamw match is a coincidence, curves checked on Comet.
Reading: new pyramid alone = no gain; adamw F1 +0.006 / +0.009 is inside the 0.01-0.02 tie band. AdamW on the OLD pyramid was not run, so the optimizer and pyramid are not fully separated.
Next: user decides whether the leaderboard row and deepforest-models/trees/dinov3_treeboxes move to e7aba1e; make_benchmark_table.py still points at outputs/dinov3web.

## LEADERBOARD — DINOv3 RetinaNet row moved to dinov3-simplefpn AdamW (54175317 tasks 2, 3)
Session: milliontrees-77
Result: user approved. make_benchmark_table.py points at outputs/dinov3web_simplefpn_adamw; docs/leaderboard.md regenerated, first published DINOv3 row: WD F1 0.743 / AP40 0.551, OOD F1 0.832 / AP40 0.566. Old run 53697151 kept on disk, superseded.
Next: deepforest-models/trees/dinov3_treeboxes still pins 8f411e70 with the SGD recipe; moving it needs a retrain (user decides).

## 54181547 — RESULT — CanopyGIS PR #184 repro
Session: milliontrees-ef
Result: OOD (_1) COMPLETED 9h35, REPRODUCES claim: recall 0.617, mask-aware P 0.934 (claim 0.936), F1 0.743 (claim 0.744), AP40 0.439, AP60 0.350 (exact); score 0.10, image 1024, AP at IoU 0.4/0.6, maxdet 1000; transformers 5.26, CanopyGIS 1209cf2. File: /blue/ewhite/b.weinstein/src/MillionTrees-worktrees/pr-184/existing_models/canopygis/outputs/out-of-distribution/results_polygons_out-of-distribution.txt. WD (_0) OUT_OF_MEMORY at 2h59 of 32G (OOD peak working set 23.1G); rerun as 54327576 at 64G.

## 54327576 — 2026-12-05 10:54 — existing_models/slurm/eval_canopygis_repro.sbatch (worktree pr-184; --array=0 WD, --mem 64G)
Session: milliontrees-ef
Why: rerun of OOM-killed 54181547_0 to check PR #184's WD claim (F1 0.604 / AP40 0.243 / AP60 0.156).
Next: .../pr-184/existing_models/canopygis/outputs/within-distribution/results_polygons_within-distribution.txt vs claim; then draft PR #184 reply for user review.

## 55114912 — 2026-12-10 13:33 — /blue/ewhite/b.weinstein/experiments/E014/df_main_check/eval_wd.sbatch
Session: boem-93
Why: DeepForest PR #1473 merged; confirm HF weecology/deepforest-tree-dinov3 PR #1 (sat493m), loaded with DeepForest main 612dc762, keeps the card's WD F1 0.775 / AP40 0.580 despite the new size_divisible=64 padding (32 run as control).
Next: /home/b.weinstein/logs/mt_dinov3_dfmain_check_55114912.out, two result blocks; then update the PR #1 model card with the numbers.

## 55115168 — 2026-12-10 13:36 — /blue/ewhite/b.weinstein/experiments/E014/df_main_check/eval_wd.sbatch
Session: boem-93
Why: rerun of 55114912 (failed at import, albumentations missing from the new venv); same check of PR #1 under DeepForest main.
Next: /home/b.weinstein/logs/mt_dinov3_dfmain_check_55115168.out, two result blocks.

## 55115168 — RESULT — HF deepforest-tree-dinov3 PR #1 under DeepForest main 612dc762
Session: boem-93
Result: COMPLETED exit 0 (47 min, L4). TreeBoxes v0.25 WD test, NMS 0.2, score 0.2, R / mask-aware P / F1 / AP40 / AP60: main (pads to 64) 0.742 / 0.799 / 0.769 / 0.574 / 0.448; old padding 32 control 0.749 / 0.802 / 0.775 / 0.581 / 0.456 (reproduces the card). 55114912 had failed at import. PR #1 updated (f78e237: new config.json, license, card; weights unchanged; main merged in), loads anonymously; NOT merged.
Next: user/Josh decide whether to merge PR #1 (replaces lvd1689m weights on HF main that conf/dinov3.yaml loads). Scripts: /blue/ewhite/b.weinstein/experiments/E014/df_main_check/.
