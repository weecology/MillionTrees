"""How does the TreeBoxes loader's ``image_size`` change pretrained DeepForest F1 and scores?

The loader resizes every crop to ``image_size`` x ``image_size`` (default 448), then the
torchvision RetinaNet transform rescales that to ``min_size`` (default 800). This script runs
the leaderboard model once per arm on a fixed per-source subsample of the test split and
reports, per arm:

* the leaderboard metrics from ``dataset.eval`` (recall, mask-aware precision -> F1, AP40/AP60)
* confidence: preds/image and score quantiles, split into true / false positives
  (greedy one-to-one match at IoU 0.4, the leaderboard match IoU)
* per-source recall / plain precision, with each source's native crop size, so the
  effect can be read against how much each source is shrunk or enlarged

Two model-transform modes per ``image_size``:
  ``default`` -- min_size stays 800 (what the leaderboard does)
  ``matched`` -- min_size = image_size, i.e. the model sees the loader's pixels unresampled
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.ops import box_iou

from deepforest import main as df_main
from milliontrees import get_dataset
from milliontrees.common.data_loaders import get_eval_loader
from milliontrees.common.eval_sweep import subsample_per_source

from eval_boxes import predict_batch

MATCH_IOU = 0.4


def greedy_match(pred_boxes, pred_scores, gt_boxes):
    """Return a bool TP flag per prediction (score-ordered greedy, one GT per pred)."""
    tp = np.zeros(len(pred_boxes), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    iou = box_iou(pred_boxes, gt_boxes).numpy()
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for i in np.argsort(-pred_scores.numpy()):
        row = np.where(taken, -1.0, iou[i])
        j = int(row.argmax())
        if row[j] >= MATCH_IOU:
            tp[i] = True
            taken[j] = True
    return tp


def parse_averages(results_str):
    return {m.group(1).lower(): float(m.group(2))
            for m in re.finditer(r"Average ([\w ]+?):\s*([\d.]+)", results_str)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root-dir", default=os.environ.get("MT_ROOT",
                                                        "/orange/ewhite/web/public/MillionTrees"))
    p.add_argument("--split-scheme", default="within-distribution")
    p.add_argument("--checkpoint", default=None,
                   help="Fine-tuned .ckpt to sweep instead of the release weights "
                        "(needs the repo root on PYTHONPATH).")
    p.add_argument("--image-sizes", default="256,448,640,800,1024")
    p.add_argument("--modes", default="default,matched")
    p.add_argument("--per-source", type=int, default=30)
    p.add_argument("--score-threshold", type=float, default=0.1,
                   help="Model score_thresh; 0.1 matches the leaderboard sbatch.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.checkpoint:
        from training.boxes.eval import _load_model  # same loader as the leaderboard eval
        print(f"checkpoint: {args.checkpoint}", flush=True)
        model = _load_model(args.checkpoint)
    else:
        model = df_main.deepforest()
        model.load_model("weecology/deepforest-tree")
    model.config["score_thresh"] = args.score_threshold
    model.model.score_thresh = args.score_threshold
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")
    tf = model.model.transform
    default_min, default_max = tf.min_size, tf.max_size
    print(f"model transform default min_size={default_min} max_size={default_max} "
          f"nms={model.model.nms_thresh} score_thresh={model.model.score_thresh}", flush=True)

    dataset = get_dataset("TreeBoxes", root_dir=args.root_dir, split_scheme=args.split_scheme)
    print(f"version dir: {dataset._data_dir}", flush=True)
    names = dataset._source_id_to_code

    # Native crop sizes for the fixed subsample (same seed for every arm).
    base = subsample_per_source(dataset, "test", args.per_source)
    native = []
    for idx in base.indices:
        with Image.open(dataset._data_dir / "images" / dataset._input_array[idx]) as im:
            w, h = im.size
        native.append({"idx": int(idx), "native_w": w, "native_h": h})
    native = pd.DataFrame(native)
    print(f"subsample: {len(base.indices)} images; non-square: "
          f"{(native.native_w != native.native_h).sum()}", flush=True)

    summary, per_source_rows = [], []
    for mode in args.modes.split(","):
        for size in [int(s) for s in args.image_sizes.split(",")]:
            tag = f"{mode}-{size}"
            t0 = time.time()
            if mode == "matched":
                tf.min_size, tf.max_size = (size,), max(size, default_max)
            else:
                tf.min_size, tf.max_size = default_min, default_max
            dataset.image_size = size
            subset = subsample_per_source(dataset, "test", args.per_source)  # rebuilds transform
            assert np.array_equal(subset.indices, base.indices)
            loader = get_eval_loader("standard", subset, batch_size=args.batch_size,
                                     num_workers=args.num_workers)

            y_pred, y_true = [], []
            with torch.no_grad():
                for b, (meta, images, targets) in enumerate(loader):
                    if torch.cuda.is_available():
                        images = images.cuda()
                    y_pred.extend(predict_batch(images, model, meta, targets, dataset, b))
                    y_true.extend(targets)

            results, results_str = dataset.eval(y_pred, y_true, subset.metadata_array,
                                                viz_dir=None)
            with open(os.path.join(args.output_dir, f"results_{tag}.txt"), "w") as f:
                f.write(results_str)
            avg = parse_averages(results_str)

            # Confidence + simple per-source matching
            srcs = subset.metadata_array[:, dataset.metadata_fields.index("source_id")].numpy()
            rows = []
            for k, (yp, yt) in enumerate(zip(y_pred, y_true)):
                tp = greedy_match(yp["y"], yp["scores"], yt["y"].reshape(-1, 4))
                for s, t in zip(yp["scores"].numpy(), tp):
                    rows.append((k, int(srcs[k]), float(s), bool(t)))
            sc = pd.DataFrame(rows, columns=["img", "source_id", "score", "tp"])
            n_gt = np.array([len(yt["y"]) for yt in y_true])

            rec = avg.get("detection_recall", avg.get("recall"))
            prec = avg.get("maskaware_precision")
            f1 = 2 * rec * prec / (rec + prec) if rec and prec else float("nan")
            row = {
                "mode": mode, "image_size": size,
                "model_input": size if mode == "matched" else int(default_min[0]),
                "recall": rec, "maskaware_precision": prec, "F1": f1,
                "AP40": avg.get("ap40"), "AP60": avg.get("ap60"),
                "preds_per_img": len(sc) / len(y_true),
                "gt_per_img": n_gt.mean(),
                "simple_precision": sc.tp.mean(),
                "simple_recall": sc.tp.sum() / n_gt.sum(),
                "score_median": sc.score.median(),
                "score_p90": sc.score.quantile(0.9),
                "frac_ge_0.5": (sc.score >= 0.5).mean(),
                "tp_score_median": sc.score[sc.tp].median(),
                "fp_score_median": sc.score[~sc.tp].median(),
                "seconds": round(time.time() - t0),
            }
            summary.append(row)
            print(json.dumps(row), flush=True)

            gt_by_src = pd.Series(n_gt).groupby(srcs).sum()
            for sid, g in sc.groupby("source_id"):
                per_source_rows.append({
                    "mode": mode, "image_size": size, "source": names[sid],
                    "recall": g.tp.sum() / max(gt_by_src.get(sid, 0), 1),
                    "precision": g.tp.mean(), "score_median": g.score.median(),
                    "preds": len(g), "gt": int(gt_by_src.get(sid, 0)),
                })
            pd.DataFrame(summary).to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)
            pd.DataFrame(per_source_rows).to_csv(
                os.path.join(args.output_dir, "per_source.csv"), index=False)

    src_of = dict(zip(base.indices,
                      base.metadata_array[:, dataset.metadata_fields.index("source_id")].numpy()))
    native["source"] = [names[int(src_of[i])] for i in native.idx]
    native.groupby("source")[["native_w", "native_h"]].median().to_csv(
        os.path.join(args.output_dir, "native_sizes.csv"))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
