"""Score a DeepForest box model on TreeBoxes the way a DeepForest *user* runs it.

The leaderboard evals (existing_models/deepforest/eval_boxes.py, training/boxes/eval.py) call
``model.predict_step`` on loader tensors: every test crop is first squashed to 448x448 by the
TreeBoxes loader (A.Resize), then RetinaNet's own transform rescales it to 800 px. No DeepForest
user does that. They call one of:

  --mode image  ``model.predict_image(path=...)`` on the crop at native resolution
                (RetinaNet's internal transform still rescales the short side to 800 px)
  --mode tile   ``model.predict_tile(path=..., patch_size, patch_overlap)``: native-resolution
                400 px windows (each upscaled to 800 internally), merged with DeepForest's
                cross-window NMS. Crops no larger than one patch fall back to predict_image,
                which is what predict_tile on a single-window image amounts to.

Predictions are mapped back into the loader's 448 frame so they go through exactly the same
scoring as the leaderboard (``dataset.eval``: recall + mask-aware precision at IoU 0.4, AP40/AP60,
``--sweep`` threshold table, ``--save-predictions`` dump for make_report-style per-source scoring).
Only the inference pipeline differs.

Usage:
  python scripts/deepforest_user_eval.py --model weecology/deepforest-tree --mode tile \
      --split-scheme within-distribution --score-threshold 0.01 --sweep \
      --save-predictions out/preds_boxes.pkl --output-dir out
  python scripts/deepforest_user_eval.py --model /path/boxes-best.ckpt --mode image ...
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from PIL import Image

from milliontrees import get_dataset
from milliontrees.common.eval_sweep import add_sweep_args, maybe_run_sweep, maybe_subsample
from milliontrees.common.prediction_dump import add_dump_args, maybe_save_predictions


def load_model(spec, architecture=None):
    """HF repo id -> deepforest.load_model; *.ckpt -> training/boxes/eval.py's loader."""
    if spec.endswith(".ckpt"):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training", "boxes"))
        from eval import _load_model  # noqa: E402  (training/boxes/eval.py)
        return _load_model(spec)
    from deepforest import main as df_main
    m = df_main.deepforest(config_args={"architecture": architecture} if architecture else None)
    m.load_model(spec)
    return m


def set_thresholds(model, score, nms):
    for key, val, attr in (("score_thresh", score, "score_thresh"), ("nms_thresh", nms, "nms_thresh")):
        if val is not None:
            model.config[key] = val
            setattr(model.model, attr, val)


def empty_pred():
    return {"y": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "scores": torch.zeros((0,), dtype=torch.float32)}


def predict_native(model, path, mode, patch_size, patch_overlap, tile_iou):
    """Run the user-facing call; returns (DataFrame-or-None, width, height, call_used)."""
    with Image.open(path) as im:
        w, h = im.size
    if mode == "tile" and max(w, h) > patch_size:
        df = model.predict_tile(path=path, patch_size=patch_size, patch_overlap=patch_overlap,
                                iou_threshold=tile_iou)
        return df, w, h, "tile"
    df = model.predict_image(path=path)
    return df, w, h, "image"


def to_eval_frame(df, w, h, size):
    if df is None or len(df) == 0:
        return empty_pred()
    sx, sy = size / w, size / h
    xyxy = df[["xmin", "ymin", "xmax", "ymax"]].to_numpy(dtype="float32") * np.array(
        [sx, sy, sx, sy], dtype="float32")
    return {"y": torch.from_numpy(np.clip(xyxy, 0, size)),
            "labels": torch.zeros(len(df), dtype=torch.int64),
            "scores": torch.tensor(df["score"].to_numpy(dtype="float32"))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="weecology/deepforest-tree",
                   help="HF repo id or a TreeBoxes training checkpoint (.ckpt)")
    p.add_argument("--model-label", default=None, help="name written to the result files")
    p.add_argument("--architecture", default=None)
    p.add_argument("--mode", choices=["image", "tile"], required=True)
    p.add_argument("--patch-size", type=int, default=400, help="predict_tile window (DeepForest default 400)")
    p.add_argument("--patch-overlap", type=float, default=0.05, help="DeepForest default 0.05")
    p.add_argument("--tile-iou", type=float, default=0.15,
                   help="predict_tile cross-window NMS IoU (DeepForest default 0.15)")
    p.add_argument("--score-threshold", type=float, default=None,
                   help="model score_thresh; set low (0.01) and pick operating points from --sweep")
    p.add_argument("--nms-thresh", type=float, default=None, help="RetinaNet NMS IoU (default: model's own)")
    p.add_argument("--root-dir", default=os.environ.get("MT_ROOT", "/orange/ewhite/web/public/MillionTrees"))
    p.add_argument("--split-scheme", default="within-distribution",
                   choices=["within-distribution", "out-of-distribution", "crossgeometry"])
    p.add_argument("--output-dir", default=None)
    p.add_argument("--viz-dir", default=None, help="default <output-dir>/viz; '' disables")
    p.add_argument("--max-images", type=int, default=None, help="smoke-test cap")
    add_sweep_args(p)
    add_dump_args(p)
    args = p.parse_args()
    if args.viz_dir is None:
        args.viz_dir = os.path.join(args.output_dir, "viz") if args.output_dir else None
    elif args.viz_dir == "":
        args.viz_dir = None
    label = args.model_label or os.path.basename(args.model.rstrip("/"))
    label = f"{label}-{args.mode}"

    model = load_model(args.model, args.architecture)
    set_thresholds(model, args.score_threshold, args.nms_thresh)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    t = model.model.transform
    print(f"[{label}] score_thresh={model.model.score_thresh} nms_thresh={model.model.nms_thresh} "
          f"detections_per_img={model.model.detections_per_img} transform min_size={t.min_size} "
          f"max_size={t.max_size} patch_size={args.patch_size} overlap={args.patch_overlap}", flush=True)

    dataset = get_dataset("TreeBoxes", root_dir=args.root_dir, split_scheme=args.split_scheme,
                          complete_tiles_only=args.complete_tiles_only)
    subset = maybe_subsample(dataset, dataset.get_subset(args.eval_split), args)
    size = int(dataset.image_size)
    n = len(subset) if args.max_images is None else min(args.max_images, len(subset))

    warnings.filterwarnings("ignore")
    y_pred, y_true, calls, t0 = [], [], {"tile": 0, "image": 0}, time.time()
    for i in range(n):
        idx = int(subset.indices[i])
        path = os.path.join(str(dataset._data_dir), "images", dataset._input_array[idx])
        with torch.no_grad():
            df, w, h, used = predict_native(model, path, args.mode, args.patch_size,
                                            args.patch_overlap, args.tile_iou)
        calls[used] += 1
        y_pred.append(to_eval_frame(df, w, h, size))
        y_true.append(subset[i][2])
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n} images ({time.time() - t0:.0f}s) calls={calls}", flush=True)
    print(f"[{label}] {n} images in {time.time() - t0:.0f}s; calls={calls}", flush=True)

    meta = subset.metadata_array[:n]
    maybe_save_predictions(args, dataset, subset, y_pred, y_true, model=label, task="TreeBoxes")
    if maybe_run_sweep(args, dataset, subset, y_pred, y_true, model=label, task="TreeBoxes"):
        return
    results, results_str = dataset.eval(y_pred, y_true, meta, viz_dir=args.viz_dir)
    print(results_str)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, f"results_boxes_{args.split_scheme}.txt"), "w") as f:
            f.write(results_str)
        flat = {k: float(v) if hasattr(v, "item") else v for k, v in results.items()
                if isinstance(v, (int, float, torch.Tensor))}
        with open(os.path.join(args.output_dir, f"results_boxes_{args.split_scheme}.json"), "w") as f:
            json.dump({"model": label, "mode": args.mode, "calls": calls, **flat}, f, indent=2)


if __name__ == "__main__":
    main()
