"""Evaluate a trained DeepForestBoxTrainer checkpoint on MillionTrees TreeBoxes."""

import argparse
import os

import sys
import torch
from deepforest import main as df_main
from training.boxes.train import _AdaptCollate, evaluate, collect_predictions
from milliontrees import get_dataset
from milliontrees.common.prediction_dump import (add_dump_args,
                                                  maybe_save_predictions)
from milliontrees.common.eval_sweep import (add_sweep_args, maybe_run_sweep,
                                            maybe_subsample)

# The checkpoint was saved when train.py ran as __main__, so pickle stored the
# batch adapter under __main__.  Inject it here so deserialization can resolve
# that reference. The class was renamed _AdaptCollate; alias the old name too so
# checkpoints saved before the rename still load.
sys.modules['__main__']._AdaptCollate = _AdaptCollate
sys.modules['__main__'].MillionTreesBatchAdapter = _AdaptCollate


def _load_model(checkpoint_path):
    """Load deepforest from checkpoint, remapping wrapper prefixes if needed.

    Older checkpoints were saved from a wrapper class that stored the deepforest
    model as self.df_model (keys: df_model.model.*) and kept a second reference
    as self.retinanet.  Strip df_model. and skip retinanet.* duplicates so the
    weights load cleanly into the stock deepforest class (self.model.*).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", {})
    needs_remap = any(k.startswith("df_model.") for k in state)
    if needs_remap:
        remapped = {}
        for k, v in state.items():
            if k.startswith("df_model."):
                remapped[k[len("df_model."):]] = v
            elif not k.startswith("retinanet."):
                remapped[k] = v
        model = df_main.deepforest()
        model.load_state_dict(remapped)
    else:
        # Build a fresh deepforest with devices=1 and load weights manually. Avoids
        # deepforest.load_from_checkpoint, which would re-read the saved config
        # (devices=2 from multi-GPU training) and crash on a single-GPU eval node.
        cfg = ckpt.get("hyper_parameters", {}).get("config", None)
        if cfg is not None and not isinstance(cfg, dict):
            from omegaconf import OmegaConf
            cfg = OmegaConf.to_container(cfg, resolve=True)
        if isinstance(cfg, dict) and cfg.get("architecture", "retinanet") != "retinanet":
            # The default-model fallback below is only valid for the ResNet RetinaNet;
            # any other architecture must rebuild from its own config or fail here.
            model = df_main.deepforest(config={**cfg, "devices": 1})
        elif isinstance(cfg, dict):
            try:
                cfg = {**cfg, "devices": 1}
                model = df_main.deepforest(config=cfg)
            except Exception:
                # Checkpoint config may have stale keys (e.g. warmup_epochs removed
                # from the schema); fall back to defaults and just load weights.
                model = df_main.deepforest()
        else:
            model = df_main.deepforest()
        model.load_state_dict(state)
    return model


def main():
    parser = argparse.ArgumentParser(description="Eval a trained TreeBoxes checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .ckpt file")
    parser.add_argument("--root-dir", type=str,
                        default=os.environ.get("MT_ROOT", "/orange/ewhite/web/public/MillionTrees"))
    parser.add_argument("--split-scheme", type=str, default="out-of-distribution",
                        choices=["within-distribution", "out-of-distribution", "crossgeometry"])
    # --eval-split comes from add_sweep_args() below; declaring it here too raises
    # argparse.ArgumentError on import.
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mini", action="store_true")
    parser.add_argument("--score-threshold", type=float, default=None,
                        help="Override the model's internal score_thresh "
                             "(standardized to 0.1 for the leaderboard).")
    parser.add_argument("--nms-thresh", type=float, default=None,
                        help="Override the RetinaNet NMS IoU threshold (DeepForest default 0.05).")
    parser.add_argument("--image-size", type=int, default=None,
                        help="Square size the loader resizes each image to (TreeBoxes default 448).")
    parser.add_argument("--model-min-size", type=int, default=None,
                        help="Override RetinaNet's internal shortest-edge resize "
                             "(torchvision default 800, max 1333).")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--viz-dir", type=str, default=None,
                        help="Directory for per-source prediction overlay PNGs "
                             "(default: <output-dir>/viz, else ./eval_viz; pass '' to disable)")
    add_sweep_args(parser)
    add_dump_args(parser)
    args = parser.parse_args()

    # Visualization on by default: 10 overlays per source (dataset.eval viz_n_per_source=10).
    if args.viz_dir is None:
        args.viz_dir = os.path.join(args.output_dir, "viz") if args.output_dir else "eval_viz"
    elif args.viz_dir == "":
        args.viz_dir = None

    print(f"Loading checkpoint: {args.checkpoint}")
    model = _load_model(args.checkpoint)
    if args.score_threshold is not None:
        model.config["score_thresh"] = args.score_threshold
        if getattr(model, "model", None) is not None:
            model.model.score_thresh = args.score_threshold
    if args.nms_thresh is not None:
        model.config["nms_thresh"] = args.nms_thresh
        model.model.nms_thresh = args.nms_thresh
    if args.model_min_size is not None:
        model.model.transform.min_size = (args.model_min_size,)
        model.model.transform.max_size = max(args.model_min_size,
                                             model.model.transform.max_size)
    print(f"Inference settings: score_thresh={model.model.score_thresh} "
          f"nms_thresh={model.model.nms_thresh} "
          f"detections_per_img={model.model.detections_per_img} "
          f"min_size={model.model.transform.min_size} max_size={model.model.transform.max_size}")
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    dataset = get_dataset(
        "TreeBoxes",
        root_dir=args.root_dir,
        mini=args.mini,
        split_scheme=args.split_scheme,
        complete_tiles_only=args.complete_tiles_only,
        **({"image_size": args.image_size} if args.image_size else {}),
    )
    eval_subset = maybe_subsample(dataset, dataset.get_subset(args.eval_split), args)

    # Threshold sweep: run inference once (model score_thresh driven low via
    # --score-threshold) and re-score the metrics across --sweep-thresholds.
    if getattr(args, "sweep", False):
        y_pred, y_true = collect_predictions(
            model, eval_subset, batch_size=args.batch_size)
        maybe_save_predictions(args, dataset, eval_subset, y_pred, y_true,
                               model="DeepForest-finetuned", task="TreeBoxes")
        maybe_run_sweep(args, dataset, eval_subset, y_pred, y_true,
                        model="DeepForest-finetuned", task="TreeBoxes")
        return

    if args.save_predictions:
        # Dump first so the same predictions can be re-scored offline (other IoUs,
        # tile subsets) without another inference pass.
        y_pred, y_true = collect_predictions(model, eval_subset, batch_size=args.batch_size)
        maybe_save_predictions(args, dataset, eval_subset, y_pred, y_true,
                               model="DeepForest-finetuned", task="TreeBoxes")
        results, results_str = dataset.eval(
            y_pred, y_true, eval_subset.metadata_array[:len(y_true)], viz_dir=args.viz_dir)
    else:
        results, results_str = evaluate(model, dataset, eval_subset, batch_size=args.batch_size,
                                        viz_dir=args.viz_dir)
    print(results_str)

    # Keep the canonical test results filename for backward compat; suffix any
    # non-test eval (e.g. validation) so it never clobbers leaderboard outputs.
    tag = args.split_scheme if args.eval_split == "test" else f"{args.split_scheme}_{args.eval_split}"
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, f"results_{tag}.txt")
        with open(out_path, "w") as f:
            f.write(results_str)
        print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
