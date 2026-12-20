"""Dev-set recall at a matched prediction budget, from ``--save-predictions`` dumps.

The experiment program (experiments/README.md) ranks box models on NEON MultiTemporal
recall. That source labels only ~17 field-linked crowns per plot, so precision and AP are
not readable and recall alone rewards over-prediction. This script puts models on a common
axis instead: for each dump it sweeps the score threshold and reports pooled recall against
the mean number of predictions per image, then interpolates recall at fixed budgets.

Recall is pooled over all ground-truth boxes (greedy 1:1 IoU matching, the same matcher the
leaderboard recall uses), at IoU 0.4 and 0.6.

Usage:
    python scripts/dev_recall_curve.py \
        --dump canopyrs=experiments/runs/E001/outputs/loader0_model0/preds_boxes.pkl \
        --dump retinanet=experiments/runs/E002/outputs/nms0_loader0_model0/preds_boxes.pkl \
        --out-csv notes/experiments/dev_recall_curve.csv
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

from milliontrees.common.metrics.matching import greedy_iou_match
from milliontrees.common.prediction_dump import load_predictions

THRESHOLDS = np.round(np.concatenate([[0.01, 0.02, 0.03], np.arange(0.05, 0.96, 0.05)]), 2)
BUDGETS = (20, 30, 40, 60)
IOUS = (0.4, 0.6)
# NEON MultiTemporal filenames: {SITE}_{PLOT}_{YEAR}_NEON_MultiTemporal.tif
SITE_YEAR = re.compile(r"^(?P<site>[A-Z]{4})_\d+_(?P<year>\d{4})")


def curve(images, source=None):
    """Rows of (threshold, preds_per_image, recall@IoU...) for one dump."""
    if source:
        images = [im for im in images if im["source"] == source]
    if not images:
        raise ValueError(f"no images for source {source!r}")
    rows = []
    for t in THRESHOLDS:
        n_gt, n_pred = 0, 0
        matched = {iou: 0 for iou in IOUS}
        for im in images:
            gt = torch.as_tensor(im["true"]["geometry"]).reshape(-1, 4)
            keep = im["pred"]["scores"] >= t
            pred = torch.as_tensor(im["pred"]["geometry"][keep]).reshape(-1, 4)
            n_gt += len(gt)
            n_pred += len(pred)
            if len(gt) and len(pred):
                iou_matrix = box_iou(gt, pred)
                for iou in IOUS:
                    matched[iou] += int((greedy_iou_match(iou_matrix, iou) >= 0).sum())
        row = {"threshold": t, "preds_per_image": n_pred / len(images), "n_images": len(images),
               "n_gt": n_gt}
        for iou in IOUS:
            row[f"recall{int(iou * 100)}"] = matched[iou] / n_gt if n_gt else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def recall_at_budget(df, budget, column):
    """Interpolate recall at ``budget`` predictions per image; NaN if never reached."""
    d = df.sort_values("preds_per_image")
    if budget > d.preds_per_image.max() or budget < d.preds_per_image.min():
        return float("nan")
    return float(np.interp(budget, d.preds_per_image, d[column]))


def by_group(images, threshold, key):
    """Pooled recall@0.4 per site or year at one score threshold."""
    out = {}
    for im in images:
        m = SITE_YEAR.match(os.path.basename(im["filename"]))
        if not m:
            continue
        gt = torch.as_tensor(im["true"]["geometry"]).reshape(-1, 4)
        pred = torch.as_tensor(im["pred"]["geometry"][im["pred"]["scores"] >= threshold]).reshape(-1, 4)
        hit = int((greedy_iou_match(box_iou(gt, pred), 0.4) >= 0).sum()) if len(gt) and len(pred) else 0
        g = out.setdefault(m[key], [0, 0])
        g[0] += hit
        g[1] += len(gt)
    return {k: v[0] / v[1] for k, v in sorted(out.items()) if v[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", action="append", required=True, metavar="NAME=PATH",
                        help="Label and path of a prediction dump; repeat per model.")
    parser.add_argument("--source", default="NEON MultiTemporal")
    parser.add_argument("--group-budget", type=float, default=30,
                        help="Predictions per image at which per-site / per-year recall is reported.")
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()

    curves, summary, groups = [], [], {}
    for spec in args.dump:
        name, path = spec.split("=", 1)
        images = [im for im in load_predictions(path)["images"] if im["source"] == args.source]
        df = curve(images)
        df.insert(0, "model", name)
        curves.append(df)
        row = {"model": name, "max_recall40": df.recall40.max(), "max_preds_per_image": df.preds_per_image.max()}
        for b in BUDGETS:
            row[f"R40@{b}"] = recall_at_budget(df, b, "recall40")
            row[f"R60@{b}"] = recall_at_budget(df, b, "recall60")
        summary.append(row)
        # Score threshold whose prediction count is closest to the group budget.
        t = df.iloc[(df.preds_per_image - args.group_budget).abs().argmin()].threshold
        groups[name] = {"site": by_group(images, t, "site"), "year": by_group(images, t, "year")}

    summary = pd.DataFrame(summary).set_index("model")
    print(f"Source: {args.source}. Pooled recall at N predictions per image "
          f"(R40 = IoU 0.4, R60 = IoU 0.6).")
    print(summary.round(3).to_string())
    for key in ("site", "year"):
        table = pd.DataFrame({name: g[key] for name, g in groups.items()})
        print(f"\nRecall@0.4 by {key} at ~{args.group_budget:g} predictions per image:")
        print(table.round(3).to_string())

    if args.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        pd.concat(curves).to_csv(args.out_csv, index=False)
        print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
