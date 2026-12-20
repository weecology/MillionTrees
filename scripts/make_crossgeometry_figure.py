"""Cross-geometry figure: TreeFormer (trained on points) -> SAM2 -> crown polygons.

Optional (--concept): a concept diagram of the pipeline with numbered stages across the top.
Rows: one or more real crossgeometry test images shown at each numbered stage, from the
``.npz`` files written by ``existing_models/treeformer_sam2/capture_steps.py``.

Headline numbers are read from the v0.25 leaderboard run
(``existing_models/treeformer_sam2/outputs/crossgeometry_v025/results_polygons_crossgeometry.json``).

Usage:
    python scripts/make_crossgeometry_figure.py --steps-dir <npz dir> --examples <npz name> ...
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, SURFACE, LINE = "#1f1f1e", "#6b6a63", "#fcfcfb", "#d4d3cc"
GT_COLOR, PRED_COLOR, POINT_COLOR = "#7B2CBF", "#E8710A", "#00C8FF"   # repo overlay convention
STAGE_FILL = "#eef4fc"
DENSITY_CMAP = LinearSegmentedColormap.from_list("density", ["#0b1a2e", "#2a78d6", "#d6e6f8"])
RESULTS = ("existing_models/treeformer_sam2/outputs/crossgeometry_v025/"
           "results_polygons_crossgeometry.json")
SOURCE_LABEL = {
    "Lefebvre_et_al._2024": "Temperate forest, Quebec",
    "Troles_et_al._2024": "Mixed forest, Bamberg, Germany",
    "NEON_MultiTemporal": "Montane forest, California, USA",
    "Takeshige_et_al._2025": "Forest, Japan",
}

STAGES = [
    ("1", "Image", "a polygon test image\nfrom a source the model\nnever trained on"),
    ("2", "TreeFormer density", "predicts how much tree\ncenter is at each pixel"),
    ("3", "Tree centers", "peaks in the density map\n(score > 0.3)"),
    ("4", "SAM2 crowns, scored", "each center prompts SAM2;\nscored against hand-drawn\ncrowns at IoU 0.4"),
]


def match(pred, gt, iou=0.4):
    """Optimal one-to-one matching of masks at IoU >= iou.

    Returns (matched_pred_idx, matched_gt_idx, n_pred, n_gt).
    """
    from scipy.optimize import linear_sum_assignment

    if len(pred) == 0 or len(gt) == 0:
        return np.array([], int), np.array([], int), len(pred), len(gt)
    P = pred.reshape(len(pred), -1).astype(np.float32)
    G = gt.reshape(len(gt), -1).astype(np.float32)
    inter = (P @ G.T).astype(np.float64)
    union = pred.reshape(len(pred), -1).sum(1)[:, None] + gt.reshape(len(gt), -1).sum(1)[None, :] - inter
    m = inter / np.maximum(union, 1)
    r, c = linear_sum_assignment(-m)
    keep = m[r, c] >= iou
    return r[keep], c[keep], len(pred), len(gt)


def concept(ax, metrics):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")

    def box(x, y, w, h, title, body, num=None, fill=STAGE_FILL, edge="#9ec3ee"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=1.2))
        label = f"{num}  {title}" if num else title
        ax.text(x + w / 2, y + h - 2.2, label, ha="center", va="top", fontsize=10.5,
                color=INK, fontweight="bold")
        ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=8.5, color=MUTED,
                linespacing=1.35)

    def arrow(x0, y0, x1, y1, **kw):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                     color=kw.get("color", "#6b6a63"), linewidth=1.4,
                                     connectionstyle=kw.get("cs", "arc3")))

    # Training row: points only.
    box(1, 21, 22, 10, "Training data", "TreePoints sources only:\none dot per tree, no crowns",
        fill="#f4f3ef", edge=LINE)
    arrow(23.8, 26, 30.5, 26)
    box(31, 21, 20, 10, "TreeFormer", "point model, fine-tuned\non the points", fill="#f4f3ef",
        edge=LINE)
    ax.text(55, 26, "Train once, never sees a polygon", fontsize=9, color=MUTED, va="center",
            style="italic")

    # Inference row: numbered stages.
    w, gap, y = 17.2, 3.0, 2
    xs = [1 + k * (w + gap) for k in range(len(STAGES))]
    for k, (num, title, body) in enumerate(STAGES):
        box(xs[k], y, w, 13, title, body, num=num)
        if k:
            arrow(xs[k - 1] + w + 0.6, y + 6.5, xs[k] - 0.6, y + 6.5)
    arrow(41, 20.4, xs[1] + w / 2, y + 13.8, cs="arc3,rad=0.0", color="#9a9890")
    ax.text(42.2, 17.6, "trained model", fontsize=8, color=MUTED)

    ax.text(0, 33.2, "Cross-geometry: predicting crown polygons with a model trained only on points",
            fontsize=13, color=INK, va="bottom")
    if metrics:
        ax.text(100, 33.2, f"All crossgeometry test images (v0.25): recall {metrics['recall']:.2f}, "
                f"mask-aware precision {metrics['precision']:.2f}, F1 {metrics['f1']:.2f}, "
                f"AP40 {metrics['ap40']:.2f}", fontsize=8.5, color=MUTED, ha="right", va="bottom")


def outline(ax, masks, color, lw):
    for m in masks:
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def fill(ax, masks, color, alpha):
    for m in masks:
        if m.any():
            ax.contourf(m.astype(float), levels=[0.5, 1.5], colors=[color], alpha=alpha)


def load_row(path, step=2):
    """Load one capture at 1/step resolution (12 tiles x ~150 full-size masks won't fit in RAM)."""
    z = np.load(path, allow_pickle=True)
    return {"image": z["image"][::step, ::step], "density": z["density"],
            "points": z["points"] / step,
            "pred_masks": z["pred_masks"][:, ::step, ::step],
            "gt_masks": z["gt_masks"][:, ::step, ::step],
            "source": str(z["source"]), "filename": str(z["filename"])}


def example_row(axes, d, first):
    img = d["image"]
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    # 1 image
    axes[0].imshow(img)
    # 2 density
    axes[1].imshow(d["density"], cmap=DENSITY_CMAP, interpolation="bilinear")
    # 3 points
    axes[2].imshow(img)
    pts = d["points"]
    if len(pts):
        axes[2].scatter(pts[:, 0], pts[:, 1], s=16, color=POINT_COLOR, edgecolors="black",
                        linewidths=0.6, zorder=3)
    # 4 SAM2 crowns vs ground truth
    axes[3].imshow(img)
    pi, gi, n_pred, n_gt = match(d["pred_masks"], d["gt_masks"])
    tp = len(pi)
    # True-positive predictions get a fill; unmatched predictions and GT stay outline-only.
    fill(axes[3], d["pred_masks"][pi], PRED_COLOR, 0.5)
    outline(axes[3], d["gt_masks"], GT_COLOR, 1.6)
    outline(axes[3], d["pred_masks"], PRED_COLOR, 1.1)
    note = {
        2: f"{len(pts)} centers",
        3: f"{n_pred} crowns; found {tp} of {n_gt} hand-drawn",
    }
    for k, t in note.items():
        axes[k].text(0.02, 0.02, t, transform=axes[k].transAxes, fontsize=8, color="white",
                     va="bottom", bbox=dict(facecolor="black", alpha=0.6, pad=1.8, linewidth=0))
    if first:
        for k, (num, title, _) in enumerate(STAGES):
            axes[k].set_title(f"{num}  {title}", fontsize=10, color=INK)
    src = str(d["source"]).replace(" ", "_").replace("et_al_", "et_al._")
    axes[0].set_ylabel(SOURCE_LABEL.get(src, str(d["source"])), fontsize=9.5, color=INK,
                       labelpad=6)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps-dir", default="/blue/ewhite/b.weinstein/experiments/crossgeometry_figure/steps")
    p.add_argument("--examples", nargs="+", help="npz basenames (without .npz), one row each")
    p.add_argument("--out", default="docs/public/blog/crossgeometry_treeformer_sam2.png")
    p.add_argument("--concept", action="store_true",
                   help="draw the pipeline concept diagram across the top (off by default)")
    p.add_argument("--contact-sheet", action="store_true",
                   help="render every captured image as rows, to choose --examples")
    args = p.parse_args()

    r = json.load(open(RESULTS))["metrics"]
    rec = r["recall/mask_acc_avg"]
    prec = r["maskaware_precision/maskaware_mask_precision_avg"]
    metrics = {"recall": rec, "precision": prec, "f1": 2 * rec * prec / (rec + prec),
               "ap40": r["AP40/AP40_avg"]}

    files = sorted(glob.glob(os.path.join(args.steps_dir, "*.npz")))
    if not args.contact_sheet:
        files = [os.path.join(args.steps_dir, e + ".npz") for e in args.examples]
    rows = files

    n = len(rows)
    concept_h = 3.6 if (args.concept and not args.contact_sheet) else 0.3
    fig = plt.figure(figsize=(11.4, concept_h + 2.85 * n), facecolor=SURFACE)
    top_h = concept_h / (concept_h + 2.85 * n)
    if args.concept and not args.contact_sheet:
        cax = fig.add_axes([0.02, 1 - top_h + 0.01, 0.96, top_h - 0.03])
        concept(cax, metrics)
    gs = fig.add_gridspec(n, len(STAGES), left=0.06, right=0.99, top=1 - top_h - 0.035, bottom=0.065,
                          wspace=0.04, hspace=0.12)
    for i, f in enumerate(rows):
        d = load_row(f)
        example_row([fig.add_subplot(gs[i, k]) for k in range(len(STAGES))], d, first=(i == 0))
        if args.contact_sheet:
            print(i, os.path.basename(files[i]))
    fig.text(0.06, 0.008, "Purple: hand-drawn crowns. Orange: predicted crowns (filled = matched a hand-drawn crown at IoU 0.4). Cyan: TreeFormer "
             "tree centers.\nEach row is that source's median-crown-count test tile. Some sources label only some "
             "trees, so orange crowns with no purple match are not necessarily wrong.",
             fontsize=8.5, color=MUTED)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print("wrote", args.out)
    # Editable vector copy: text stays as text, outlines/fills as paths, photos embedded as rasters.
    svg = os.path.splitext(args.out)[0] + ".svg"
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        fig.savefig(svg, facecolor=SURFACE)
    print("wrote", svg)


if __name__ == "__main__":
    main()
