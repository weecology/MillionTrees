"""Small single-message figures for the MillionTrees blog: DeepForest before vs after fine-tuning.

Each figure makes one point and is sized to sit inline in a post (~6 x 3.6 in):

  df_small_headline.png        average F1, DeepForest today vs the two new checkpoints (both splits)
  df_small_gain.png            F1 gained per landscape (new DINOv3 minus DeepForest today)
  df_small_urban_f1.png        F1 on the urban landscapes
  df_small_urban_recall.png    share of urban trees found
  df_small_tile_<source>.png   one urban test tile, old vs new (median-gain tile, not cherry-picked)

Inputs are the same as make_blog_figures.py: the E007 summary/per-source CSVs and the
prediction dumps under /blue/ewhite/b.weinstein/experiments/E007.

Usage:
    python scripts/make_blog_deepforest_small.py [--out-dir docs/public/blog]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

from make_blog_figures import (DF_ARMS, save_both, GRID_C, LINE, PURPLE, TEAL, E007_EVAL, E007_NOTES, INK, LANDSCAPE, MUTED, ROOT,
                               SURFACE, VERSION, image_f1)

GRID = GRID_C
SHORT = {"deepforest_release": "DeepForest today", "retinanet_ft": "New: ResNet-50",
         "dinov3": "New: DINOv3"}
COLOR = {a: c for a, _, _, c in DF_ARMS}
ARMS = [a for a, _, _, _ in DF_ARMS]
ARM_DIR = {a: d for a, d, _, _ in DF_ARMS}

# Urban / built-environment landscapes among the supervised TreeBoxes test sources.
URBAN = {
    "Velasquez-Camacho et al. 2023": "City streets, Spain",
    "Zamboni et al. 2021": "City trees, Brazil",
    "Weecology_University_Florida": "University campus, Florida",
    "Dumortier et al. 2025": "Towns and farmland",
}
TILE_SOURCES = ["Velasquez-Camacho et al. 2023", "Zamboni et al. 2021",
                "Weecology_University_Florida"]


def style(ax, grid="x"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(colors=MUTED, length=0, labelsize=11)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def new_fig(title, subtitle, w=6.2, h=3.7):
    fig = plt.figure(figsize=(w, h), facecolor=SURFACE)
    fig.text(0.02, 0.95, title, fontsize=14, color=INK, va="top")
    fig.text(0.02, 0.885, subtitle, fontsize=11, color=MUTED, va="top")
    return fig


def legend(fig, ax, y=0.835, arms=ARMS):
    hs = [plt.Line2D([], [], marker="o", ls="", color=COLOR[a], markersize=7) for a in arms]
    fig.legend(hs, [SHORT[a] for a in arms], loc="upper left", bbox_to_anchor=(0.01, y), ncol=len(arms),
               frameon=False, fontsize=10.5, labelcolor=INK, columnspacing=1.2, handletextpad=0.3)


def load():
    per = pd.read_csv(f"{E007_NOTES}/E007_per_source.csv")
    summ = pd.read_csv(f"{E007_NOTES}/E007_summary.csv")
    return per[per.arm.isin(ARMS)], summ[summ.arm.isin(ARMS)]


def headline(per, summ, out):
    fig = new_fig("Fine-tuning on MillionTrees lifts average F1 from 0.50 to 0.77",
                  "Average F1 over all test sources (1.0 = every tree found, no false detections)")
    ax = fig.add_axes([0.1, 0.12, 0.86, 0.6])
    style(ax, "y")
    splits = [("within-distribution", "Same regions as training"),
              ("out-of-distribution", "Regions never seen in training")]
    w = 0.26
    for j, (a) in enumerate(ARMS):
        for i, (split, _) in enumerate(splits):
            v = summ[(summ.arm == a) & (summ.split == split)].f1.iloc[0]
            ax.bar(i + (j - 1) * w * 1.08, v, w, color=COLOR[a])
            ax.text(i + (j - 1) * w * 1.08, v + 0.015, f"{v:.2f}", ha="center", fontsize=11, color=INK)
    ax.set_xticks([0, 1], [s for _, s in splits], color=INK, fontsize=11.5)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.55, 1.55)
    legend(fig, ax)
    save_both(fig, out, dpi=200)
    plt.close(fig)


def gains(per, out):
    p = per[(per.split == "within-distribution") & per.source.isin(LANDSCAPE)]
    piv = p.pivot(index="source", columns="arm", values="f1")
    g = (piv["dinov3"] - piv["deepforest_release"]).sort_values()
    fig = new_fig("Biggest gains are away from DeepForest's original training data",
                  "F1 gained by the new DINOv3 model over DeepForest today, by landscape", h=4.4)
    ax = fig.add_axes([0.46, 0.1, 0.50, 0.72])
    style(ax)
    cols = [(TEAL if s in URBAN else "#cfc6e3") for s in g.index]
    ax.barh(range(len(g)), g.values, color=cols, height=0.7)
    ax.set_yticks(range(len(g)), [LANDSCAPE[s] for s in g.index], color=INK, fontsize=10.5)
    for i, v in enumerate(g.values):
        ax.text(v + 0.01, i, f"+{v:.2f}" if v >= 0 else f"{v:.2f}", va="center", fontsize=10, color=MUTED)
    ax.set_xlim(0, g.max() + 0.1)
    ax.set_xlabel("F1 gain (teal = urban landscapes)", color=MUTED, fontsize=11)
    save_both(fig, out, dpi=200)
    plt.close(fig)


def urban_metric(per, metric, title, subtitle, xlabel, out):
    p = per[(per.split == "within-distribution") & per.source.isin(URBAN)]
    piv = p.pivot(index="source", columns="arm", values=metric)[ARMS]
    piv = piv.sort_values("deepforest_release", ascending=False)
    fig = new_fig(title, subtitle, h=3.2)
    ax = fig.add_axes([0.32, 0.17, 0.64, 0.56])
    style(ax)
    y = np.arange(len(piv))
    ax.hlines(y, piv.min(axis=1), piv.max(axis=1), color=LINE, linewidth=2, zorder=1)
    off = {"deepforest_release": 0.0, "retinanet_ft": -0.13, "dinov3": 0.13}
    for a in ARMS:
        ax.scatter(piv[a], y + off[a], s=56, color=COLOR[a], zorder=3, edgecolors=SURFACE, linewidths=1.1)
    ax.set_yticks(y, [URBAN[s] for s in piv.index], color=INK, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=11)
    legend(fig, ax, y=0.83)
    save_both(fig, out, dpi=200)
    plt.close(fig)


def dump_images():
    from milliontrees.common.prediction_dump import load_predictions
    return {a: {i["filename_id"]: i for i in load_predictions(
        f"{E007_EVAL}/{ARM_DIR[a]}/preds_boxes.pkl")["images"]} for a in ARMS}


def tile(dumps, thr, source, out):
    """Median-F1-gain tile among test tiles of `source` with >= 10 marked trees."""
    show = ("deepforest_release", "dinov3")
    rows = []
    for fid, im in dumps["deepforest_release"].items():
        if im["source"] == source and len(im["true"]["geometry"]) >= 10:
            f = [image_f1(dumps[a][fid], thr[a]) for a in show]
            rows.append((f[1] - f[0], fid, f))
    rows.sort()
    gain, fid, f1s = rows[len(rows) // 2]
    im0 = dumps["deepforest_release"][fid]
    img = Image.open(f"{ROOT}/TreeBoxes_supervised_{VERSION}/images/{im0['filename']}").convert("RGB")
    fig = new_fig(URBAN[source], "Held-out test tile, median improvement for this landscape", w=6.2, h=3.7)
    for k, a in enumerate(show):
        ax = fig.add_axes([0.02 + k * 0.49, 0.03, 0.47, 0.74])
        ax.imshow(img)
        im = dumps[a][fid]
        keep = im["pred"]["scores"] >= thr[a]
        for x0, y0, x1, y1 in im["true"]["geometry"].reshape(-1, 4):
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white",
                                   linewidth=1.2, linestyle=(0, (2, 1.5))))
        for x0, y0, x1, y1 in im["pred"]["geometry"][keep].reshape(-1, 4):
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=COLOR[a], linewidth=1.9))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("DeepForest today" if k == 0 else "New DINOv3 model", fontsize=12, color=INK)
        ax.text(0.02, 0.02, f"{int(keep.sum())} detected / {len(im['true']['geometry'])} marked",
                transform=ax.transAxes, fontsize=10.5, color="white",
                bbox=dict(facecolor="black", alpha=0.6, pad=2, linewidth=0))
    save_both(fig, out, dpi=200)
    plt.close(fig)
    print(f"tile {source}: {im0['filename']} F1 {f1s[0]:.2f}->{f1s[1]:.2f} (n={len(rows)})")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", default="docs/public/blog")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    o = lambda n: os.path.join(args.out_dir, n)
    per, summ = load()
    headline(per, summ, o("df_small_headline.png"))
    gains(per, o("df_small_gain.png"))
    urban_metric(per, "f1", "F1 doubles on city streets, trees and towns",
                 "F1 on held-out urban test tiles; the campus gain is small (+0.04)", "F1 score (1.0 = perfect)", o("df_small_urban_f1.png"))
    urban_metric(per, "recall", "DeepForest today finds ~4 in 10 street trees; the new model ~8 in 10",
                 "Share of annotator-marked trees that were detected", "Share of trees found",
                 o("df_small_urban_recall.png"))
    thr = summ[summ.split == "within-distribution"].set_index("arm").threshold
    dumps = dump_images()
    for s in TILE_SOURCES:
        tile(dumps, thr, s, o(f"df_small_tile_{LANDSCAPE[s].split(',')[1].strip().lower().replace(' ', '_')}.png"))


if __name__ == "__main__":
    main()
