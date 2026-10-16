"""Single-source view of the leaderboard: every published model on one test source.

The leaderboard reports the unweighted macro-mean over test sources, which hides how a
model does on any one of them. This pulls the per-source lines for one source (default
``NEON MultiTemporal``) out of the same result files ``make_benchmark_table.RUNS`` publishes,
so the numbers cannot drift from the leaderboard, and draws three panels:

  A. recall vs mask-aware precision on the source, with F1 iso-lines
  B. recall on the source against the model's macro-mean over all test sources
  C. AP40 on the source against the macro-mean AP40 (boxes / polygons only)

Panel C is there to show AP is NOT readable on a sparsely annotated source: NEON
MultiTemporal labels ~17 field-linked crowns per 40 m plot (``complete=False``), so every
correct detection of an unlabelled neighbour is a false positive to AP. Recall is the
metric to rank on; mask-aware precision exempts unmatched predictions on tree pixels and
is close to vacuous under closed canopy.

Usage:
    python scripts/make_neon_multitemporal_figure.py
    python scripts/make_neon_multitemporal_figure.py --source "NEON_benchmark"
"""

import argparse
import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import make_benchmark_table as mbt

# Per-source metric name in the result file -> canonical name. Polygon files emit
# ``mask_acc`` twice: the first block is accuracy, the second is recall.
CANONICAL = {
    "detection_recall": "recall",
    "keypoint_acc": "recall",
    "maskaware_detection_precision": "precision",
    "maskaware_keypoint_precision": "precision",
    "maskaware_mask_precision": "precision",
    "AP40": "AP40",
    "AP60": "AP60",
}
SOURCE_LINE = re.compile(
    r"^\s*(?:source_id = (?P<a>.+?)|source:\d+\s+\[(?P<b>.+?)\])\s+\[n =\s*(?P<n>\d+)\].*?:"
    r"\s*(?P<metric>\w+) = (?P<value>[-\d.]+)\s*$")

GEOMETRY_COLOR = {"TreeBoxes": "#2a78d6", "TreePoints": "#eb6834", "TreePolygons": "#1baf7a"}
GEOMETRY_LABEL = {"TreeBoxes": "boxes", "TreePoints": "points", "TreePolygons": "polygons"}
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a63", "#e4e3dd", "#fcfcfb"


def parse_per_source(path):
    """Return {canonical metric: {source: value}} and {source: n images}."""
    out, counts, mask_acc_blocks = {}, {}, 0
    with open(path) as f:
        for line in f:
            if line.startswith("Average mask_acc:"):
                mask_acc_blocks += 1
            m = SOURCE_LINE.match(line)
            if not m:
                continue
            source = (m.group("a") or m.group("b")).strip()
            metric = m.group("metric")
            if metric == "mask_acc":
                metric = "recall" if mask_acc_blocks == 2 else None
            else:
                metric = CANONICAL.get(metric)
            if metric is None:
                continue
            out.setdefault(metric, {})[source] = float(m.group("value"))
            counts[source] = int(m.group("n"))
    return out, counts


def collect(source, splits):
    rows = []
    for split in splits:
        for run in mbt.RUNS:
            if split not in run["splits"]:
                continue
            path = os.path.join(mbt.ROOT, run["path"].format(split=split))
            if not os.path.exists(path):
                print(f"missing: {path}")
                continue
            metrics, counts = parse_per_source(path)
            if source not in counts:
                continue
            row = {
                "split": split,
                "task": run["task"],
                "model": run["model"],
                "finetuned": run["finetuned"],
                "n_images": counts[source],
            }
            share = counts[source] / sum(counts.values())
            row["image_share"] = share
            for name in ("recall", "precision", "AP40", "AP60"):
                per_source = metrics.get(name, {})
                row[name] = per_source.get(source)
                # Unweighted mean over test sources. The "Average" the eval writer prints
                # is not always this -- see the image_share column.
                row[f"macro_{name}"] = (float(np.mean(list(per_source.values())))
                                        if per_source else None)
            r, p = row["recall"], row["precision"]
            row["F1"] = 2 * r * p / (r + p) if r and p else None
            rows.append(row)
    return rows


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def marker_kwargs(row, size=90):
    color = GEOMETRY_COLOR[row["task"]]
    # Filled = fine-tuned on MillionTrees, hollow = pretrained / zero-shot.
    return dict(s=size, marker="o", linewidths=2, edgecolors=color, zorder=3,
                facecolors=color if row["finetuned"] else SURFACE)


def short(row):
    name = row["model"].replace(" (SelvaMask)", "").replace("CanopyRS DINO Swin-L", "CanopyRS DINO")
    if name == "SAM3":
        name += " " + GEOMETRY_LABEL[row["task"]]
    return name + (" [crossgeom]" if row["split"] == "crossgeometry" else "")


# Panel A label placement in offset points, (dx, dy, ha); tuned for the default source.
LABEL_OFFSETS = {
    "DeepForest (RetinaNet)": (-9, 12, "right"),
    "DeepForest (release weights)": (9, 12, "left"),
    "TreeFormer (release weights)": (-10, 5, "right"),
    "TreeFormer (count-loss fix)": None,  # overlaps the release-weights marker
    "CanopyRS DINO": (10, 0, "left"),
    "CanopyRS DINO + SAM3": (-10, 2, "right"),
    "SAM3 points": (0, -14, "center"),
    "SAM3 boxes": (-10, 0, "right"),
    "SAM3 polygons": (-10, 0, "right"),
}
LABEL_TEXT = {"TreeFormer (release weights)": "TreeFormer (release / count-loss fix)"}


def panel_pr(ax, rows, source):
    grid = np.linspace(0.01, 1, 200)
    for f1 in (0.2, 0.4, 0.6, 0.8, 0.9):
        r = grid[grid > f1 / 2 + 1e-3]
        p = f1 * r / (2 * r - f1)
        keep = p <= 1.02
        ax.plot(r[keep], p[keep], color=GRID, linewidth=1, zorder=1)
        if f1 / (2 - f1) > 0.56:
            ax.text(1.005, f1 / (2 - f1), f"F1 {f1}", color=MUTED, fontsize=7.5, ha="left",
                    va="center", clip_on=False)
    for row in rows:
        ax.scatter(row["recall"], row["precision"], **marker_kwargs(row))
    for row in rows:
        offset = LABEL_OFFSETS.get(short(row), (10, 0, "left"))
        if offset is None:
            continue
        dx, dy, ha = offset
        ax.annotate(LABEL_TEXT.get(short(row), short(row)),
                    (row["recall"], row["precision"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.5, color=INK, ha=ha, va="center")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.55, 1.02)
    ax.set_xlabel("Recall", color=MUTED, fontsize=10)
    ax.set_ylabel("Mask-aware precision", color=MUTED, fontsize=10)
    ax.set_title(f"A. Recall vs precision on {source}", loc="left", color=INK, fontsize=11,
                 fontweight="bold")


def panel_dumbbell(ax, rows, metric, title, xlabel):
    rows = [r for r in rows if r.get(metric) is not None]
    rows = sorted(rows, key=lambda r: r[metric])
    for i, row in enumerate(rows):
        macro = row[f"macro_{metric}"]
        ax.plot([macro, row[metric]], [i, i], color=GRID, linewidth=2, zorder=2)
        ax.scatter(macro, i, s=42, marker="D", facecolors=MUTED, edgecolors=SURFACE,
                   linewidths=1.5, zorder=3)
        ax.scatter(row[metric], i, **marker_kwargs(row, size=80))
        right = max(macro, row[metric])
        ax.text(right + 0.02, i, f"{row[metric]:.2f}", color=INK, fontsize=8.5, va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([short(r) for r in rows], color=INK, fontsize=8.5)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")


def render(rows, source, out_path):
    fig = plt.figure(figsize=(17, 6.4), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1], wspace=0.6)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axes:
        style(ax)
    panel_pr(axes[0], rows, source)
    panel_dumbbell(axes[1], rows, "recall", "B. Recall: this source vs all test sources",
                   "Recall")
    panel_dumbbell(axes[2], rows, "AP40", "C. AP40: this source vs all test sources", "AP40")

    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, markeredgewidth=2,
                          markerfacecolor=c, markeredgecolor=c, label=GEOMETRY_LABEL[t])
               for t, c in GEOMETRY_COLOR.items()]
    handles += [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markeredgewidth=2,
                   markerfacecolor=MUTED, markeredgecolor=MUTED, label="fine-tuned on MillionTrees"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markeredgewidth=2,
                   markerfacecolor=SURFACE, markeredgecolor=MUTED, label="pretrained / zero-shot"),
        plt.Line2D([], [], marker="D", linestyle="", markersize=6, markerfacecolor=MUTED,
                   markeredgecolor=SURFACE, label="unweighted mean over all test sources"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
    n = max(r["n_images"] for r in rows)
    fig.suptitle(f"{source}: leaderboard models on the out-of-distribution test split "
                 f"({mbt.DATA_VERSION}, n = {n} images)", x=0.06, ha="left", color=INK,
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.17)
    fig.savefig(out_path, dpi=180, facecolor=SURFACE)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", default="NEON MultiTemporal")
    parser.add_argument("--figure", default=None)
    parser.add_argument("--output", default=None, help="per-model CSV (default: notes/)")
    args = parser.parse_args()
    slug = re.sub(r"[^a-z0-9]+", "_", args.source.lower()).strip("_")
    figure = args.figure or os.path.join(mbt.ROOT, "docs", "public", f"{slug}_models.png")
    output = args.output or os.path.join(mbt.ROOT, "notes", f"{slug}_models.csv")

    rows = collect(args.source, ["out-of-distribution", "crossgeometry", "within-distribution"])
    if not rows:
        raise SystemExit(f"no result file reports source {args.source!r}")
    fields = ["split", "task", "model", "finetuned", "n_images", "image_share", "recall", "precision", "F1",
              "AP40", "AP60", "macro_recall", "macro_precision", "macro_AP40", "macro_AP60"]
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v)
                             for k, v in row.items()})
    print(f"wrote {output}")
    render([r for r in rows if r["split"] != "within-distribution"], args.source, figure)


if __name__ == "__main__":
    main()
