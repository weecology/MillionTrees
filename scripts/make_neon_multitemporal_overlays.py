"""Contact sheets of the eval overlays for one source: rows are plot-years, columns models.

Reuses the overlays every eval run already writes to ``<output-dir>/viz/<source>/`` (10 per
source, orange = prediction, purple = ground truth), so no model is re-run. One sheet per
geometry, saved to docs/public/. Column headers carry the source-level recall parsed from
the leaderboard result files (``make_neon_multitemporal_figure.collect``).

SAM3 writes its box, point and polygon overlays to the same ``viz`` folder, so only the
last task to run (polygons, at 224 px) survives; it appears on the polygon sheet only.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import make_benchmark_table as mbt
from make_neon_multitemporal_figure import INK, MUTED, SURFACE, collect

# (leaderboard model name, viz directory relative to the repo root)
SHEETS = {
    "TreeBoxes": [
        ("CanopyRS DINO Swin-L", "existing_models/canopyrs/outputs/out-of-distribution/viz_boxes"),
        ("DeepForest (release weights)", "existing_models/deepforest/outputs/out-of-distribution/viz"),
        ("DeepForest (RetinaNet)", "training/boxes/outputs/out-of-distribution/viz"),
    ],
    "TreePoints": [
        ("TreeFormer (release weights)",
         "existing_models/treeformer/outputs/out-of-distribution_896_isolated/viz"),
        ("TreeFormer (count-loss fix)", "training/points/outputs/out-of-distribution_896_countfix/viz"),
    ],
    "TreePolygons": [
        ("CanopyRS DINO + SAM3 (SelvaMask)",
         "existing_models/canopyrs/outputs/out-of-distribution/viz_polygons"),
        ("detectree2", "existing_models/detectree2/outputs/out-of-distribution/viz"),
        ("SAM3", "existing_models/sam3/outputs/out-of-distribution/viz"),
        ("TreeFormer + SAM2", "existing_models/treeformer_sam2/outputs/crossgeometry_v025/viz"),
        ("Mask R-CNN (Detectron2)", "training/polygons/outputs/detectron2/out-of-distribution/viz"),
    ],
}
# Two plots followed through their years, then one plot from each remaining site.
DEFAULT_IMAGES = ["HARV_002_2018", "HARV_002_2019", "HARV_002_2022", "BART_023_2018",
                  "BART_023_2019", "TEAK_001_2023", "MLBS_061_2023"]


def find_overlay(viz_dir, source_dir, stem):
    hits = [p for p in glob.glob(os.path.join(mbt.ROOT, viz_dir, source_dir, f"*{stem}*.png"))
            if "_thumb" not in p]
    return hits[0] if hits else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", default="NEON MultiTemporal")
    parser.add_argument("--images", nargs="+", default=DEFAULT_IMAGES)
    parser.add_argument("--out-dir", default=os.path.join(mbt.ROOT, "docs", "public"))
    args = parser.parse_args()
    source_dir = args.source.replace(" ", "_")
    recall = {(r["task"], r["model"]): r["recall"]
              for r in collect(args.source, ["out-of-distribution", "crossgeometry"])}

    for task, models in SHEETS.items():
        # Point markers are a few pixels wide; give those cells room to stay legible.
        cell = 6.0 if task == "TreePoints" else 3.0
        fig, axes = plt.subplots(len(args.images), len(models), squeeze=False, facecolor=SURFACE,
                                 figsize=(cell * len(models) + 0.9, cell * len(args.images) + 0.9))
        for j, (model, viz_dir) in enumerate(models):
            axes[0, j].set_title(f"{model}\nrecall {recall[(task, model)]:.2f}", fontsize=9,
                                 color=INK)
            for i, stem in enumerate(args.images):
                ax = axes[i, j]
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                path = find_overlay(viz_dir, source_dir, stem)
                if path is None:
                    ax.text(0.5, 0.5, "no overlay", ha="center", va="center", color=MUTED)
                else:
                    ax.imshow(Image.open(path).convert("RGB"))
                if j == 0:
                    site, plot, year = stem.split("_")
                    ax.set_ylabel(f"{site} {plot}\n{year}", fontsize=9, color=INK)
        fig.suptitle(f"{args.source} — {task} overlays, {mbt.DATA_VERSION}\n"
                     "orange = prediction, purple = ground truth", fontsize=11, color=INK,
                     x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.4, w_pad=0.4)
        out = os.path.join(args.out_dir, f"{source_dir.lower()}_overlays_{task.lower()}.png")
        fig.savefig(out, dpi=150, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
