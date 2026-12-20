"""Figures for the MillionTrees release blog post (WRI Insights).

1. ``blog_diversity.png``    one row per annotation geometry (boxes, points, polygons), one
                              column per landscape, each chip a real MillionTrees image with its
                              annotations drawn.
2. ``blog_deepforest.png``   the released DeepForest model vs the MillionTrees fine-tuned
                              ResNet-50 checkpoint (DINOv3 left out: postdates the preprint), per landscape, plus the same
                              urban test tile under the old and new model.
3. ``blog_map.png``          where the supervised data comes from, one marker per source.

Inputs are the packaged v0.25 supervised releases and the E007 evaluation outputs
(``notes/experiments/E007`` in the E007 worktree and the prediction dumps under
``/blue/ewhite/b.weinstein/experiments/E007``).

Usage:
    python scripts/make_blog_figures.py --which diversity deepforest map
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle
from PIL import Image
from shapely import wkt

ROOT = "/orange/ewhite/web/public/MillionTrees"
VERSION = "v0.25"
INK, MUTED, SURFACE = "#211a33", "#5c5673", "#ffffff"   # deep purple ink, muted violet-grey, white
PURPLE, TEAL, DEEP_TEAL = "#6a3d9a", "#14a39a", "#0a5c63"
LINE, GRID_C = "#d9d4e6", "#ebe8f2"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
ANNOT = "#FFD23F"            # annotation colour on imagery (bright, reads on green and grey)
CHIP = 512

# (geometry, source, landscape label, place)
DIVERSITY = {
    "TreeBoxes": [
        ("SelvaBox", "Tropical rainforest", "Latin America"),
        ("Radogoshi et al. 2021", "Boreal forest", "Sweden"),
        ("Velasquez-Camacho et al. 2023", "City streets", "Spain"),
        ("Kaggle_Palm_Counting", "Palm plantation", ""),
        ("NEON_benchmark", "Juniper woodland", "Utah, USA"),
    ],
    "TreePoints": [
        ("Amirkolaee et al. 2023", "City", "London, UK"),
        ("Chen & Shang (2022)", "Mountain conifers", "Yosemite, USA"),
        ("Dubrovin et al. 2024", "Boreal forest", "Perm Krai, Russia"),
        ("OSBS megaplot 2025", "Longleaf pine savanna", "Florida, USA"),
        ("Ventura et al. 2022", "Suburbs", "California, USA"),
    ],
    "TreePolygons": [
        ("Ball et al. 2023", "Tropical rainforest", "French Guiana"),
        ("Justdiggit 2023", "Dryland restoration", "Tanzania"),
        ("Cloutier et al. 2023", "Temperate broadleaf", "Quebec, Canada"),
        ("Troles et al. 2024", "Mixed forest", "Bamberg, Germany"),
        ("Jansen et al. 2023", "Tropical savanna", "Northern Australia"),
    ],
}
ROW_LABEL = {"TreeBoxes": "Boxes", "TreePoints": "Points", "TreePolygons": "Polygons"}


def save_both(fig, out, dpi=160):
    """Save PNG plus an editable SVG (text kept as text, so it can be restyled in Inkscape/Illustrator)."""
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    with plt.rc_context({"svg.fonttype": "none",
                         "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"]}):
        fig.savefig(os.path.splitext(out)[0] + ".svg", facecolor=SURFACE)


def load_geometry(geometry):
    df = pd.read_csv(f"{ROOT}/{geometry}_supervised_{VERSION}/within-distribution.csv",
                     usecols=["filename", "geometry", "source"])
    return df


def pick_image(df, source, rank=0.5):
    """Image at the given quantile of annotation count within a source (deterministic)."""
    counts = df[df.source == source].groupby("filename").size().sort_values(kind="stable")
    counts = counts[counts >= 5] if (counts >= 5).any() else counts
    return counts.index[min(int(len(counts) * rank), len(counts) - 1)]


def square_chip(path):
    """Centre-crop to a square and resize; returns the chip and the transform for coordinates."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    x0, y0 = (w - s) // 2, (h - s) // 2
    chip = img.crop((x0, y0, x0 + s, y0 + s)).resize((CHIP, CHIP))
    scale = CHIP / s
    return chip, (x0, y0, scale)


def draw_annotations(ax, geoms, kind, tf):
    x0, y0, k = tf
    for g in geoms:
        if kind == "TreePoints":
            ax.scatter((g.x - x0) * k, (g.y - y0) * k, s=14, color=ANNOT,
                       edgecolors="black", linewidths=0.5, zorder=3)
        elif kind == "TreeBoxes":
            a, b, c, d = g.bounds
            ax.add_patch(Rectangle(((a - x0) * k, (b - y0) * k), (c - a) * k, (d - b) * k,
                                   fill=False, edgecolor=ANNOT, linewidth=1.1))
        else:
            polys = getattr(g, "geoms", [g])
            for p in polys:
                xy = (np.asarray(p.exterior.coords) - [x0, y0]) * k
                ax.add_patch(MplPolygon(xy, closed=True, facecolor=ANNOT + "1A",
                                        edgecolor=ANNOT, linewidth=1.0))


def diversity(out, ranks):
    cols = max(len(v) for v in DIVERSITY.values())
    fig, axes = plt.subplots(3, cols, figsize=(2.9 * cols, 3.25 * 3), facecolor=SURFACE)
    for r, (geometry, entries) in enumerate(DIVERSITY.items()):
        df = load_geometry(geometry)
        for c, (source, label, place) in enumerate(entries):
            ax = axes[r, c]
            fname = pick_image(df, source, ranks.get(source, 0.5))
            chip, tf = square_chip(f"{ROOT}/{geometry}_supervised_{VERSION}/images/{fname}")
            ax.imshow(chip)
            geoms = [wkt.loads(g) for g in df[df.filename == fname].geometry]
            draw_annotations(ax, geoms, geometry, tf)
            ax.set_xlim(0, CHIP)
            ax.set_ylim(CHIP, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(label + (f"\n{place}" if place else "\n "), fontsize=9.5, color=INK,
                         linespacing=1.3)
            if c == 0:
                ax.set_ylabel(ROW_LABEL[geometry], fontsize=13, color=INK, labelpad=8)
            print(f"{geometry:13s} {source:32s} {fname}")
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


# --- Figure 2: DeepForest before / after ---------------------------------------------------

E007_NOTES = "/blue/ewhite/b.weinstein/src/MillionTrees/.claude/worktrees/E007/notes/experiments/E007"
E007_EVAL = "/blue/ewhite/b.weinstein/experiments/E007/eval/within-distribution"
# (arm, eval dir, legend label, colour). Grey marks the old model so "before" reads first.
DF_ARMS = [
    ("deepforest_release", "deepforest_release", "DeepForest today (NEON-trained)", PURPLE),
    ("retinanet_ft", "retinanet_ft_nms0.2", "New: ResNet-50 trained on MillionTrees", TEAL),
    ("dinov3", "dinov3_nms0.2", "New: DINOv3 trained on MillionTrees", DEEP_TEAL),
]
LANDSCAPE = {
    "NEON_benchmark": "US forests, airborne (original training data)",
    "Radogoshi et al. 2021": "Boreal forest, Sweden",
    "Puliti and Astrup 2022": "Conifer forest, Norway",
    "SelvaBox": "Tropical rainforest, drone",
    "Reiersen et al. 2022": "Agroforestry, Ecuador",
    "Kaggle_Palm_Counting": "Palm plantation",
    "Weecology_University_Florida": "University campus, Florida",
    "Velasquez-Camacho et al. 2023": "City streets, Spain",
    "Zamboni et al. 2021": "City trees, Brazil",
    "Dumortier et al. 2025": "Towns and farmland",
    "OAM-TCD": "Global aerial imagery mix",
    "World Resources Institute": "60 cm NAIP imagery, USA",
}
EXAMPLE_SOURCE = "Kwon et al. 2023"   # South Korea; 3 held-out tiles, median-gain one is shown


def image_f1(im, threshold, iou=0.4):
    """Plain per-image F1 at IoU 0.4 (Hungarian matching); used only to pick a tile."""
    import torch
    from scipy.optimize import linear_sum_assignment
    from torchvision.ops import box_iou

    gt = torch.as_tensor(im["true"]["geometry"]).reshape(-1, 4).float()
    keep = im["pred"]["scores"] >= threshold
    pr = torch.as_tensor(im["pred"]["geometry"][keep]).reshape(-1, 4).float()
    if len(gt) == 0 or len(pr) == 0:
        return 0.0
    m = box_iou(pr, gt).numpy()
    r, c = linear_sum_assignment(-m)
    tp = int((m[r, c] >= iou).sum())
    return 2 * tp / (len(pr) + len(gt))


def deepforest(out):
    from milliontrees.common.prediction_dump import load_predictions

    per = pd.read_csv(f"{E007_NOTES}/E007_per_source.csv").query("split == 'within-distribution'")
    summary = pd.read_csv(f"{E007_NOTES}/E007_summary.csv").query("split == 'within-distribution'")
    # DINOv3 postdates the preprint, so this figure shows only DeepForest today vs the ResNet-50 model.
    arm_defs = [d for d in DF_ARMS if d[0] != "dinov3"]
    arms = [a for a, _, _, _ in arm_defs]
    piv = per[per.source.isin(LANDSCAPE)].pivot(index="source", columns="arm", values="f1")[arms]
    piv = piv.sort_values("deepforest_release", ascending=False)

    fig = plt.figure(figsize=(12.5, 9), facecolor=SURFACE)
    ax = fig.add_axes([0.27, 0.075, 0.35, 0.735])
    ax.set_facecolor(SURFACE)
    y = np.arange(len(piv))
    ax.hlines(y, piv.min(axis=1), piv.max(axis=1), color=LINE, linewidth=2, zorder=1)
    offsets = {"deepforest_release": -0.1, "retinanet_ft": 0.1}
    for arm, _, label, color in arm_defs:
        ax.scatter(piv[arm], y + offsets[arm], s=64, color=color, label=label, zorder=3,
                   edgecolors=SURFACE, linewidths=1.2)
    ax.set_yticks(y, [LANDSCAPE[s] for s in piv.index], color=INK, fontsize=11.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score: 1.0 = every tree found with no false detections",
                  color=MUTED, fontsize=11)
    ax.grid(axis="x", color=GRID_C, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(colors=MUTED, length=0, labelsize=12)
    macro = summary.set_index("arm").f1
    fig.text(0.015, 0.955, "Tree detection on held-out MillionTrees test images, by landscape",
             fontsize=14, color=INK)
    fig.text(0.015, 0.915, f"Average F1 across all 18 sources: {macro['deepforest_release']:.2f} "
             f"for DeepForest today and {macro['retinanet_ft']:.2f} for the new model "
             f"trained on MillionTrees", fontsize=11.5, color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.885),
               ncol=2, frameon=False, fontsize=11, labelcolor=INK, columnspacing=1.4)

    # Urban tile: among city-street test tiles with >= 10 trees, the one whose F1 gain from
    # the old to the new model is the median gain, so it shows the typical change.
    thresholds = summary.set_index("arm").threshold
    show = tuple(d for d in DF_ARMS if d[0] in ("deepforest_release", "retinanet_ft"))
    dumps = {a: {i["filename_id"]: i for i in load_predictions(f"{E007_EVAL}/{d}/preds_boxes.pkl")["images"]}
             for a, d, _, _ in show}
    gains = []
    for fid, im in dumps["deepforest_release"].items():
        if im["source"] == EXAMPLE_SOURCE and len(im["true"]["geometry"]) >= 10:
            f = [image_f1(dumps[a][fid], thresholds[a]) for a, _, _, _ in show]
            gains.append((f[1] - f[0], fid, f))
    gains.sort()
    gain, fid, f1s = gains[len(gains) // 2]
    im0 = dumps["deepforest_release"][fid]
    img = Image.open(f"{ROOT}/TreeBoxes_supervised_{VERSION}/images/{im0['filename']}").convert("RGB")
    # Dumped boxes are in the 448 px space the loader resizes tiles to (CSV boxes are native px).
    img = img.resize((448, 448))
    for k, (arm, _, label, color) in enumerate(show):
        tw = 0.265  # stacked top/bottom: DeepForest today above, new model below
        a = fig.add_axes([0.68, (0.572, 0.16)[k], tw, tw * 12.5 / 9])
        a.imshow(img)
        im = dumps[arm][fid]
        keep = im["pred"]["scores"] >= thresholds[arm]
        for x0, y0, x1, y1 in im["true"]["geometry"].reshape(-1, 4):
            a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                  fill=False, edgecolor="white", linewidth=1.3, linestyle=(0, (2, 1.5))))
        for x0, y0, x1, y1 in im["pred"]["geometry"][keep].reshape(-1, 4):
            a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                  fill=False, edgecolor=color, linewidth=1.6))
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title("DeepForest today" if k == 0 else "New model", fontsize=12, color=INK)
        a.text(0.02, 0.02, f"{int(keep.sum())} detected / {len(im['true']['geometry'])} trees",
               transform=a.transAxes, fontsize=10.5, color="white",
               bbox=dict(facecolor="black", alpha=0.6, pad=2, linewidth=0))
    fig.text(0.68, 0.118, "One held-out tile (Kwon et al. 2023, South Korea), the\n"
             "median-improvement tile of the three in the test split.\n"
             "Dashed white: trees marked by annotators. Coloured: detections.",
             fontsize=10.5, color=MUTED, va="top", linespacing=1.4)
    save_both(fig, out)
    plt.close(fig)
    print(f"urban tile: {im0['filename']}  F1 old/new {f1s[0]:.2f}/{f1s[1]:.2f}  n={len(gains)}")


# --- Figure 3: where the data comes from ---------------------------------------------------

# Countries with imagery for each supervised source (docs/datasets.md "Location" lines).
# None = global compilation or no reported location; listed under the map instead.
SOURCE_COUNTRIES = {
    "Alejandro_Miranda": ["Chile"], "Allen et al. 2025": ["Finland", "Spain"],
    "Amirkolaee et al. 2023": ["United Kingdom"], "Araujo et al. 2020": ["Brazil"],
    "Ball et al. 2023": ["Malaysia", "French Guiana"], "Bohlman et al. 2008": ["Panama"],
    "Chen & Shang (2022)": ["United States of America"], "Cloutier et al. 2023": ["Canada"],
    "Dubrovin et al. 2024": ["Russia"], "Dumortier et al. 2025": None,
    "Firoze et al. 2023": ["United States of America"], "Frey et al. 2026": ["Germany"],
    "Hickman 2021": ["Malaysia"], "Jansen et al. 2023": ["Australia"],
    "Justdiggit 2023": ["Tanzania"], "Kaggle_Palm_Counting": None,
    "Kattenborn et al. 2023": ["New Zealand"], "Khan et al. 2026": ["Germany"],
    "Kwon et al. 2023": ["South Korea"], "Lefebvre et al. 2024": ["Canada"],
    "Li et al. 2023": ["Denmark"], "Lucas et al. 2024": ["Germany"],
    "NEON MultiTemporal": ["United States of America"],
    "NEON combined crowns": ["United States of America"],
    "NEON_benchmark": ["United States of America"], "NEON_points": ["United States of America"],
    "OAM-TCD": None, "OFO field 2025": ["United States of America"],
    "OSBS megaplot 2025": ["United States of America"], "Puliti and Astrup 2022": ["Norway"],
    "Radogoshi et al. 2021": ["Sweden"], "Reiersen et al. 2022": ["Ecuador"],
    "Schütte et al. 2025": ["Germany"], "SelvaBox": ["Brazil", "Ecuador", "Panama"],
    "SelvaMask": ["Brazil", "Ecuador", "Panama"], "Sun et al. 2022": None,
    "Takeshige et al. 2025": ["Japan"], "Troles et al. 2024": ["Germany"],
    "Vasquez et al. 2023": ["Panama"], "Vasquez et al. 2023 - training": ["Panama"],
    "Velasquez-Camacho et al. 2023": ["Spain"], "Ventura et al. 2022": ["United States of America"],
    "Wagner et al. 2023": ["Australia"], "Weecology_University_Florida": ["United States of America"],
    "World Resources Institute": ["United States of America"], "Zamboni et al. 2021": ["Brazil"],
    "Zuniga-Gonzalez et al. 2023": ["United Kingdom"], "Šrollerů et al. 2025": ["Czechia"],
}
SEQ = ["#d6e6f8", "#9ec3ee", "#5a9be3", "#2a78d6", "#1a4f94"]   # one-hue blue ramp, light->dark
BINS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 99, "10+")]


def data_map(out, countries_shp):
    import geopandas as gpd
    from shapely.geometry import box

    sources = set()
    for g in ("TreeBoxes", "TreePoints", "TreePolygons"):
        sources |= set(pd.read_csv(f"{ROOT}/{g}_supervised_{VERSION}/within-distribution.csv",
                                   usecols=["source"]).source.unique())
    sources = {x.replace(" - training", "") for x in sources}   # a split, not a separate dataset
    missing = sources - set(SOURCE_COUNTRIES)
    assert not missing, f"no location entry for {missing}"
    counts, unplaced = {}, []
    for s in sorted(sources):
        if SOURCE_COUNTRIES[s] is None:
            unplaced.append(s)
            continue
        for c in SOURCE_COUNTRIES[s]:
            counts[c] = counts.get(c, 0) + 1

    world = gpd.read_file(countries_shp)[["NAME", "geometry"]]
    world = world[world.NAME != "Antarctica"]
    france = world[world.NAME == "France"].geometry.iloc[0]
    guiana = gpd.GeoDataFrame({"NAME": ["French Guiana"]},
                              geometry=[france.intersection(box(-55, 1, -51, 6.5))], crs=world.crs)
    world = pd.concat([world, guiana], ignore_index=True)
    world["n"] = world.NAME.map(counts).fillna(0).astype(int)
    unmatched = set(counts) - set(world.NAME)
    assert not unmatched, f"country names not in Natural Earth: {unmatched}"
    world = world.to_crs("ESRI:54030")   # Robinson

    def colour(n):
        for (lo, hi, _), c in zip(BINS, SEQ):
            if lo <= n <= hi:
                return c
        return "#ecebe6"

    fig, ax = plt.subplots(figsize=(12, 6.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    world.plot(ax=ax, color=[colour(n) for n in world.n], edgecolor=SURFACE, linewidth=0.5)
    ax.set_axis_off()
    n_countries = int((world.n > 0).sum())
    fig.text(0.02, 0.95, f"MillionTrees hand-labelled data: {len(sources)} datasets, "
             f"imagery from {n_countries} countries", fontsize=13, color=INK)
    fig.text(0.02, 0.905, "Countries shaded by the number of datasets with imagery there.",
             fontsize=9.5, color=MUTED)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in SEQ]
    ax.legend(handles, [b[2] for b in BINS], title="datasets", loc="lower left", frameon=False,
              fontsize=9, title_fontsize=9, labelcolor=INK, bbox_to_anchor=(0.0, 0.05))
    fig.text(0.02, 0.03, "Not mapped: OAM-TCD (a global compilation of open aerial imagery) and "
             f"{len(unplaced) - 1} datasets with no reported location. "
             "The 6 million LiDAR-derived weak labels (NEON, USA) are not counted.",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.07)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print("countries:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))
    print("unplaced:", unplaced)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--which", nargs="+", default=["diversity", "deepforest", "map"])
    p.add_argument("--out-dir", default="docs/public/blog")
    p.add_argument("--countries", help="Natural Earth 1:110m admin-0 countries shapefile "
                   "(https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip)")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if "diversity" in args.which:
        diversity(os.path.join(args.out_dir, "blog_diversity.png"),
                  ranks={"Justdiggit 2023": 0.85})
    if "deepforest" in args.which:
        deepforest(os.path.join(args.out_dir, "blog_deepforest.png"))
    if "map" in args.which:
        data_map(os.path.join(args.out_dir, "blog_map.png"), args.countries)


if __name__ == "__main__":
    main()
