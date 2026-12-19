"""
Prepare Tong and Zhang 2026 (Urban-TreeSeg) urban crown polygons for MillionTrees.

Urban tree crowns hand-delineated on archived 15 cm aerial photography of a city in
New Brunswick, Canada (EPSG:2953). Zenodo record 19673602 (CC BY 4.0), unzipped under
``base_dir/raw``:

    training data/training_tiles_RGB/RGB_<n>.TIF     # 1350 x 512 px RGB tiles
    training data/training_tiles_mask/ref_<n>.TIF    # matching uint16 instance masks
    testining data/{Park,Residential} Area/RGB/*_RGB_testing.tif   # unknown areas zeroed
    testining data/{Park,Residential} Area/Reference/*_REF.tif     # instance masks

Masks are instance rasters: 0 = background, every crown has its own integer id, and the
ids are global (identical in the overlap of any two training tiles). The training tiles
were cut on a 50 % stride, so each pixel appears in ~4 tiles. To avoid shipping every
crown four times, the tiles are mosaicked back into one raster and re-cut into
non-overlapping ``patch_size`` crops; each crown id is polygonized per crop.

The two test scenes do not intersect the training area and keep the upstream split
(``existing_split="test"``); training crops get ``existing_split="train"``.

Output: ``base_dir/crops/*.png`` and ``base_dir/crops/annotations.csv``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely.wkt
from PIL import Image
from rasterio.features import shapes
from rasterio.merge import merge
from shapely.geometry import shape

SOURCE_NAME = "Tong and Zhang 2026"
BASE_DIR = Path("/orange/ewhite/DeepForest/Urban_TreeSeg")
PATCH_SIZE = 1000
# Crown pieces smaller than this (px^2) after cropping are slivers, not targets.
MIN_PIXEL_AREA = 16.0
# Skip crops that are mostly outside the imagery footprint (zero-filled).
MAX_NODATA_FRACTION = 0.5

TEST_SCENES = {
    "Park": ("Park Area/RGB/Park_RGB_testing.tif", "Park Area/Reference/Park_REF.tif"),
    "Residential": ("Residential Area/RGB/Residential_RGB_testing.tif",
                    "Residential Area/Reference/Residential_REF.tif"),
}


def crown_polygons(mask: np.ndarray) -> list:
    """Polygonize an instance mask in pixel coordinates; keep the largest piece per id."""
    pieces = {}
    for geom, crown_id in shapes(mask.astype(np.int32), mask=mask > 0):
        poly = shape(geom)
        if poly.area >= MIN_PIXEL_AREA and poly.area > pieces.get(crown_id, (0, None))[0]:
            pieces[crown_id] = (poly.area, poly)
    return [poly for _, poly in pieces.values()]


def tile_scene(rgb: np.ndarray, mask: np.ndarray, name: str, split: str,
               out_dir: Path) -> list[dict]:
    """Cut a (3, H, W) RGB array and its (H, W) instance mask into crops."""
    rows = []
    _, height, width = rgb.shape
    for row0 in range(0, height, PATCH_SIZE):
        for col0 in range(0, width, PATCH_SIZE):
            win = np.s_[row0:row0 + PATCH_SIZE, col0:col0 + PATCH_SIZE]
            crop_rgb, crop_mask = rgb[(slice(None), *win)], mask[win]
            if (crop_rgb.max(axis=0) == 0).mean() > MAX_NODATA_FRACTION:
                continue
            polys = crown_polygons(crop_mask)
            if not polys:
                continue
            image_path = out_dir / f"{name}_{col0}_{row0}.png"
            Image.fromarray(np.transpose(crop_rgb, (1, 2, 0))).save(image_path)
            rows += [{"image_path": str(image_path), "geometry": p.wkt, "label": "Tree",
                      "existing_split": split} for p in polys]
    return rows


def build_annotations(base_dir: Path = BASE_DIR) -> pd.DataFrame:
    raw = base_dir / "raw"
    out_dir = base_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dir = raw / "training data"
    rgb_files = sorted((train_dir / "training_tiles_RGB").glob("RGB_*.TIF"))
    mask_files = [train_dir / "training_tiles_mask" / f.name.replace("RGB_", "ref_")
                  for f in rgb_files]
    train_rgb, _ = merge([str(f) for f in rgb_files], nodata=0)
    train_mask, _ = merge([str(f) for f in mask_files], nodata=0)
    rows = tile_scene(train_rgb, train_mask[0], "train", "train", out_dir)

    for name, (rgb_rel, ref_rel) in TEST_SCENES.items():
        with rasterio.open(raw / "testining data" / rgb_rel) as src:
            rgb = src.read((1, 2, 3))
        with rasterio.open(raw / "testining data" / ref_rel) as src:
            mask = src.read(1)
        rows += tile_scene(rgb, mask, f"test_{name}", "test", out_dir)

    df = pd.DataFrame(rows)
    df["source"] = SOURCE_NAME
    df.to_csv(out_dir / "annotations.csv", index=False)
    print(df.groupby("existing_split").agg(images=("image_path", "nunique"),
                                           crowns=("geometry", "size")))
    write_overlay(out_dir / "annotations.csv", out_dir)
    return df


def write_overlay(csv_path: Path, out_dir: Path, max_samples: int = 4) -> None:
    """Draw crown polygons on a few crops (train and test) for visual QC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    picks = [p for _, g in df.groupby("existing_split")
             for p in g["image_path"].value_counts().index[:max_samples // 2]]
    for img_path in picks:
        sub = df[df["image_path"] == img_path]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(Image.open(img_path).convert("RGB"))
        for wkt in sub["geometry"]:
            ax.plot(*shapely.wkt.loads(wkt).exterior.xy, "c-", linewidth=1)
        ax.set_title(f"{Path(img_path).name}: {len(sub)} crowns")
        ax.axis("off")
        out = out_dir / f"overlay_{Path(img_path).stem}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Overlay saved: {out}")


if __name__ == "__main__":
    build_annotations()
