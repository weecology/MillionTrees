"""
Prepare Miti360 (Kiplimo et al. 2024) reforestation tree boxes for MillionTrees.

Drone RGB over a 770 ha reforested section of Kieni Forest, Kenya (EPSG:21037), flown
three times: phase_0 = 2023-03, phase_1 = 2024-08, phase_2 = 2025-02. Each phase ships
~100 m x 100 m GeoTIFF tiles (~4350 px, ~2.3 cm GSD) and one COCO JSON of tree-crown
boxes per annotated tile. Hugging Face ``DeKUT-DSAIL/miti360`` (CC BY 4.0).

``download`` pulls only tiles + annotations (the orthophotos are ~60 GB of the ~109 GB
total) using HTTP range reads on the per-phase zips. Phases 1 and 2 nest their tiles in an
inner ``Tiles.zip``, which is fetched whole and then only annotated tiles are extracted.

Processing:
  * phase_0 tiles are uint16 holding 0-255 values (cast to uint8); phases 1-2 are RGBA
    uint8 with alpha = 0 as nodata.
  * Upstream JSONs contain exact duplicate boxes; these are dropped.
  * Each tile is cut into 2 x 2 crops; boxes are clipped to the crop and kept if at least
    ``MIN_VISIBLE`` of their area remains. Crops that are mostly nodata are skipped.
  * The three phases revisit the same trees, so a random image split would leak trees
    between train and test. ``existing_split`` is assigned by ``BLOCK_M`` spatial blocks
    of the tile centre, so all dates of one location share a split (~20 % test).

Output: ``base_dir/crops/*.png`` and ``base_dir/crops/annotations.csv``.
"""

import json
import shutil
import zipfile
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import rasterio
from PIL import Image

SOURCE_NAME = "Kiplimo et al. 2024"
BASE_DIR = Path("/orange/ewhite/DeepForest/Miti360")
HF_URL = "https://huggingface.co/datasets/DeKUT-DSAIL/miti360/resolve/main/aerial/{}.zip"
PHASES = ["phase_0", "phase_1", "phase_2"]
MIN_VISIBLE = 0.4
MAX_NODATA_FRACTION = 0.5
BLOCK_M = 300.0


def download(raw: Path) -> None:
    """Fetch annotations and tiles (no orthophotos) for every phase."""
    for phase in PHASES:
        with fsspec.open(HF_URL.format(phase), "rb", block_size=2**24) as f:
            z = zipfile.ZipFile(f)
            names = set(z.namelist())
            for info in z.infolist():
                name = info.filename
                if info.is_dir() or "Orthophoto" in name:
                    continue
                # phase_0 ships loose tiles: keep only those with an annotation
                if name.startswith("Phase_0/Tiles/") and \
                        f"Phase_0/Annotations/{Path(name).stem}.json" not in names:
                    continue
                dest = raw / phase / name
                if dest.exists() and dest.stat().st_size == info.file_size:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 2**24)
    for phase in PHASES[1:]:
        with zipfile.ZipFile(raw / phase / "Annotations.zip") as z:
            z.extractall(raw / phase)
        stems = {p.stem for p in (raw / phase / "Annotations").glob("*.json")}
        with zipfile.ZipFile(raw / phase / "Tiles.zip") as z:
            z.extractall(raw / phase, [n for n in z.namelist() if Path(n).stem in stems])


def phase_dirs(raw: Path) -> list[Path]:
    return [raw / "phase_0" / "Phase_0", raw / "phase_1", raw / "phase_2"]


def read_tile(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Return (H, W, 3) uint8 RGB, (H, W) valid-pixel mask and tile centre (x, y)."""
    with rasterio.open(path) as src:
        data = src.read()
        centre = ((src.bounds.left + src.bounds.right) / 2,
                  (src.bounds.bottom + src.bounds.top) / 2)
    if data.shape[0] == 4:
        valid = data[3] > 0
    else:  # phase_0: uint16 with nodata = 256
        nodata = (data == 256).all(axis=0)
        valid = (data.max(axis=0) > 0) & ~nodata
        data[:, nodata] = 0
        assert data.max() <= 255, f"{path}: uint16 values above 255"
    return np.transpose(data[:3], (1, 2, 0)).astype(np.uint8), valid, centre


def load_boxes(json_path: Path, shape: tuple[int, int]) -> pd.DataFrame:
    coco = json.loads(json_path.read_text())
    (image,) = coco["images"]
    assert (image["height"], image["width"]) == shape, f"{json_path}: size mismatch"
    boxes = pd.DataFrame([a["bbox"] for a in coco["annotations"]],
                         columns=["x", "y", "w", "h"]).round(1).drop_duplicates()
    return pd.DataFrame({"xmin": boxes.x, "ymin": boxes.y,
                         "xmax": boxes.x + boxes.w, "ymax": boxes.y + boxes.h})


def split_for(centre: tuple[float, float]) -> str:
    bx, by = (int(c // BLOCK_M) for c in centre)
    return "test" if (bx + 2 * by) % 5 == 0 else "train"


def crop_tile(tile: Path, json_path: Path, out_dir: Path) -> list[dict]:
    rgb, valid, centre = read_tile(tile)
    boxes = load_boxes(json_path, rgb.shape[:2])
    split = split_for(centre)
    height, width = valid.shape
    rows = []
    for r0, r1 in ((0, height // 2), (height // 2, height)):
        for c0, c1 in ((0, width // 2), (width // 2, width)):
            if 1 - valid[r0:r1, c0:c1].mean() > MAX_NODATA_FRACTION:
                continue
            clipped = pd.DataFrame({
                "xmin": boxes.xmin.clip(c0, c1) - c0, "ymin": boxes.ymin.clip(r0, r1) - r0,
                "xmax": boxes.xmax.clip(c0, c1) - c0, "ymax": boxes.ymax.clip(r0, r1) - r0})
            area = (boxes.xmax - boxes.xmin) * (boxes.ymax - boxes.ymin)
            kept = clipped[(clipped.xmax - clipped.xmin) * (clipped.ymax - clipped.ymin)
                           >= MIN_VISIBLE * area]
            if kept.empty:
                continue
            image_path = out_dir / f"{tile.stem}_{c0}_{r0}.png"
            Image.fromarray(rgb[r0:r1, c0:c1]).save(image_path)
            rows += [{"image_path": str(image_path), "label": "Tree", "existing_split": split,
                      "geometry": f"POLYGON (({b.xmin} {b.ymin}, {b.xmax} {b.ymin}, "
                                  f"{b.xmax} {b.ymax}, {b.xmin} {b.ymax}, {b.xmin} {b.ymin}))"}
                     for b in kept.itertuples()]
    return rows


def build_annotations(base_dir: Path = BASE_DIR) -> pd.DataFrame:
    raw = base_dir / "raw"
    out_dir = base_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for phase in phase_dirs(raw):
        for json_path in sorted((phase / "Annotations").glob("*.json")):
            rows += crop_tile(phase / "Tiles" / f"{json_path.stem}.tif", json_path, out_dir)
    df = pd.DataFrame(rows)
    df["source"] = SOURCE_NAME
    df.to_csv(out_dir / "annotations.csv", index=False)
    df["survey"] = df.image_path.str.extract(r"/(\d{4}_\d{2})_")[0]
    print(df.groupby(["survey", "existing_split"]).agg(
        images=("image_path", "nunique"), boxes=("geometry", "size")))
    return df


if __name__ == "__main__":
    download(BASE_DIR / "raw")
    build_annotations()
