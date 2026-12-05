# CanopyGIS baseline (TreePolygons)

Zero-shot RGB tree-crown polygon baseline from
[CanopyGIS](https://github.com/napattan/CanopyGIS) (`pyproject.toml` pins tag
`v1.8.1` for exact reproducibility), evaluated on MillionTrees `TreePolygons`.

| Script | Task | Weights |
|---|---|---|
| `eval_polygons.py` | TreePolygons | [`facebook/sam3`](https://huggingface.co/facebook/sam3) (zero-shot, no forestry fine-tuning) |

## Method and SAM 3 prompts

CanopyGIS runs `facebook/sam3` zero-shot on RGB tiles with no forestry
fine-tuning or GSD metadata (`gsd_m=None`, `< 5 GB` peak VRAM), combining
semantic prompts across raw RGB and a CIELAB L-channel shadow-lifted copy:

- **Full-frame** (`post_thr=0.10`, `mask_thr=0.50`, shared vision encoder pass on
  raw RGB): `"tree"`, `"individual tree canopy"`, and `"tree canopy"` on raw RGB,
  plus `"tree"` on the shadow-lifted copy.
- **Scale-adaptive tiled windows** (`post_thr=0.12`, `mask_thr=0.50`): `"tree"`
  and `"tree canopy"` on raw crops, plus `"individual tree canopy"` on
  shadow-lifted crops.

Proposals are merged and partitioned into non-overlapping, single-component
polygons (`overlap_px == 0`, `holes == 0`, `Euler == 1`) via shadow-crevice
geodesic watershed, 3-pass region adjacency graph (RAG) merging, and Voronoi
partitioning.

## Setup

Isolated `uv` environment matching `existing_models/sam3`:

```bash
cd existing_models/canopygis
uv sync
```

`facebook/sam3` is gated on Hugging Face: request access on the model page and
run `huggingface-cli login` (or export `HF_TOKEN` / pass `--hf-token`).

## Run

```bash
uv run python eval_polygons.py \
  --root-dir "$MT_ROOT" --version 0.25 \
  --split-scheme within-distribution --device cuda \
  --image-size 1024 --score-threshold 0.10 \
  --output-dir outputs/within-distribution --hf-token "$HF_TOKEN"
```

Common flags:

- `--split-scheme out-of-distribution`: evaluate the held-out-source test split.
- `--eval-split validation --complete-tiles-only`: evaluate the 59 complete
  validation tiles (add `--save-predictions <path.pkl>` for AP rescoring).
- `--resolution-mode native`: read native-resolution RGB tiles from disk and
  resize masks to `--image-size` (default: `direct`).
- `--mini --max-batches 2`: quick smoke test on the mini release.
- `--sweep`: run a score-threshold sweep to `<output-dir>/threshold_sweep.csv`.

Test runs write `outputs/<split>/results_polygons_<split>.{txt,json}` for
`scripts/make_benchmark_table.py`; non-test splits write
`results_polygons_<eval_split>.{txt,json}`.

## Results (v0.25)

Evaluated with `image_size=1024`, `resolution_mode=direct`,
`score_threshold=0.10`, and `gsd_m=None`:

| Split | Tiles | MaskRecall | MaskAwarePrecision | F1 | MaskAccuracy | AP40 | AP60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `out-of-distribution` (test) | 4,133 | 0.617 | 0.936 | 0.744 | 0.314 | 0.439 | 0.350 |
| `within-distribution` (test) | 1,623 | 0.459 | 0.882 | 0.604 | 0.208 | 0.243 | 0.156 |
| `validation` (`complete-59`) | 59 | 0.463 | 0.970 | 0.627 | 0.316 | 0.329 | 0.118 |

Validation `AP40` / `AP60` are pooled scores; rescoring saved predictions with
`scripts/rescore_validation_ap.py --max-margin 0.025` gives `0.354` / `0.160`
(2-source macro).
