# Joint-geometry program: one backbone from boxes, points and polygons

*2026-11-03. Cards E006–E013 (`axis: joint-geometry`). Decisions agreed with the user in
the planning session that produced this note.*

## Question

Can one RetinaNet backbone trained on **all three annotation geometries** beat the
single-geometry models on each MillionTrees loader? The manuscript Discussion names this as
the open problem ("a single model architecture or training workflow that can harness
features from all three geometric sources"), and research question 3 in the Introduction.

## Why this is not another weak-pretraining ablation

Every *same-geometry* or *more-steps* route has come back null once checkpoints are
selected fairly:

| Route | Result | Source |
|---|---|---|
| Weak NEON boxes → box (backbone, whole network) | null at every transfer depth | `notes/weak_supervision_pretraining_table.md` |
| Weak boxes → polygon (Table 6) | gains are early-stopping artifacts | `notes/d2_polygon_weak_supervision.md` |
| AutoArborist weak points → points | **+0.050 OOD validation F1**, all recall | `notes/weak_supervision_points_table.md` |

The 6.4M weak boxes are many labels but one kind of scenery (27 NEON sites). The only win
added new scenery. The hypothesis here is therefore about **source diversity**: the polygon
release has 26 sources, the point release urban and conifer scenes, that the box detector
has never seen. Cross-geometry training is the way to bring them in.

## Decisions

| Topic | Decision |
|---|---|
| Detector | DeepForest RetinaNet R50-FPN as the testbed; port winners to the DINO track (E003/E004) |
| Polygon output | Box → SAM prompt first; a learned mask head only in Stage B (E012) |
| Split hygiene | **One backbone per target loader** (below) |
| Points | Point-supervised loss, no conversion to pseudo-boxes |
| Point negatives | Tree-cover mask: background-pixel anchors are negatives, unlabelled canopy is ignored |
| Weak data | None in Stage A; weak sources enter as their own arm in Stage C (E013) |
| Sampling | Natural mix first (E008/E009), source-balanced arm second (E010) |
| Checkpoints | Same validation selection as E005 on every arm; never last-iterate, never NEON MultiTemporal |

### Per-target-loader training sets

The out-of-distribution test sources differ by geometry:

| Target loader | OOD test sources (excluded from that backbone's training in **every** geometry) |
|---|---|
| TreeBoxes | SelvaBox, Radogoshi et al. 2021, Zamboni et al. 2021, NEON_benchmark |
| TreePoints | OFO field 2025, NEON_points, OSBS megaplot 2025, Amirkolaee et al. 2023 |
| TreePolygons | Troles et al. 2024, Lefebvre et al. 2024, Takeshige et al. 2025, Bohlman et al. 2008, Alejandro_Miranda |

NEON MultiTemporal is excluded from every training set, so it stays the dev set for all
three targets. Every model in the program is scored on its box, point and polygon
annotations, which cover the same plots. **Locality twins** must be excluded too, not just
the named source. Known candidates: SelvaMask polygons ↔ SelvaBox, NEON combined crowns and
the NEON weak boxes ↔ NEON_benchmark / NEON_points, OFO CHM treetops ↔ OFO field. E006
audits these by filename and locality before anything trains.

**Cost control (proposed, confirm before E008 is approved):** during iteration, train only
the **box-target** backbone and score it on all three NEON MultiTemporal geometries. Only
NEON MultiTemporal is excluded from all three targets, so the dev numbers are valid for any
target. Train the point- and polygon-target backbones only for the card's final report.
That cuts training cost per arm by 3x.

## How one box model is scored on three loaders

- **TreeBoxes:** native.
- **TreePoints:** box centres as point predictions (4 m match radius).
- **TreePolygons:** each predicted box prompts SAM, and the mask becomes the polygon. It is
  the same pipeline shape as the manuscript's TreeFormer + SAM2 cross-geometry row, with
  boxes as prompts instead of points.

Every row reports the reference models for its loader: E005 RetinaNet (boxes), TreeFormer
fine-tuned (points), Detectron2 Mask R-CNN checkpoint-selected (polygons), CanopyRS (boxes,
polygons). E007 produces them on the dev set.

## Stages

| Stage | Cards | Question |
|---|---|---|
| 0 | E006, E007 | Data layer, leak audit, three-loader eval harness; how far is a box model from each native model? |
| A | E008, E009, E010 | Does adding polygon boxes, then points (weak loss), then balanced sampling raise the dev metric on each loader? |
| B | E011, E012 | Do native per-geometry heads on the shared backbone beat converted outputs? |
| C | E013 | Training order: weak → all supervised → per-geometry fine-tune, vs. joint |

Stage D (cross-geometry pseudo-labels: the box model proposes boxes on point-only images and
keeps those that contain exactly one labelled point) is in `experiments/BACKLOG.md`. It
depends on E009.

## Dev metric for this program

On NEON MultiTemporal, at a matched prediction budget of 30 per image (as E002):

- boxes: R40 at 30 (`dev_recall` on the card, as for every card)
- points: recall at 4 m at 30
- polygons: R40 at 30 (box → SAM masks)

All three are reported on every card, with mean predictions per image.
