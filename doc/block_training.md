# Block training (design)

Status: implemented, not yet run end to end. Background: the
[large-scale 3DGS survey](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Paper-Survey---Large-Scale-3D-Gaussian-Splatting).

A single gsplat run holds every Gaussian, its gradient, and two Adam moments on
the GPU, about 1 KB per Gaussian at SH degree 3. The 10M cap in
`gsplat_train_drone.proto.txt` therefore needs about 10 GB before rasterization
buffers. Block training bounds the peak at one block.

Each block trains independently as its own workspace, from the SfM and depth
points of its own images, which scored substantially better than fine-tuning
blocks from a global coarse model.

## Scope

1. **Partition:** split the sparse model into blocks and assign images to them.
2. **Blocks:** write one workspace per block, with its images' poses and the
   SfM points they observe, and train each with `gsplat_train.sh` like any
   workspace, one at a time.
3. **Merge:** keep each block's core, resolve the Gaussians near the block
   boundaries (`mapping/block/stitching.py`), and concatenate.

```bash
docker run --rm --gpus all -v "$PWD":/workspace -w /workspace ghcr.io/mapmindai/gaussiansplatting:latest \
  bash -lc 'scripts/gsplat_train_blocks.sh <workspace> [max_images] [block.proto.txt] [output_dir]'
```

Results go to `<workspace>/block_training_<YYYYmmdd_HHMMSS>/{partition,blocks/block_NN,merged}`,
each block's run in `blocks/block_NN/gsplat_output`.
A stage whose output exists is skipped, so passing an earlier run's folder as
`output_dir` resumes it at the first unfinished block.

Before partitioning, the script generates masks enabled by `mask_people` or
`mask_sky` in the block parameters, then VGGT-Omega depths when they set
`run_depth` (`scripts/gsplat_depth.sh --skip-point-cloud`: each block merges
its own cloud), reusing existing ones. Segmentation or depth errors stop the run before
partitioning or training.

Next step: global appearance refinement with frozen geometry (GCR). LoD is
out of scope.

```mermaid
flowchart LR
    WS["Workspace<br/>images, sparse/0, masks, depths"] --> PART["partition.py<br/>tree, max images per block"]
    PART --> MANIFEST["partition/tree.json<br/>+ tree_points.npz"]
    MANIFEST --> BWS["workspaces.py<br/>sparse/0 of its images,<br/>linked images, depths, masks"]
    WS --> BWS
    BWS --> TRAIN["gsplat_train.sh per block<br/>its own depth_points.ply"]
    TRAIN --> BLOCKS["block_NN ckpt + PLY"]
    BLOCKS --> MERGE["merge.py<br/>crop to owner, into the scene frame,<br/>concatenate"]
    MERGE --> STITCH["OverlapStitching<br/>keep cores, resolve boundary bands"]
    STITCH --> OUT["merged ckpt + PLY"]
```

## Coordinate frames

The mapping pipeline levels the map so gravity is -Z; blocks are therefore
columns over an XY grid with unbounded Z.

gsplat's parser normalizes the world by a similarity it solves from the COLMAP
model it reads (`mapping/gsplat_world_frame.py`), so each block trains in its
own normalized frame. Every run saves that similarity as `scene_transform.npy`.
Ownership is decided in the COLMAP frame, where Z is up. The merge then carries
each block's Gaussians into the frame gsplat solves from the whole workspace,
so the merged checkpoint evaluates with `simple_trainer --ckpt` on it. Means,
scales and orientations are carried; view-dependent colors (SH degree above 0)
keep their block's orientation, and the merge warns when they exist.

## Stage 2a: partition (`mapping/block/partition.py`)

Implemented over the sparse model: SfM points decide ownership, and cube-face
images are the unit of camera assignment.

```bash
python3 -m mapping.block.partition <workspace>/sparse/0 <output_dir> --method tree --max-images 4000
```

Every method gives each point an owning block:

* **grid:** split X into column slabs at point-count quantiles, then each
  slab's Y into rows, so blocks hold similar counts, not similar areas. Outer
  cells are unbounded.
* **tree:** recursive median split along the wider horizontal axis, the
  Hierarchical 3DGS split kept to one layer of leaves. `--blocks` fixes the
  count; `--max-images` instead keeps splitting the leaf training the most
  images until every leaf trains at most that many, so the block count follows
  how densely the scene is viewed.
* **graph:** recursive spectral (Shi-Malik) bisection of the rig-frame
  covisibility graph, edges weighted by shared points; each point goes to the
  block most of its observing frames belong to.

**Image assignment.** An image trains every block whose points cover at least
`--visibility` (default 0.1) of it, and the block covering most of it; an image
no point reaches trains none. Coverage is geometric: a 20k-point sample is
projected into every image and binned on a 32 x 32 grid, ignoring occlusion.
SfM tracks would undercount it, since a drone image shares tracks with only
its ~10 nearest frames, while distant orbits clearly see the same block.
Whole panoramas cannot be the unit either: from 20–40 m above a 200 m site,
every block covers a few percent of every panorama. This replaces the expanded
bounds and CityGaussian's contribution test.

The command writes `covisibility.png` (frame-pair map and matrix),
`comparison.png` (every method's top view side by side), and per method
`<method>.png`, `<method>.json` (metrics plus each block's `main_images` and
`training_images`), and `<method>_points.npz` (the SfM points and their owners).

Metrics: `cut_fraction` is the share of covisibility between frames whose main
blocks differ; `duplication` is blocks trained per image; `largest_over_mean_training`
bounds the slowest block.

### Results on `data/wuxi_chongansi_complete`

1,342 frames (8,052 images) from 7 drone flights, 259k points; 815k of the
900k frame pairs share a point, since orbiting cameras all see the site center.

| Blocks | Method | Cut | Training images (max / min) | Duplication | Largest / mean |
| ---: | --- | ---: | --- | ---: | ---: |
| 4 | grid, tree (identical) | 0.274 | 3,840 / 3,019 | 1.71 | 1.11 |
| 4 | graph | 0.284 | 5,969 / 3,655 | 2.47 | 1.20 |
| 8 | grid | 0.489 | 2,904 / 1,589 | 2.27 | 1.27 |
| 8 | tree | 0.490 | 2,799 / 1,548 | 2.22 | 1.25 |
| 8 | graph | 0.502 | 4,705 / 1,845 | 3.46 | 1.35 |

Graph blocks own interleaved points, since covisibility groups viewpoints (an
orbit arc), not places, so every image sees several of them. Tree is the
working choice.

Tree with `--max-images`:

| `--max-images` | Blocks | Training images (max / mean / min) | Duplication |
| ---: | ---: | --- | ---: |
| 4,000 | 4 | 3,840 / 3,449 / 3,019 | 1.71 |
| 3,000 | 7 | 3,061 / 2,444 / 1,566 | 2.12 |
| 2,000 | 14 | 1,871 / 1,503 / 1,166 | 2.61 |
| 1,500 | 18 | 1,792 / 1,133 / 289 | 2.53 |
| 1,000 | 31 | 1,104 / 596 / 38 | 2.29 |
| 750 | 36 | 953 / 466 / 74 | 2.08 |
| 500 | 49 | 718 / 286 / 59 | 1.74 |

Below 2,000 the limit is no longer met: the temple-center blocks reach the
2,000-point floor on leaf size while every orbit still sees them, and the
images they cover most add to the count. Edge blocks shrink to a few dozen
images. The block count therefore cannot be pushed much below about 1,000–2,000
images per block on this capture without splitting the densely viewed center
into slivers.

Chosen for now: `--max-images 4000`, 4 blocks of 3,019–3,840 training images,
each trained with 8M Gaussians.

## Stage 2b: block training

`mapping/block/workspaces.py` writes `blocks/block_NN/` for each block:

* `sparse/0`: the poses of the block's `training_images`, each as its own
  frame, and the SfM points any of them observes, without tracks.
* Relative links to the scene's `images/`, `depths/` and `masks/`.
* The scene's held-out images, every `test_every`-th by name as gsplat splits
  them, are left out, so the merged model is evaluated on images no block
  trained on. Each block then holds out its own every `test_every`-th image.

`gsplat_train.sh` trains it with `gsplat_train_block.proto.txt` (drone
settings, `cap_max` 8M, 50,000 iterations, `refine_stop_iter` 40,000,
`opacity_reg_weight` and `scale_reg_weight` 0.005, MCMC so `cap_max` bounds
each block's memory). Its segmentation and depth stages find every mask and
depth already written; with `run_depth`, the depth stage only merges the
block's own `depth_points.ply` from its images' depths, at a voxel scaled to
the block's cameras. The trainer then seeds from the block's SfM and depth
points as in any run, and evaluates the block on its own held-out images.

## Stage 3: merge (`mapping/block/merge.py`)

`python3 -m mapping.block.merge <workspace> <manifest> <blocks_dir> <output_dir>`
keeps the Gaussians `OverlapStitching` (`mapping/block/stitching.py`) selects
from each block, carries them into the scene's normalized frame, and
concatenates the checkpoints' `splats` into `merged/ckpts/ckpt_<step>_rank0.pt`,
named like a training run's, and `merged/ply/point_cloud_merged.ply` in the
COLMAP frame. `merged/ply/` also holds each block's kept Gaussians as
`block_NN.ply`.

A hard ownership crop leaves seams, holes where the blocks disagree, and
duplicates from Gaussians spanning a boundary. The stitcher instead places each
Gaussian, in the COLMAP frame, by its **margin**: half the gap between its XY
distances to the nearest SfM point of another block and of its own, a lower
bound on its distance to the boundary, negative past it.

* **Band.** Half-width `--band-fraction` (default 0.05) of the median block
  extent, the longer side of the box around a block's points' middle 90%.
* **Core:** margin at least the band width; kept unchanged.
* **Dropped:** margin at most minus the band width.
* **Candidates:** the rest, from all blocks in one pool, so corners where
  three or more blocks meet need no special case. Score: opacity × depth into
  its own block × 1 / (1 + scale / median candidate scale). A heuristic, not
  an accuracy measure.
* **Overlap.** Two candidates of different blocks overlap when their centers
  lie within Mahalanobis distance 1.5 under their summed covariance and, if
  both are flat, their normals are within 30°. Thin covariances keep distinct
  depth layers apart, and the normals keep crossing surfaces apart; Gaussians
  of one block never compete.
* **Selection.** In descending score order, a candidate is kept unless it
  overlaps an already kept one. Kept Gaussians are written once and unchanged;
  nothing is averaged. A candidate with no overlap fills the gap it covers.

The merge carries every block into the COLMAP frame first, since each has its
own normalized one, and holds them all at once. Pairs are found with a KD-tree,
its radius capped at the band width, so a Gaussian larger than the band is
matched only near its center; the search and the overlap test run in chunks
of a million.

`gsplat_train_blocks.sh` then runs the trainer with `--ckpt` on the merged
checkpoint and the block parameters: it writes the scene's test-split metrics,
per image too, to `merged/stats/` and the trajectory video to
`merged/videos/traj_<step>.mp4`.

## Evaluation

On `data/wixi_chongansi`, compare against run 13 of the
[drone benchmark](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Benchmark---Wixi-Chongansi-Drone-Scene):

* PSNR, SSIM, and LPIPS of the merged checkpoint on the shared test split
  (`simple_trainer --ckpt`).
* Peak GPU memory per block.
* Seams: renders of test views that straddle a block boundary.

## Tests

* `partition_test.py`: balanced splits, covisibility, graph bisection,
  point ownership, image coverage, and the image-limited tree.
* `workspaces_test.py`: the held-out split, the block model, and the
  written workspace.
* `merge_test.py`: the frame inverse, the manifest, carrying Gaussians
  between frames, and checkpoint lookup.
* `stitching_test.py`: cores, overlapping and lone band Gaussians, depth
  layers, crossing surfaces, a three-block corner, and the greedy selection.
* Training and the merge need a GPU and are untested.

## Risks

* **Seed beyond the block.** Its images also see distant content, which seeds
  Gaussians outside its ownership; they are cropped at merge, but cost budget.
* **Seams and appearance jumps** between blocks trained on different image
  subsets. Stitching resolves geometry only; colors still differ across a
  boundary until GCR.
* **MCMC relocation** can move Gaussians outside the block. They are dropped
  at merge, which wastes budget but does not corrupt the result.
