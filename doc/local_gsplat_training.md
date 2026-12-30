# Local gsplat training

`mapping/train_gsplat_with_masks.py` trains a Gaussian Splat directly from a
cube-map COLMAP reconstruction. It runs in the project's GPU image, whose
gsplat environment includes the CUDA extensions the trainer needs.

## Prerequisites

Build or pull the image, and create a workspace with
`mapping.mapping_pipeline`. The workspace must contain `sparse/0/` and the
image records `records/` (or, in an older workspace, `images/`):

```text
data/pano_mapping/
├── records/images/
└── sparse/0/
```

The trainer reads the records when `records/images/` exists and `images/`
otherwise. `--image_records <directory>` names another record directory, such
as the `records_export/` that
[`mapping.export_records`](panorama_mapping.md#exporting-image-records) writes
at another face size; the intrinsics scale to the records' image size.

Optionally create masks before training, into the workspace's
`records/segmentations/`. White pixels are supervised and black pixels are
ignored:

```bash
WORKSPACE_PATH=data/pano_mapping

docker run -it --rm --gpus all --shm-size=8g \
  -v "$PWD":/workspace -w /workspace \
  --mount type=volume,source=easygaussiansplatting-torch-cache,target=/root/.cache/torch \
  ghcr.io/mapmindai/gaussiansplatting:latest \
  bash -lc '
    source scripts/gsplat_env.sh
    python3 mapping/triton/segment_people.py \
      "'"${WORKSPACE_PATH}"'/records"
  '
```

Direct invocation of `segment_people.py` enables both models by default.
`--no-mask-people` skips Mask R-CNN, and `--no-mask-sky` skips the U²-Net sky
model, which needs `models/skyseg.onnx` (see [tools.md](tools.md#sky-segmentation)).
Training leaves out the images listed in the workspace's `excluded_images.txt`
when present (see [panorama_mapping.md](panorama_mapping.md#leaving-images-out-of-training)).

Training works without masks. With `--job_parameters`, training and the depth
cloud read them only when `mask_people` or `mask_sky` is set. Masks and depths
always come from `<workspace>/records/`, whichever `--image_records` the images
come from. `python3 -m mapping.images_to_records` converts an older workspace's
`images/`, `masks/`, and `depths/` files into these records; `gsplat_train.sh`
runs it when the workspace has `sparse/` and `images/` but no `records/`.

## Train

```bash
WORKSPACE_PATH=data/pano_mapping

docker run -it --rm --gpus all --shm-size=8g \
  -v "$PWD":/workspace -w /workspace \
  --mount type=volume,source=easygaussiansplatting-torch-cache,target=/root/.cache/torch \
  ghcr.io/mapmindai/gaussiansplatting:latest \
  bash -lc '
    source scripts/gsplat_env.sh
    export PYTHONPATH="$PWD"
    export PYTORCH_ALLOC_CONF=expandable_segments:True
    python3 mapping/train_gsplat_with_masks.py default \
      --job_parameters config/gsplat_train_defaults.proto.txt \
      --data_dir "'"${WORKSPACE_PATH}"'" \
      --save_ply \
      --antialiased \
      --disable_viewer \
      --result_dir "'"${WORKSPACE_PATH}"'/gsplat_output"
  '
```

Inside the container, `scripts/gsplat_train.sh <workspace> [parameters] [result_dir] [field=value...]`
runs segmentation according to `mask_people` and `mask_sky`, then trains into
`<workspace>/gsplat_output_<YYYYmmdd_HHMMSS>` by default, and saves the resolved
parameters, defaults included, as `cfg.proto.txt` there, and gsplat's
COLMAP-to-normalized similarity as `scene_transform.npy`. It renders no
trajectory video. Existing
masks are reused. Both masks are inferred locally.
Pass the script in place of the `bash -lc '...'` block. If the final PLY is
2 GiB or larger, or holds over 15M Gaussians, it also bisects it along the
longer horizontal axis into `ply/split/point_cloud_<step>_NN.ply`, each under
both limits, for browser viewers.

After training, `<result_dir>/evaluation.txt` contains the evaluation summary
lines (`PSNR: 21.118, SSIM: 0.6758, LPIPS: 0.444 ...`); the full log is
`<result_dir>.log`.

The final model and PLY files are written under
`<workspace>/gsplat_output/`. `--shm-size=8g` is required for the data-loader
workers; a smaller allocation can cause a bus error.
The named Torch-cache volume preserves downloaded model weights between runs.

To train every workspace (a subfolder holding `sparse/0`) under a folder in
turn, run `scripts/gsplat_train_workspaces.sh <folder> [--parameters parameters.proto.txt] [--run-name gsplat_output]`.
Each trains into `<workspace>/<run name>`; one with a checkpoint there is
skipped, so running again resumes, and a failure doesn't stop the rest.

Use `easygaussiansplatting:dev` in place of the published image when you built
the image locally.

## Parameters

`--job_parameters` takes a text-format `JobParameters` file. It is layered
over `config/gsplat_train_defaults.proto.txt`, so a custom file
only needs the values it changes:

```text
iterations: 5000
cap_max: 250000
sh_degree: 0
```

`scripts/gsplat_train.sh` also takes `field=value` arguments that replace
single fields of its parameters file, with values in text format:

```bash
scripts/gsplat_train.sh <workspace> config/gsplat_train_drone.proto.txt \
  iterations=7000 strategy=STRATEGY_DEFAULT mcmc_prune_every=0
```

Arguments from the first `--flag` on, `field=value` aside, go to the trainer:

```bash
scripts/gsplat_train.sh <workspace> iterations=50000 --cache_images
```

The exported point cloud is in the workspace's `sparse/` frame: gsplat
normalizes world space for training (rotate, recenter, rescale), and export
reverses that similarity. So a point cloud overlays the COLMAP model it was
trained from, and `local_to_world.json` still takes it to UTM. Export also drops
any Gaussian with a non-finite value or an axis wider than the largest half
float (65504), which half-float viewers such as the Unity plugin reject.

For the Wixi Chongansi drone scene, use `config/gsplat_train_drone.proto.txt`;
its `opacity_reg_weight` and `scale_reg_weight` of 0.003 produced the best PSNR
and SSIM in the
[scene benchmark](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Benchmark---Wixi-Chongansi-Drone-Scene).

The defaults are `STRATEGY_MCMC` at 900k Gaussians, which measured best on
`data/panorama`. `STRATEGY_MCMC` holds the count at `cap_max`, so it is how to
ask for a specific budget on a given GPU; quality saturated around 900k there,
and 1.5M and 2M were no better. With MCMC, `min_opacity` relocates Gaussians at
or below the threshold during refinement; it does not reduce their count.

`STRATEGY_DEFAULT` instead grows the count from the image-plane gradient, shaped
by `grow_grad2d`, `prune_opa`, `reset_every` and `absgrad`. `prune_opa` also
sets the opacity reset floor (gsplat resets to `prune_opa * 2`), so lowering it
does not simply prune less: combined with `reset_every` it can collapse a model
to a few thousand Gaussians. See [gsplat_parameter_sweep.md](gsplat_parameter_sweep.md)
for measured comparisons.

The Gaussian learning rates match `simple_trainer`, except `opacities_lr` 0.005
with `min_opacity` 0.01 and `opacity_reg_weight` 0.01, the best cell of the
[opacity grid sweep](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Benchmark---Opacity-Grid-Sweep).
`gsplat_train_large.proto.txt` lowers `min_opacity` and `means_lr` to limit
relocation at 30M Gaussians; its comments hold the measurements. Override the
rates as `means_lr`, `scales_lr`, `opacities_lr`, `quats_lr`, `sh0_lr` or
`shN_lr`; `pose_opt_lr` applies when `pose_opt` is true.

Every `test_every`-th image (default 8) is held out of training and rendered,
scored and saved once at the end; raise it on large captures, e.g.
`test_every: 64`.

`stop_regularization_after_refinement: true` drops the opacity and scale terms
from `refine_stop_iter` on. With MCMC nothing relocates after that step, so the
opacity term only dims every Gaussian; position noise still runs.

`anisotropy_reg_weight` adds [PhysGaussian](https://arxiv.org/abs/2311.12198)'s
penalty on needle-like Gaussians, every 10 steps:
`anisotropy_reg_weight · mean(max(s_max / s_min − max_scale_ratio, 0))`.
It is off at 0; PhysGaussian uses 0.1 and a ratio of 5:

```text
anisotropy_reg_weight: 0.1
max_scale_ratio: 5
```

It stays off by default: in the
[anisotropy weight sweep](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Benchmark---Anisotropy-Weight-Sweep)
every weight costs 0.1–0.3 dB PSNR, since the needles draw reflections and thin
edges. Where Gaussian shape matters more, 0.01–0.03 costs least.

Renamed fields keep their numbers: `run_segmentation` is now `mask_people`
(20), `depth_lambda` is `depth_lambda_begin` (24), and `floater_reg_weight` is
`opacity_reg_weight` (3); add `scale_reg_weight` with its old value to keep a
run's behaviour.

`--cache_images` loads every training image into host RAM once instead of on
every step (H × W × 3 bytes each), with its training mask when masking is on
(H × W / 8 bytes, bit-packed) and its filtered depth map when the depth loss is
on (2 bytes per depth-map pixel).

`--cache_images_gpu` keeps each training image JPEG-encoded in host RAM instead
(the file's or record's own bytes for an undistorted JPEG at full size,
otherwise re-encoded at quality 95) and decodes every batch with nvJPEG on the GPU: about 0.5–1 MB per
1920 × 1920 image rather than 11 MB, with no CPU decode or full-size copy per
step. Filtered depth maps go to GPU memory (2 bytes per depth-map pixel), and
the depth supervision of each batch is built there; masks stay in host RAM.

When the workspace sits on a slow network mount, set `GSPLAT_LOCAL_DIR` to a
local-disk directory (not a `tmpfs`, which counts as RAM): `gsplat_train.sh`
copies `images*/`, `records/`, `sparse/`, `depth_points.ply`, and
`excluded_images.txt` to
`$GSPLAT_LOCAL_DIR/<workspace name>` after segmentation and depth, skipping
files an earlier run copied, and trains from there. Results still go to
`result_dir`.

```bash
GSPLAT_LOCAL_DIR=/tmp/gsplat_inputs scripts/gsplat_train.sh <workspace>
```

With MCMC, `min_opacity` relocates Gaussians at or below the threshold during
refinement; `cap_max` limits the count. `prune_opa` applies only to
DefaultStrategy.

## Prune during MCMC training

Enable optional significance pruning in a custom JobParameters file:

```text
iterations: 12000
strategy: STRATEGY_MCMC
cap_max: 500000
mcmc_prune_start_iter: 6000
mcmc_prune_stop_iter: 9000
mcmc_prune_every: 3000
mcmc_prune_keep_fraction: 0.8
mcmc_prune_scoring_views: 32
mcmc_prune_resolution: 256
mcmc_prune_keep_cap_max: false
```

Pruning runs every `mcmc_prune_every` completed updates from
`mcmc_prune_start_iter` through `mcmc_prune_stop_iter`, which must precede the
final iteration (here 6000 and 9000); 0, the default, disables it. Each event
retains a fraction of the current population and, unless
`mcmc_prune_keep_cap_max` is set, lowers `cap_max` to prevent regrowth; MCMC
relocation and noise continue under their existing settings.

Scoring renders evenly sampled training cameras, with the masks training uses, at most
`mcmc_prune_resolution` on the longest side. The score is
`accepted_pixel_hits × sigmoid(opacity) × volume**0.1`. Zero sampled hits do
not establish invisibility from other views.

Deletion preserves Adam and scene state. Each event logs a line when scoring
starts, then its counts, `cap_max`, and duration to the log and `pruning.jsonl`.
Saves on a pruning iteration precede its optimizer/pruning updates; later saves
contain the reduced population. Supports one GPU, full COLMAP images, and standard
pinhole rasterization; `with_ut` and `with_eval3d` are unsupported. Final model
size does not establish peak training memory.
PPISP phases that freeze Gaussians skip pruning callbacks.

## MaskGaussian with DefaultStrategy

With `STRATEGY_DEFAULT`, `mask_gaussians: true` adds MaskGaussian
([arXiv 2412.20522](https://arxiv.org/abs/2412.20522),
`mapping/backend/mask_gaussian.py`): each Gaussian learns keep and drop logits,
and every training render samples a hard mask from them through the masked
rasterization in our gsplat fork. Gaussians dropped in 10 samples in a row are
pruned at each refinement step, and every 1000 steps after refinement.

```text
strategy: STRATEGY_DEFAULT
mask_gaussians: true
mask_lambda: 0.0005      # weight of the squared mean mask; higher prunes more
```

Evaluation and the exported PLY keep a Gaussian whose keep logit is the larger.
The evaluation's Gaussian count includes the others; the log's
`Export keeps N of M` line has the exported count. `STRATEGY_MCMC` ignores the
option, since it holds `cap_max`. It needs an image built with the fork.

`config/gsplat_train_mask_gaussian.proto.txt` holds these settings for large
scenes, with `opacity_reg_weight` and `scale_reg_weight` at 0: DEFAULT prunes the
Gaussians those penalties fade.

In the container, `mapping/benchmark/mask_gaussian_benchmark.sh <workspace> [parameters.proto.txt] [field=value...]`
runs the mask tests, then trains MCMC, DEFAULT, DEFAULT with masks, and four
masked variants that grow more Gaussians (higher `opacities_lr`, lower
`grow_grad2d`, lower `mask_lambda`, and all three), and compares them in the
[HTML report](tools.md#comparing-parameter-configurations). Without a parameters
file, the DEFAULT runs use the config above and MCMC uses
`gsplat_train_large.proto.txt`.

## Detail-aware splitting in MCMC

MCMC moves every dead Gaussian (opacity ≤ `min_opacity`) onto a live one drawn
by opacity. With `mcmc_detail_split_enabled`, each refinement first gives part
of those dead rows to splits: Gaussians whose training views show a mid-sized
footprint with a high absolute screen-space gradient, preferring close views,
are split in two along their longest axis. `cap_max`, addition, noise, and the
relocation of the remaining dead rows are unchanged. It is off by default.

```text
mcmc_detail_split_enabled: true
mcmc_detail_split_fraction: 0.5      # share of each refinement's dead rows that splits take
mcmc_detail_split_min_radius: 4      # pixels; R_min
mcmc_detail_split_max_radius: 8      # pixels; R_max, 0 for uncapped
mcmc_detail_split_close_weight: 1    # λ
mcmc_detail_split_offset: 0.45       # d, in longest-axis scales
```

Every training step until `refine_stop_iter` sums, per Gaussian and camera it
blended into, the absolute gradient of its projected centre `G`, its projected
radius `R` in pixels, and keeps its largest observation scale
`sqrt(fx·fy) / depth`. At each refinement, with `Ḡ` and `R̄` the means and `C`
the log of the largest scale mapped from its 10th–90th percentile onto [0, 1]:

```text
S = Ḡ · max(0, min(R̄, R_max) − R_min) · (1 + λ·C)
```

The highest scores split into `fraction` of the dead rows, at most once each and
only where the children stay above `min_opacity`; the sums then restart.
Uncapped, the radius term chose large sky and background Gaussians and cost
0.3 dB PSNR; `R_max` 8 ranks larger footprints by gradient alone.

The [long-axis split](https://arxiv.org/abs/2508.12313) places the children at
`μ ∓ d·σ·v` for the longest scale `σ` along axis `v`, with that scale
`(1 − d)·σ`, the others × `sqrt(1 − d²)`, and opacity × 0.6. One child replaces
the parent, the other takes a dead row; both start with empty Adam state.

At 10M Gaussians on a 1k-panorama capture it improved held-out LPIPS by 0.023
and SSIM by 0.009 at equal PSNR, resolving close-range texture
([comparison](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Development---MCMC-Close-Range-Detail)).
At 30M it cost 0.1 and 0.7 dB PSNR on two captures.
It needs one GPU and no `with_eval3d`, cannot be combined with significance
pruning, and keeps four per-Gaussian sums resident: 480 MB at 30M Gaussians.

## Image and supervision settings

A `data_factor` above 1 downscales record images as they load; from `images/`,
it trains on `<workspace>/images_<data_factor>/`, which the first run writes.
Grayscale and palette images train as RGB.

Calling `mapping/train_gsplat_with_masks.py` directly does not generate masks
or depth; `scripts/gsplat_train.sh` does both when the parameters ask for them,
or run them separately. When `run_depth: true`, the trainer initializes from the SfM points
plus any `<workspace>/depth_points.ply` (thinned to keep the total within
0.8 × `cap_max` under MCMC), and with a positive `depth_lambda_begin` uses the
depth records for depth supervision. It logs generated-depth
minus sparse-COLMAP-depth statistics for samples within two pixels of each
sparse point. A `--ckpt` evaluation skips the depth seed and depths, and
`gsplat_train.sh` skips the depth stage for it.

## Masks

`mask_people` and `mask_sky` generate masks before training for the images
without one in `records/segmentations/`:

```text
mask_people: true
mask_sky: true
```

`mask_people` runs torchvision's COCO-trained Mask R-CNN; `mask_sky` runs the
U²-Net sky model at `models/skyseg.onnx` (see [tools.md](tools.md#sky-segmentation)).
Both default to false; enabling both combines their masks. An existing mask
always wins over segmentation, but training and the depth cloud ignore the
masks unless one of the two is set.

## Depth supervision

`run_depth: true` predicts depth for the training images with VGGT-Omega, seeds
the Gaussians from the sparse SfM points plus the merged depth cloud
(`depth_points.ply`), and adds gsplat's depth term to the loss, weighted by
`depth_lambda_begin`; `depth_lambda_begin: 0` keeps the initialization without
the term. A positive `depth_lambda_final` decreases the weight linearly to it
at `refine_stop_iter`, then holds it; HY-World's trainer goes from 0.2 to 0.01.
`depth_voxel_factor` sets the cloud's voxel edge as a fraction of the scene
scale, and `depth_min_confidence` the confidence floor both the cloud and the
depth term keep:

```text
run_depth: true
depth_lambda_begin: 0.003
depth_voxel_factor: 0.001
depth_min_confidence: 0.5
```

It runs after segmentation and before training, writing the workspace's
`records/depths/`; existing depths are kept, so only images without one are
predicted. `mapping/vggt_omega/generate_depth.py` groups runs of up to 20
consecutive frames of each face of each video and runs
`models/vggt_omega_416.onnx` on the local GPU (see [tools.md](tools.md#vggt-omega-instead-of-da3));
[depth_pipeline.md](depth_pipeline.md) covers every step from prediction to the
loss.

Each group is reconstructed in its own arbitrary scale, so its depth is fitted
to the COLMAP points its images observe, and to the COLMAP camera baselines,
before anything is written. A group with neither enough sparse points nor
consistent cameras is skipped rather than written at a guessed scale, and an
image left without depth trains without a depth term.

`records/depths/` holds one Depth message per image: the model's full, unfiltered
416x416 depth and confidence, with the group's scale, fused with its covisible
neighbours' (`mapping/depth/depth_maps.py`, [cross_view_fusion.md](cross_view_fusion.md)).
The trainer filters it by `depth_min_confidence` and the image's mask,
supervises each kept map pixel at its centre in the image as loaded, and
converts depth into gsplat's normalized world.

Three limits. gsplat's depth term is an L1 on inverse depth, so near-field
error dominates and far geometry is barely constrained; pixels no Gaussian
covers yet are left out of it. The term is not masked by gsplat, so depth
supervision is confined to masked-in pixels here instead, when masks exist by
the time depth runs. And depth is predicted on the images as they are, so a
distorted camera would be supervised against the raw image; the cube-map rig
registers `PINHOLE`, so this does not arise today.

## Background colour

`background_color` is what the splats are composited over, so whatever no
Gaussian covers -- the masked sky above all -- renders as that colour instead of
black:

```text
background_color { red: 0.53 green: 0.71 blue: 0.92 }
```

Channels are in `[0, 1]`. It reaches the rasterizer for every render, so it
shapes the trained model; the exported PLY carries Gaussians, not a background,
so a viewer still paints its own.
