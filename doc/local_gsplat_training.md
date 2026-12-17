# Local gsplat training

`mapping/train_gsplat_with_masks.py` trains a Gaussian Splat directly from a
cube-map COLMAP reconstruction. It runs in the project's GPU image, whose
gsplat environment includes the CUDA extensions the trainer needs.

## Prerequisites

Build or pull the image, and create a workspace with
`mapping.mapping_pipeline`. The workspace must contain `images/` and
`sparse/0/`:

```text
data/pano_mapping/
├── images/
└── sparse/0/
```

Optionally create masks before training. White pixels are supervised and black
pixels are ignored:

```bash
WORKSPACE_PATH=data/pano_mapping

docker run -it --rm --gpus all --shm-size=8g \
  -v "$PWD":/workspace -w /workspace \
  --mount type=volume,source=easygaussiansplatting-torch-cache,target=/root/.cache/torch \
  ghcr.io/mapmindai/gaussiansplatting:latest \
  bash -lc '
    source scripts/gsplat_env.sh
    python3 mapping/triton/segment_people.py \
      "'"${WORKSPACE_PATH}"'/images" "'"${WORKSPACE_PATH}"'/masks"
  '
```

Direct invocation of `segment_people.py` enables both models by default.
`--no-mask-people` skips Mask R-CNN, and `--no-mask-sky` skips the U²-Net sky
model, which needs `models/skyseg.onnx` (see [tools.md](tools.md#sky-segmentation)).
Training leaves out the images listed in the workspace's `excluded_images.txt`
when present (see [panorama_mapping.md](panorama_mapping.md#leaving-images-out-of-training)).

Training works without `masks/`. With `--job_parameters`, training and the depth
cloud read it only when `mask_people` or `mask_sky` is set.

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
      --job_parameters gsplat_server/config/gsplat_train_defaults.proto.txt \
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
over `gsplat_server/config/gsplat_train_defaults.proto.txt`, so a custom file
only needs the values it changes:

```text
iterations: 5000
cap_max: 250000
sh_degree: 0
```

`scripts/gsplat_train.sh` also takes `field=value` arguments that replace
single fields of its parameters file, with values in text format:

```bash
scripts/gsplat_train.sh <workspace> gsplat_server/config/gsplat_train_drone.proto.txt \
  iterations=7000 strategy=STRATEGY_DEFAULT mcmc_prune_every=0
```

Arguments from the first `--flag` on, `field=value` aside, go to the trainer:

```bash
scripts/gsplat_train.sh <workspace> iterations=50000 --cache_images
```

`--cache_images` loads every training image into host RAM once instead of on
every step (H × W × 3 bytes each), with its training mask when masking is on
(H × W / 8 bytes, bit-packed) and its filtered depth map when the depth loss is
on (2 bytes per depth-map pixel).

`--cache_images_gpu` keeps each training image JPEG-encoded in host RAM instead
(the file's own bytes for an undistorted JPEG, otherwise re-encoded at quality
95) and decodes every batch with nvJPEG on the GPU: about 0.5–1 MB per
1920 × 1920 image rather than 11 MB, with no CPU decode or full-size copy per
step. Filtered depth maps go to GPU memory (2 bytes per depth-map pixel), and
the depth supervision of each batch is built there; masks stay in host RAM.

When the workspace sits on a slow network mount, set `GSPLAT_LOCAL_DIR` to a
local-disk directory (not a `tmpfs`, which counts as RAM): `gsplat_train.sh`
copies `images*/`, `masks/`, `depths/`, `sparse/`, `depth_points.ply`, and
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

## Error-aware MCMC

`mcmc_error_enabled: true` draws MCMC's relocation and addition targets partly
by rendering error, attributed from every training step. Earlier versions were
no better than plain MCMC on the Wuxi capture; see
[error-aware MCMC](error_aware_mcmc.md#results).

## Image and supervision settings

A `data_factor` above 1 trains on `<workspace>/images_<data_factor>/`, which
the first run writes from `images/`.
Grayscale and palette images train as RGB.

Calling `mapping/train_gsplat_with_masks.py` directly does not generate masks
or depth; `scripts/gsplat_train.sh` does both when the parameters ask for them,
or run them separately. When `run_depth: true`, the trainer initializes from the SfM points
plus any `<workspace>/depth_points.ply` (thinned to keep the total within
0.8 × `cap_max` under MCMC), and with a positive `depth_lambda_begin` uses any
existing `<workspace>/depths/*.npz` files for depth supervision. It logs generated-depth
minus sparse-COLMAP-depth statistics for samples within two pixels of each
sparse point. A `--ckpt` evaluation skips the depth seed and depth files, and
`gsplat_train.sh` skips the depth stage for it.
