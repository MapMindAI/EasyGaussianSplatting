# Using the tools

Run the container with your data directory mounted. Add `--gpus all` if the host
has an NVIDIA GPU — `insta360_media_stitcher` uses it for hardware video
encode/decode (NVENC/NVDEC) and falls back to software encoding without it:

```
docker run -it --rm --gpus all --shm-size=1g -v $(pwd)/data:/workspace ghcr.io/mapmindai/gaussiansplatting:latest bash
```

Add `--add-host host.docker.internal:host-gateway` too if you will reconstruct
against a Triton server on this host: Docker on Linux, unlike Mac and Windows,
does not map that name on its own.

Stitch a raw Insta360 capture into an equirectangular video:

```
insta360_media_stitcher -inputs /workspace/VID_xxx.insv -output /workspace/pano.mp4 -stitch_type optflow
```

`scripts/insta360/insta360_run_stitch.sh <workspace> [output_size]` stitches every INSV
under a workspace from the host, with the AI-stitch settings we use for
reconstruction (4000x2000, H.265, flowstate, direction lock). Each MP4 is
written beside its INSV with the same name, which lets the mapping pipeline
find it and its LRV.
The workspace must live under the repo checkout:

```
scripts/insta360/insta360_run_stitch.sh data/pano_mapping
```

A stitch runs about ten times the capture's length, longer at larger output
sizes, and is bounded at four hours to catch an SDK deadlock that hangs before
the first frame. `STITCH_TIMEOUT_SECONDS` moves that bound. A run the bound
kills exits 124 and leaves an mp4 with no moov atom, which nothing can decode;
re-running restitches it, since the skip above only keeps a video that decodes.

`scripts/run_pipeline.sh` runs the same stage as the first of its four.

For DJI Avata 360 captures, export each OSV as an equirectangular MP4 and
keep its SRT beside it under the same basename. Mapping tags the faces with the
SRT's latitude, longitude, and absolute altitude.

Read metadata off the source file:

```
exiftool /workspace/VID_xxx.insv
```

Run `conda run --no-capture-output -n gsplat python3 -m mapping.mapping_pipeline --workspace_path <dir>` to reconstruct
every MP4 under the workspace as a cube-map rig: SuperPoint and SALAD features
into a COLMAP database, LightGlue matching, and global SfM. It infers on the
Triton server at `--triton-url` (or `TRITON_URL`), else runs the same ONNX
models in-process — see
[panorama_mapping.md](panorama_mapping.md), which also covers each stage and
the pair-selection knobs. `--frame-rate` (frames/sec sampled from the video)
defaults to 2, `--face-size` to a quarter of the video width, and `--faces` to
all six; drop `down` to leave out the nadir, which mostly shows whoever is
carrying the rig:

```
conda run --no-capture-output -n gsplat python3 -m mapping.mapping_pipeline \
  --workspace_path data/pano_mapping \
  --triton-url host.docker.internal:8011
```

The cube-map model lands in `data/pano_mapping`, ready for gsplat: the faces
are 90-degree-FOV `PINHOLE` cameras, which gsplat's COLMAP loader supports and
`EQUIRECTANGULAR` it does not.

`scripts/run_pipeline.sh` runs Mask R-CNN when `mask_people` is true and
U²-Net when `mask_sky` is true, then trains a
[gsplat](https://github.com/nerfstudio-project/gsplat) model from that cube-map
reconstruction. Both flags default to false.
Every training setting comes from the parameters file, whose
schema is `common/proto/gsplat.proto`. The container needs about 8 GiB of
shared memory for gsplat's data-loader workers; below that they die mid-run with
a bus error.

The densification settings live in `config/gsplat_train_defaults.proto.txt`, shared
with the sweep so its baseline cannot drift from what ships; `mapping/train_gsplat_with_masks.py` only attaches the masks and passes every argument through to simple_trainer. The trained model lands in `data/pano_mapping/gsplat_output`.

## Masks

`mapping/triton/segment_people.py` writes the training masks -- white where
gsplat should supervise, black over people and sky -- from the workspace's
image records into its `records/segmentations/`. Both models run locally in
the gsplat environment: torchvision's Mask R-CNN for people and the U²-Net
below for sky. Mount the repo at `/workspace` so `data/`, `mapping/`, and
`models/` all come along:

```bash
WORKSPACE_PATH=data/VID_20260904_155849_009

docker run --rm --gpus all -v $(pwd):/workspace -w /workspace \
  ghcr.io/mapmindai/gaussiansplatting:latest \
  conda run --no-capture-output -n gsplat python3 -m mapping.triton.segment_people \
  ${WORKSPACE_PATH}/records \
  --debug-dir ${WORKSPACE_PATH}/debug
```

`scripts/run_pipeline.sh` and `scripts/gsplat_train.sh` read `mask_people` and
`mask_sky` from their parameters file through `scripts/gsplat/gsplat_segment.sh`.
`scripts/gsplat_train_blocks.sh` generates masks enabled in its block
parameters before partitioning.
Direct invocation of `segment_people.py` enables both by default:
`--no-mask-people` skips Mask R-CNN, and `--no-mask-sky` skips U²-Net.
`--dilation` grows each person mask (1 pixel), and `--num-threads` sets how many
images infer at once (4). Each mask is a PNG under its image's name. Images
that already have one are skipped, an interrupted run included, unless
`--overwrite` is given.

`--debug-dir` additionally writes each image with people in red and sky in
magenta, as `<image_name>.png`. Pass `--overwrite` with it for images already
segmented.

### Sky segmentation

`mapping/sky_segmentation/sky_segmenter.py` runs the U²-Net from
[xiongzhu666/Sky-Segmentation-and-Post-processing](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing)
with ONNX Runtime, on CUDA when available and otherwise on the CPU (about
0.5 s per image). Download its export to `models/skyseg.onnx`:

```bash
wget -O models/skyseg.onnx https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx
```

Pixels above 0.5 sky probability are masked. It also masks a featureless white
indoor ceiling, so leave `mask_sky` off for indoor captures. The example writes
each image's sky probability and its overlay, for checking a capture:

```bash
python3 -m mapping.sky_segmentation.example output/sky_segmentation \
  ${WORKSPACE_PATH}/images/up/000150.jpg ${WORKSPACE_PATH}/images/front/000150.jpg
```

## Depth from Triton

Depth runs against the Triton server that already serves the mapping features
(see [panorama_mapping.md](panorama_mapping.md)). `--triton-url` locates it, or
`$TRITON_URL` when the flag is left out:

```bash
GSPLAT_HOST=192.168.11.194
DOCKER_RUN="docker run --rm -v $(pwd):/workspace -w /workspace \
  --add-host host.docker.internal:host-gateway \
  ghcr.io/mapmindai/gaussiansplatting:latest"
```

`mapping/depth/generate_depth.py` predicts depth with Depth Anything 3 on
Triton. It is not part of `run_pipeline.sh`, so run it yourself. Segmentation
is optional: run it first and its masks gate what depth samples; without
masks, or for an image without one, every pixel is eligible:

```bash
${DOCKER_RUN} conda run --no-capture-output -n gsplat python3 -m mapping.depth.generate_depth \
  ${WORKSPACE_PATH} \
  --masks \
  --debug-dir ${WORKSPACE_PATH}/debug \
  --triton-url ${GSPLAT_HOST}:8011
```

It reads the image records and `sparse/` from the model directory, and with
`--masks` its segmentation records, and groups images
that view the same part of the scene (`mapping/depth/covisibility_groups.py`,
ported from ArSession): two images are linked when they share at least 20
sparse points with 20% overlap, at least 0.05 map units of baseline, at most
45 degrees of relative rotation, and 0.5 to 25 degrees of median parallax.
Groups are built greedily around anchors, favouring supports near 5 degrees of
parallax, spread-out cameras, and new coverage. DA3 takes exactly five views,
so only full groups are formed; an image no group can hold gets no depth.

Each group's depth is in its own arbitrary scale, so it is fitted to the COLMAP
points its images observe and to their camera baselines
(`mapping/depth/scale_alignment.py`). The model's predicted cameras give a
first scale when at least three agree with COLMAP within 5 degrees; a
frame-balanced weighted median of the log depth ratios, a MAD inlier band, and
Huber reweighting then refine it, ignoring references beyond 20 map units.
Without a camera scale, a group needs 30 inlier points over two frames, or is
skipped rather than written at a guessed scale. An image in several groups
keeps the prediction whose scaled depth best matches its own sparse depths.
The `up/` and `down/` cube faces are skipped: their sky and ground views do not
need depth supervision. Every image ends up with a Depth message in the
workspace's `records/depths/`: one no group predicted (an up/down face, an
image in no group, or a skipped group) gets an empty one, so a skipped group
is not retried. Existing depths are kept, and the records index every depth as
it is written, so rerunning an interrupted stage predicts only the groups that
still have an image without one; `--overwrite` regenerates them all. Once new
depths are written, each is fused with its covisible neighbours'
([cross_view_fusion.md](cross_view_fusion.md)), and `records/depths/fusion.json`
marks them fused.
Each depth is the model's output at its own resolution
(`mapping/depth/depth_maps.py`): depth as float16 in the COLMAP frame,
confidence as a uint8 in steps of 0.05, and the group's scale; about 0.5 MB
for VGGT-Omega's 416x416. The only filtering here zeroes depth
discontinuities: the floaters a model predicts between a surface and its
background. The point cloud merge and training filter the rest when they load
it, so that filter can change without regenerating, then take one point per
kept map pixel, at its centre in the image as loaded: interpolating to full
resolution would add about 20 times the points and no information. They drop
pixels below `--min-confidence` (0.5; `depth_min_confidence` in the
parameters), outside `--min-depth` (0.1) to `--max-depth` (5.0), in the depth
model's units before scaling, and under the training masks. Here those flags only shape the debug
overlays, which show the depth that remains after filtering.
`--debug-dir <directory>` writes a colourized depth overlay over every source
image, preserving nested image paths and adding `_depth.png` to the filename.
[local_gsplat_training.md](local_gsplat_training.md#depth-supervision) covers the format
and the limits of the depth term.

### VGGT-Omega instead of DA3

`mapping/vggt_omega/generate_depth.py` is the same stage with VGGT-Omega in
place of DA3, run locally through ONNX Runtime rather than on Triton, and is
what `run_depth` uses. The weights are not public: place the
export at `models/vggt_omega_416.onnx` (with its `.onnx.data`), or pass
`--model`. Groups hold up to 20 views, though the export's `.json` lists
10 as its maximum. Inputs are a fixed 416x416; images are resized to that,
ignoring aspect ratio, and the maps kept at that size. Groups of two views or more
are kept. Groups are runs of consecutive frames of each face of each video, a
camera jump marking a new video; turning `SEQUENTIAL_GROUPS` off groups
covisible frames instead. Whenever the depths were fused, it merges every depth into
`<model_dir>/depth_points.ply` (`mapping/depth/point_cloud.py`): each map,
filtered as above with the masks when `--masks` is given, lifted pixel by pixel through
the COLMAP intrinsics and poses, coloured from the image, and averaged per voxel, with torch on the GPU when
there is one. `--voxel-factor` (0.001) sets the voxel edge as a fraction of the
scene scale, the largest camera distance from the cameras' mean, as gsplat
measures it; the training scripts pass the parameters file's
`depth_voxel_factor` and `depth_min_confidence`. The settings it was built
with are kept in `depth_points.json`; changing any of them rebuilds the cloud.
`--skip-point-cloud` writes the depths only. It takes the flags above except
`--triton-url`, and defaults `--num-threads` to 1: inference runs one group
at a time, since a 12-view group's attention alone needs 4.4 GB of GPU memory. The session's memory arena returns
its unused regions after each group: group sizes vary, and it would otherwise
keep growing until the GPU runs out. Its confidence is VGGT's
divided by 5, so it starts at 0.2 and the default `--min-confidence` of 0.5 drops
pixels below VGGT's 2.5: mostly sky and far background.

```bash
${DOCKER_RUN} python3 -m mapping.vggt_omega.generate_depth \
  ${WORKSPACE_PATH} --masks
```

To export a checkpoint, check out
[vggt-omega](https://github.com/facebookresearch/vggt-omega) and run, with
torch 2.6 or later, onnx, and onnxruntime:

```bash
nice -n 19 python3 -m mapping.vggt_omega.export_onnx /path/to/vggt-omega
```

It reads `--checkpoint` (`models/vggt_omega_1b_416_reproduce.pt`) and writes
`--output` (`models/vggt_omega_416_camera.onnx`), its `.onnx.data`, and a
`.json`. The graph takes any number of frames and adds the decoded
`extrinsics` (OpenCV camera-from-world) and `intrinsics` to the outputs. It
uses `--threads` (4) CPU threads and up to 9 GB of memory, and reports each
output's largest relative difference from PyTorch.

To try the model on a few images, `example.py` writes each one's raw depth
(`<stem>_depth.npy`, in the model's arbitrary scale), its confidence
(`<stem>_confidence.npy`), a colourized overlay
(`<stem>_depth.png`), and `points.ply`: the more confident half of every
image's pixels, lifted through the model's own predicted cameras into one
coloured cloud:

```bash
python3 -m mapping.vggt_omega.example output/vggt_omega a.jpg b.jpg c.jpg
```

Training reads the depth records only when the parameters file sets `run_depth: true`
and a positive `depth_lambda_begin`, which weights gsplat's depth term; with
`run_depth: true`, a `depth_points.ply` in the workspace is also added to the
sparse SfM points that initialize the Gaussians, its points randomly thinned
under MCMC to keep the total within 0.8 × `cap_max`:

```
run_depth: true
depth_lambda_begin: 0.003
```

Calling `mapping/train_gsplat_with_masks.py` directly does not generate masks
or depth. `scripts/gsplat_train.sh` and
`scripts/gsplat_train_blocks.sh` honor `mask_people`, `mask_sky`, and
`run_depth`; the pipeline script honors the two mask flags (see
[local_gsplat_training.md](local_gsplat_training.md#masks)).

## TSDF mesh from a Gaussian Splat

`mapping/tsdf/run_pipeline.sh` renders an expected projective z-depth map
for every registered cube face, then fuses the maps with TSDF and writes
`tsdf/mesh.ply`. Depth rendering runs in the Gaussian Splatting image; fusion
runs in a dedicated `python:3.11-slim` image with the official
`open3d==0.19.0` wheel. The mesh uses the same COLMAP coordinates as `sparse/0/`.
Run it after training:

```bash
bash mapping/tsdf/run_pipeline.sh ${WORKSPACE_PATH}
```

By default it reads the highest-step PLY under the newest `gsplat_output*/ply/`, retains
existing depths, and writes `tsdf/mesh.ply`. Pass an exported PLY as the second
argument when training through gRPC: `bash mapping/tsdf/run_pipeline.sh
${WORKSPACE_PATH} ${WORKSPACE_PATH}/gsplat.ply`. The dedicated image is built
from [artifacts/docker_o3d/Dockerfile](../artifacts/docker_o3d/Dockerfile) and
published as `ghcr.io/mapmindai/gaussiansplatting-tsdf:latest`. Set
`TSDF_DOCKER_IMAGE` to use another image.

### Inspecting the rendered depths

`mapping/tsdf/view_depth.py` opens the rendered maps in a window, colour-mapped
against a fixed scale so the same colour means the same distance in every frame
and face. It needs only NumPy and Matplotlib, so run it on the host rather than
through Docker:

```bash
python3 -m mapping.tsdf.view_depth ${WORKSPACE_PATH}/tsdf/depths --face front
```

Left and right step through frames, up and down through faces, and the cursor
readout gives the depth in metres under the pointer. Unrendered pixels stay
grey. Raise `--maximum-depth` above the 20 m default to keep far structure
apart from the sky.

## Comparing parameter configurations

`mapping/benchmark/gsplat_sweep.sh` trains one model per configuration from a single
cube-map reconstruction, into `<reconstruction>/sweep/<name>/`. Pass a directory
of text-format `JobParameters` files inside the repo. Runs are sequential, and
a configuration that already recorded evaluation metrics is skipped:

```
mapping/benchmark/gsplat_sweep.sh data/panorama path/to/configurations
```

`mapping/benchmark/grid_sweep.sh` trains every combination of the values given
per `JobParameters` field, into `<workspace>/grid_sweep/<field>_<value>__...`,
with metrics but no render images, then runs `evaluate_sweep.sh` below on the sweep at
`--evaluate-every` (default 8). This example is 3 × 2 × 2 = 12 runs:

```
mapping/benchmark/grid_sweep.sh data/panorama [parameters.proto.txt] [--evaluate-every 8] \
  opacities_lr=0.1,0.05,0.01 min_opacity=0.01,0.1 opacity_reg_weight=0.001,0.01
```

Each value replaces the base file's.
`mcmc_prune_start_iter=15000 mcmc_prune_stop_iter=25000 mcmc_prune_every=10000,20000`
compares pruning at 15000 and 25000 with pruning at 15000 alone. A depth weight
decreasing to `depth_lambda_final` at `refine_stop_iter` is
`depth_lambda_begin=0.1 depth_lambda_final=0.01`, and `run_depth=false` trains
without depth.

Trainer flags after the axes, such as `--cache_images`, go to every run; they
are not part of the run names, so a finished run is not retrained when they
change.

The best parameters differ between captures. `mapping/benchmark/compare_parameter_sets.sh`
trains a workspace with each set in its `PARAMETER_SETS` over
`config/gsplat_train_large.proto.txt`, one after another, into
`<workspace>/parameter_comparison/<set>/`. The shipped sets vary `opacities_lr`,
`min_opacity`, and `sh_degree`, without detail-aware splitting:

```
mapping/benchmark/compare_parameter_sets.sh data/panorama [field=value...] [trainer flags...]
```

Extra fields and flags go to every run. A rerun skips finished sets and
continues with the rest. `PARAMETER_SETS` takes 2 to 8 sets. Before training, it
stops if a trained set's parameters, extra fields included, have changed: rename
the set or delete its directory. Changed trainer flags are not detected. It then
writes `parameter_comparison/index.html`: scores, settings that differ, a slider
over every held-out view with its error difference, full-resolution crops where
the sets diverge most, and the training loss. Copy `index.html` and `images/`
together. A set that failed is named and left out.

`mapping/benchmark/comparison_report.py` writes the same page for any 2 to 8 runs
with the same held-out images and saved renders, without reading their PLYs. The
settings come from `cfg.yml` where it differs from `cfg.proto.txt`, as a trainer
flag changes only the former:

```
python3 -m mapping.benchmark.comparison_report data/panorama/comparison \
  data/panorama/gsplat_output_<first> data/panorama/gsplat_output_<second>
```

`mapping/benchmark/evaluate_sweep.sh` re-evaluates every run of such a sweep,
or every `gsplat_output_*` run when given the workspace itself, from its final
checkpoint with another `test_every`, without retraining, into
`<run>/renders_test_every_<N>/` (`stats/` and the log, no render images),
skipping runs with no final checkpoint: those that failed or are still training.
A run trained with that `test_every` already has those metrics, so its
`renders_test_every_<N>/stats` links to its own `stats/`. Besides the averages in
`stats/val_step<step>.json`, every evaluation, in training too, writes each
view's PSNR, SSIM, and LPIPS to `stats/val_step<step>_per_image.csv`. Views
held out by the new `test_every` but not the original were trained on, so their
metrics are optimistic:

```
mapping/benchmark/evaluate_sweep.sh data/panorama/grid_sweep 8
mapping/benchmark/evaluate_sweep.sh data/panorama 8
```

An optional third argument names the workspace when it is neither the runs
folder nor its parent, such as for the merged model of
`scripts/gsplat_train_blocks.sh`.

The [historical sweep configurations](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Benchmark---Parameter-Sweep)
are documented in the wiki.

The report is generated output and is not tracked: it links
to point clouds and thumbnails under `data/`, so regenerate it rather than
reading a stale copy.

`mapping/benchmark/summarize_gsplat_sweep.py` then writes a Markdown comparison of those
runs -- evaluation metrics, the geometry their point clouds actually contain,
the settings that differ between them, and each run's renders beside the ground
truth -- to `doc/gsplat_parameter_sweep.md`. Runs still training show as pending:

```
python3 mapping/benchmark/summarize_gsplat_sweep.py --runs-root data/panorama/sweep
```

The `Radius / spacing` column is the one that explains lost detail: it divides
the median Gaussian radius by the estimated median distance to the nearest
neighbour, so a value well below 1 means the Gaussians are too small to tile a
surface and leave gaps.
