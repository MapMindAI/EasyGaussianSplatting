# EasyGaussianSplatting

An end-to-end pipeline for turning Insta360 and DJI 360° captures into Gaussian Splatting
reconstructions. Each panorama frame is reprojected into a rig of pinhole cube
faces, matched with learned features (SuperPoint, LightGlue, and SALAD served
over gRPC by [EasyTensorRT](https://github.com/MapMindAI/EasyTensorRT)), and
solved with global SfM.

## Pipeline overview

```mermaid
flowchart TD
    INSV["Insta360 INSV"] --> ISTITCH["Stitch panorama MP4"] --> IFACES["Six pinhole faces + COLMAP rig"]
    OSV["DJI OSV"] --> DEXPORT["Export panorama MP4"] --> IFACES
    IFACES --> FEATURES["SuperPoint + SALAD features"]
    TRITON["Triton models"] --> FEATURES
    FEATURES --> MATCH["LightGlue matching"] --> SFM["Global SfM"] --> LEVEL["Gravity levelling"]
    TRITON --> MATCH
    SRT["DJI SRT or Insta360 LRV GPS"] --> EXIF["Face GPS EXIF"]
    IFACES --> EXIF --> ALIGN["Optional GPS alignment"]
    LEVEL --> ALIGN --> SPARSE["Sparse COLMAP model"]
    SPARSE --> MASKS["Person and sky masks"]
    SPARSE --> DEPTH["VGGT-Omega or DA3 depth (optional)"]
    TRITON --> DEPTH
    SPARSE --> TRAIN["gsplat training<br/>local or gRPC server"]
    MASKS --> TRAIN
    DEPTH --> TRAIN
    TRAIN --> PLY["Gaussian splat PLY"] --> TSDF["TSDF mesh"]
    PLY --> VIEWER["Viewer"]
```

Mapping aligns to the GPS in the reference-face EXIF. Faces without it are
first tagged from a DJI SRT beside the video or the Insta360 LRV.

## Running the full pipeline in one command

`scripts/run_pipeline.sh <input.insv> [frame_rate] [output_size] [face_size] [parameters.proto.txt]`
is the whole pipeline: it runs on the host and drives the container itself,
chaining stitching, cube-map reconstruction, person masking, and gsplat
training through a single `docker run --gpus all --shm-size=8g`. `input.insv`
must live under the repo checkout (it gets bind-mounted as `/workspace`).
Reconstruction infers against a Triton server, which `TRITON_URL` locates and
[doc/panorama_mapping.md](doc/panorama_mapping.md) covers starting.
`frame_rate` defaults to 2, `output_size` to `8000x4000`, `face_size`
(cube-face width/height in pixels) to a quarter of the video width — which
keeps the panorama's angular resolution — and `parameters.proto.txt` to
`gsplat_server/config/gsplat_train_defaults.proto.txt`. Pass a different
text-format `JobParameters` file as the fifth argument to change training.
Set `mask_people: true` to mask people with Mask R-CNN or `mask_sky: true` to
mask sky with U²-Net (`models/skyseg.onnx`); both run locally and default to false.
Every stage skips work already on disk, so an interrupted run resumes; only
the sparse mapping is always redone:

```
scripts/run_pipeline.sh data/VID_xxx.insv 2 4000x2000
```

Results land next to the capture, in `<capture_name>_reconstruction/`:
`pano.mp4` (the stitched video), `pano_mapping/sparse` (the cube-map model
gsplat trains on), and `pano_mapping/gsplat_output` (the trained model). Set
`DOCKER_IMAGE` to use a locally built image instead of the published one. The
script keeps downloaded PyTorch model weights in the persistent Docker volume
`easygaussiansplatting-torch-cache`, so later runs reuse them.
Existing person-segmentation masks are reused on later runs.

Inside the container, `scripts/run_panorama_mapping.sh <workspace>` stitches
and maps without training; see [doc/panorama_mapping.md](doc/panorama_mapping.md).

To stitch without reconstructing,
`scripts/insta360/insta360_run_stitch.sh <workspace>` stitches every INSV under that
workspace; see [doc/tools.md](doc/tools.md).
For DJI panorama footage, export the OSV as an MP4 and keep its SRT beside it.

![GS reconstruction viewer](assets/reconstruction_gs_viewer.png)

## Getting the image

Pull the image CI publishes on every push to `master`:

```
docker pull ghcr.io/mapmindai/gaussiansplatting:latest
```

### Build it locally

Or build it locally from your checkout. The build needs your `third_party/gsplat`
submodule checked out (`git submodule update --init`) and passed in as an
additional build context, since the Dockerfile's own build context is just
`artifacts/docker/` (kept small so it doesn't have to send `data/`):

```
git submodule update --init third_party/gsplat
docker build -f artifacts/docker/dev.dockerfile -t easygaussiansplatting:dev \
  --build-context gsplatsrc=./third_party/gsplat artifacts/docker
```

### What's in the Docker image

Built from `artifacts/docker/dev.dockerfile`:

- **COLMAP** (>= 4.1.0), with rig/frame support and the GLOMAP global mapper.
- **Insta360 Media SDK**, exposed as `insta360_media_stitcher`, for stitching raw
  `.insv`/`.lrv` footage into a panorama video or image sequence.
- **ExifTool**, for reading GPS/timestamp metadata off the source footage.
- **FFmpeg**, which decodes panorama videos for mapping on NVDEC when the GPU
  supports the video, and on the CPU otherwise.
- **pycolmap** and the `tritonclient` gRPC client, for the mapping pipeline in
  `mapping/`.
- A `gsplat` conda environment with [gsplat](https://github.com/nerfstudio-project/gsplat)
  (Gaussian Splatting training, vendored as the `third_party/gsplat` submodule)
  and its compiled CUDA extensions.


## Using the tools

See [doc/tools.md](doc/tools.md).
For direct local training from a completed COLMAP workspace, see
[doc/local_gsplat_training.md](doc/local_gsplat_training.md).
To restore a rendered video with Difix, see
[doc/video_refinement.md](doc/video_refinement.md).

## Reconstructing a capture

1. [Prepare the mapping workspace](doc/tools.md): run
   `scripts/insta360/insta360_run_stitch.sh ${WORKSPACE_PATH}` for Insta360, or export
   DJI OSV to a panorama MP4 beside its SRT.
2. [Mapping a panorama capture](doc/panorama_mapping.md).

```bash
GSPLAT_HOST=192.168.11.194
WORKSPACE_PATH=data/VID_20260904_153909
docker run -it --rm --gpus all -v $(pwd):/workspace -w /workspace \
  --add-host host.docker.internal:host-gateway \
  ghcr.io/mapmindai/gaussiansplatting:latest \
  conda run --no-capture-output -n gsplat python3 -m mapping.mapping_pipeline \
    --workspace_path ${WORKSPACE_PATH} \
    --triton-url ${GSPLAT_HOST}:8011 --num-threads 4
```

3. Training a Gaussian Splatting model over **gRPC**.
`gsplat_server/` turns a GPU host into a training appliance: clients stream a
zipped COLMAP model over gRPC, the host trains it, and they download the point
cloud. [doc/gsplat_server.md](doc/gsplat_server.md) covers it on an x86_64
Linux host and links the Jetson AGX Orin and Windows guides.

```bash
gsplat_server/run_server.sh                     # on the GPU host
gsplat_server/client.py data/pano_mapping --server gsplat-host:50051
```

```bash
gsplat_server/client.py ${WORKSPACE_PATH} \
  --parameters gsplat_server/config/gsplat_train_defaults.proto.txt \
  --server ${GSPLAT_HOST}:50051 --output ${WORKSPACE_PATH}/gsplat.ply
```

4. Extract a TSDF mesh from the trained Gaussian Splatting model.

```bash
bash mapping/tsdf/run_pipeline.sh \
  ${WORKSPACE_PATH} ${WORKSPACE_PATH}/gsplat.ply
```

This writes `${WORKSPACE_PATH}/tsdf/mesh.ply` in the cube-map reconstruction's
COLMAP frame. It runs the TSDF stage in a dedicated image built from
`python:3.11-slim` with the official `open3d==0.19.0` wheel. See
[doc/tools.md](doc/tools.md#tsdf-mesh-from-a-gaussian-splat) for mesh-resolution
options.

## Tests

Each `*_test.py` sits beside the module it covers, and between them they cover
what runs without a GPU, COLMAP, or Triton: the `JobParameters` layering
(`gsplat_server/parameters_test.py`), the training server's job store and
archive handling (`gsplat_server/server_test.py`), the sweep report generator
(`mapping/benchmark/summarize_gsplat_sweep_test.py`), the reconstruction's
gravity levelling (`mapping/mapping_pipeline_test.py`), the point cloud's
return to COLMAP coordinates (`mapping/backend/world_frame_test.py`), and the
training-mask helpers (`mapping/triton/segment_people_test.py`), and the
depth sampling (`mapping/depth/generate_depth_test.py`), and the covisibility
grouping and scale fit (`mapping/depth/`), and MCMC pruning settings, masks,
and retention (`mapping/backend/pruning_test.py`).
`mapping/backend/pruning_gpu_test.py` exercises scoring and optimizer/scene state
in the GPU image; the slim CI image skips it.

CI runs them on a slim Python image rather than the 20 GB pipeline one. To do
the same locally:

```
docker run --rm -v "$PWD":/workspace -w /workspace python:3.11-slim bash -c '
    pip install -r artifacts/requirements-test.txt
    bash gsplat_server/proto/build.sh
    pytest'
```

Or on the host, with the proto bindings already generated (see
[doc/gsplat_server.md](doc/gsplat_server.md)):
`pip install -r artifacts/requirements-test.txt && pytest`.

`mapping/train_gsplat_with_masks.py` is uncovered: it runs the trainer at
import time, so covering its flag building needs a `__main__` guard first.
`mapping/triton/segment_people.py` and `mapping/depth/generate_depth.py` are
covered only for their pure helpers; the rest drives the models.

## Status

This branch is a ground-up remake of the pipeline. What's done so far:

- [x] Docker image with COLMAP, the Insta360 Media SDK, and ExifTool
- [x] Script to stitch raw Insta360 footage into equirectangular video
- [x] Script to reconstruct a panorama capture as a cube-map rig, with
      SuperPoint/LightGlue/SALAD features and global SfM
- [x] Script to train a Gaussian Splatting model from the cube-map reconstruction (gsplat)
- [x] TSDF mesh extraction from rendered Gaussian-splat cube-face depths
- [x] gRPC training server
- [x] Export/viewer wired to the above

## Next work

- [ ] Improve DA3 depth supervision around foliage and other fine-detail edges.
- [ ] Tune depth-loss weighting against the rendered-depth quality.
- [ ] Improve TSDF fusion from rendered cube-face depths.

## License

Apache 2.0, the same as gsplat; see [LICENSE](LICENSE).
