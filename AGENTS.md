Mandatory rules for AI coding agents contributing to this repo. Direct user instructions win — flag the conflict when they do.

## Repository layout

```text
.
├── .github/workflows/
│   ├── docker.yml                # Builds and publishes the Docker image.
│   └── tests.yml                 # Runs the tests on a slim Python image.
├── artifacts/
│   ├── requirements-test.txt     # Test-only dependencies.
│   └── docker/
│       ├── dev.dockerfile        # COLMAP, Insta360 SDK, ExifTool, FFmpeg, and gsplat.
│       └── installers/           # Docker image installation scripts.
├── common/                       # Shared by mapping and training: protos, records, parameters, and utilities.
│   ├── proto/                    # Every proto, build.sh, and the generated bindings.
│   │   ├── build.sh              # Generates the gitignored *_pb2*.py bindings.
│   │   ├── gsplat.proto          # JobParameters, the training parameters.
│   │   └── record.proto          # Image, Depth, Segmentation, and the record index.
│   ├── record/                   # Per-face records of image, depth, and mask protos with an index.
│   │   ├── recorder.py           # Record writer, resumable, and random-access reader.
│   │   ├── recorder_test.py      # Round trips, rewrites, interrupted and resumed writes.
│   │   ├── face_records.py       # One record per cube face, read and written by image name.
│   │   └── face_records_test.py  # Routing by face and a missing directory.
│   ├── parameters.py             # JobParameters text-protobuf helpers.
│   ├── parameters_test.py        # Defaults layering and round trips.
│   ├── onnx_session.py           # ONNX Runtime sessions on CUDA, else the CPU; ImageNet normalization.
│   └── progress.py               # Thread pool with a progress bar.
├── config/                       # Shipped JobParameters defaults (*.proto.txt).
├── data/                         # Local datasets and captures; not repo-managed (see §5).
├── doc/                          # Pipeline, tooling, and training guides.
├── mapping/
│   ├── benchmark/                # Parameter sweeps and their Markdown report.
│   │   ├── evaluate_sweep.sh     # Each run's checkpoint in a sweep or workspace evaluated with another test_every.
│   │   ├── grid_sweep.sh         # gsplat_train.sh once per combination of field values.
│   │   ├── mask_gaussian_benchmark.sh # MCMC, DEFAULT, and masked DEFAULT variants, compared in the HTML report.
│   │   ├── sweep_common.sh       # Run step of the gsplat_train.sh sweeps.
│   │   ├── summarize_gsplat_sweep_test.py # Report sections and PLY geometry.
│   │   └── report/               # HTML comparison of finished runs (see §9).
│   │       ├── comparison_report.py # Finds the runs, and writes the page and its images.
│   │       ├── comparison_report.html # The page, filled in with the data.
│   │       └── comparison_report_test.py # Run selection, scores, settings, images, and crop choice.
│   ├── triton/                   # Everything served by Triton.
│   │   ├── clients.py      # SuperPoint/LightGlue/FlexGlue/SALAD/DA3 clients.
│   │   ├── onnx_models.py        # SuperPoint/LightGlue/FlexGlue/SALAD in-process when no Triton URL is given.
│   │   ├── onnx_models_test.py   # SALAD and FlexGlue inputs and SuperPoint keypoint scaling.
│   │   ├── extraction.py         # Features into the database and its sidecar.
│   │   ├── matching.py           # Pair selection and LightGlue or FlexGlue matching.
│   │   ├── matching_test.py      # Pair selection within one video and GPS distance, and the fallback matcher.
│   │   ├── segment_people.py     # Person and sky masks for the training images.
│   │   └── segment_people_test.py # Mask helpers and the sky toggle.
│   ├── depth/                    # Depth supervision; grouping and scale ported from ArSession.
│   │   ├── covisibility_groups.py # Groups of frames viewing the same scene.
│   │   ├── covisibility_groups_test.py # Links and greedy group selection.
│   │   ├── cross_view_fusion.py  # Each depth checked and averaged against its covisible neighbours'.
│   │   ├── cross_view_fusion_test.py # Neighbours, fusion order, and the check.
│   │   ├── depth_maps.py         # Depth messages: full model output, filtered on load into one point per map pixel.
│   │   ├── depth_maps_test.py    # Older files, record messages, discontinuities, filtering, masks, and pixel-centre points.
│   │   ├── generate_depth.py     # Shared depth stage, and its Triton DA3 entrypoint.
│   │   ├── generate_depth_test.py # Grouping inputs, sampling, and observations.
│   │   ├── point_cloud.py        # Written depths merged into gsplat's initial cloud.
│   │   ├── point_cloud_test.py   # Unprojection, voxel merge, and the PLY round trip.
│   │   ├── scale_alignment.py    # Group depth scale from sparse depths and cameras.
│   │   └── scale_alignment_test.py # Pose-baseline and robust sparse fits.
│   ├── sky_segmentation/         # U²-Net sky probability for the masks, run locally from ONNX.
│   │   ├── sky_segmenter.py      # ONNX Runtime session over models/skyseg.onnx.
│   │   ├── sky_segmenter_test.py # Model input.
│   │   └── example.py            # Sky probability maps and overlays for a few images.
│   ├── vggt_omega/               # VGGT-Omega depth, run locally from ONNX.
│   │   ├── depth_estimator.py    # ONNX Runtime session over models/vggt_omega_416.onnx.
│   │   ├── depth_estimator_test.py # Pose-encoding decoding.
│   │   ├── example.py            # Depth and confidence maps, overlays, and a merged cloud for a few images.
│   │   ├── example_test.py       # Pixel selection for the example's cloud.
│   │   ├── export_onnx.py        # Checkpoint to ONNX on the CPU, with decoded cameras.
│   │   └── generate_depth.py     # depth/generate_depth.py with this model instead of DA3.
│   ├── backend/                  # gsplat training helpers: schedule, metrics, pruning, regularization, export.
│   │   ├── depth_loss_schedule.py # Linear decrease of depth_lambda_begin until refine_stop_iter.
│   │   ├── depth_loss_schedule_test.py # The decay and its step tracking.
│   │   ├── per_image_metrics.py  # Each validation image's metrics beside simple_trainer's averages.
│   │   ├── per_image_metrics_test.py # Rows, color-corrected columns, and count checks.
│   │   ├── pruning.py            # Training masks and scheduled MCMC significance pruning.
│   │   ├── pruning_test.py       # Pruning settings, masks, and retained rows.
│   │   ├── pruning_gpu_test.py   # CUDA scoring, subdivision, and optimizer/scene state.
│   │   ├── detail_split.py       # Detail-aware MCMC splitting settings, checked without torch.
│   │   ├── detail_split_test.py  # Defaults and invalid settings.
│   │   ├── detail_split_strategy.py # Signals, scores, long-axis split, the strategy, and the Runner hook.
│   │   ├── detail_split_strategy_test.py # Signals, scores, split geometry, optimizer state, and a refinement.
│   │   ├── mask_gaussian.py      # MaskGaussian masks, loss, and pruning for DefaultStrategy.
│   │   ├── mask_gaussian_test.py # Prune schedule, sampling, and the mask loss.
│   │   ├── regularization.py     # Stop regularization after refinement; anisotropy penalty.
│   │   ├── regularization_test.py # The step gate on both terms, and the anisotropy penalty.
│   │   ├── split_ply.py          # Bisect a splat PLY into parts under 2 GiB and 15M Gaussians.
│   │   ├── split_ply_test.py     # PLY round trip, bisection, and both limits.
│   │   ├── world_frame.py        # Undo gsplat's world normalization on export; drop half-float-unrepresentable Gaussians.
│   │   └── world_frame_test.py   # Similarity inverse, the export wiring, and the dropped Gaussians.
│   ├── multi_camera/             # Input and output of the multi-camera pipeline.
│   │   ├── trajectory.py         # The capture's GPS track by image timestamp.
│   │   ├── trajectory_test.py    # Interpolation at the images' timestamps.
│   │   ├── undistortion.py       # The mapped images and model as pinhole ones, for training.
│   │   └── undistortion_test.py  # The crop, and images against the moved keypoints.
│   ├── block/                    # Block training of large scenes (doc/block_training.md).
│   │   ├── partition.py          # Grid, tree, and covisibility-graph training blocks.
│   │   ├── partition_test.py     # Splits, ownership, expansion, and frame assignment.
│   │   ├── workspaces.py         # One COLMAP workspace per block.
│   │   ├── workspaces_test.py    # The held-out split, the block model, and the links.
│   │   ├── merge.py              # Owned Gaussians carried into the scene frame and concatenated.
│   │   ├── merge_test.py         # Ownership, frames, and checkpoints.
│   │   ├── stitching.py          # Overlap stitching for the merge; not implemented yet.
│   │   └── stitching_test.py     # The pass-through until stitching lands.
│   ├── conftest.py               # Stub for triton.clients, whose submodule CI lacks.
│   ├── mapping_pipeline.py       # The four mapping stages end to end.
│   ├── export_records.py         # Registered cube faces rendered again into per-face image records.
│   ├── export_records_test.py    # The sampling check.
│   ├── image_records.py          # A workspace's image, mask, and depth records, and point colors.
│   ├── image_records_test.py     # Point colors averaged over observations.
│   ├── images_to_records.py      # An older workspace's image, mask, and depth files converted into records.
│   ├── images_to_records_test.py # JPEG bytes, GPS, focal length, masks, depths, and a redone interrupted conversion.
│   ├── image_selection.py        # Images training leaves out: sparse coverage, repeated views.
│   ├── image_selection_test.py   # Coverage, redundant views, and the dataset filter.
│   ├── gps.py                    # Capture GPS as face EXIF, UTM priors, and map alignment.
│   ├── gps_test.py               # Track parsing, the fit, and the alignment.
│   ├── mapping_pipeline_test.py  # Gravity levelling of the solved map.
│   ├── mapping_report.py         # Each mapping run's report: the map, its cameras, and the GPS accuracy.
│   ├── mapping_report_test.py    # Distortion in pixels, image counts, and GPS residuals.
│   ├── multi_camera_pipeline.py  # The mapping stages for one to four rigidly mounted cameras.
│   ├── multi_camera_database.py  # Image records to a rig database, grouped by timestamp.
│   ├── multi_camera_database_test.py # Time association, the rig, and refused cameras.
│   ├── remap_unregistered.py     # Images a mapping left out linked to its map, mapped again, and joined.
│   ├── remap_unregistered_test.py # Failed pairs dropped, and the backup before the map is replaced.
│   ├── join_parts.py             # Weakly linked parts of a map placed by their matches.
│   ├── join_parts_test.py        # A misplaced part, matches without agreement, and grouping.
│   ├── panorama_database.py      # Panorama video to cube-face records and a rig database.
│   ├── panorama_database_test.py # Image counts, decode commands, records, the database, and face orientation.
│   └── train_gsplat_with_masks.py # simple_trainer entrypoint; reads JobParameters.
├── scripts/
│   ├── run_pipeline.sh           # Host: the whole pipeline in one `docker run`.
│   ├── run_panorama_mapping.sh   # Container: stitch any INSV, cube-map mapping, image selection.
│   ├── run_multi_camera_mapping.sh # Container: map a multi-camera capture into <capture>/colmap.
│   ├── remap_unregistered.sh     # Container: link the images a mapping left out, and map again.
│   ├── docker_common.sh          # Shared helpers for the host-side scripts.
│   ├── gsplat_env.sh             # Container: activate the gsplat conda env.
│   ├── gsplat_train.sh           # Container: train a splat from a workspace.
│   ├── gsplat_train_blocks.sh    # Container: partition, blocks, merge.
│   ├── gsplat_train_workspaces.sh # Container: gsplat_train.sh on every workspace under a folder.
│   ├── insta360/
│   │   ├── insta360_run_stitch.sh   # Host: stitching on its own.
│   │   └── insta360_stitch_video.sh # Container: Insta360 capture to panorama video.
│   └── gsplat/
│       ├── gsplat_runs.sh        # Helpers: a run's final checkpoint and its scores.
│       ├── gsplat_segment.sh     # Container: person and sky masks when the parameters ask.
│       └── gsplat_depth.sh       # Container: VGGT-Omega depths when run_depth is set.
├── third_party/
│   ├── gsplat/                   # gsplat submodule (MapMindAI fork, adds masked rasterization).
│   └── EasyTensorRT/             # Triton server and clients for the features.
├── conftest.py                   # Puts the repo root on sys.path for the tests.
├── LICENSE                       # Apache 2.0, as gsplat.
├── pytest.ini                    # Points pytest at the tested packages.
└── README.md                     # Pipeline, Docker image, and usage overview.
```

Tests sit beside the module they cover, named `<module>_test.py`, and run in
CI on a slim Python image (see README).

Run tests in the CI Docker environment, not the host Python:

```bash
docker run --rm -v "$PWD":/workspace -w /workspace python:3.11-slim bash -c '
    pip install -r artifacts/requirements-test.txt
    bash common/proto/build.sh
    pytest -q'
```

## 1. Read the docs before starting a task

## 2. Update docs after changing code

## 3. Run the simplify skill before opening a PR

Once the diff is functionally complete, run /simplify. Apply the legitimate findings; note false positives in the PR summary.

## 4. Keep prose and comments concise

* Docs: tight prose. One sentence beats two. Cut hedges, cut narration, cut sentences that restate a heading.
* Code comments: add one only when a reader can't derive the why from the identifiers and structure. Skip comments that restate what the code does, narrate the task, or reference the PR / caller. One short line, not a docstring paragraph.

## 5. Destructive-action discipline

Follow the harness's default git-safety protocol (no force-push, git reset --hard, branch deletion, or --no-verify without explicit user confirmation this session). Repo-specific additions:

* Treat LFS-tracked files (`*.onnx`) as append-only unless the user asks for a rewrite — they're expensive to re-upload and easy to corrupt with `git add` on a host without LFS configured.
* Never commit or overwrite anything under `data/` unless the user explicitly asks — it holds local datasets/captures used for dev testing, not repo-managed content.

## 6. Scope discipline

* Broad reshuffles ship separately. A drive-by within the files you're already touching is fine; a sweep across unrelated packages is its own PR.
* No backwards-compatibility shims or feature flags for hypothetical callers. Change every call site in the same PR.
* Keep the codebase clean as you go. When you spot duplicated logic — same conversion, same math helper, same boilerplate block — hoist it into a shared helper in the same PR if the lift is small (a header, a single function). Refactor when it makes the diff smaller and cleaner; don't refactor for its own sake. The boundary: if the cleanup touches only the files you're already changing plus a new helper file, it's in scope; if it would ripple across unrelated packages, ship separately.

## 7. Prefer the simplest design that solves the concrete problem

Pick the design that solves only the requirement on the table. Don't add abstraction layers, configurable knobs, extra primitives, or extension points "in case we need them later." If a future requirement materializes, the design can grow then — when its actual constraints are known, not guessed.

When proposing or reviewing a design, drop the bullet that starts with "this also lets us…" or "leaves room for…". Two-tier mechanisms, pluggable backends, and speculative interfaces are debt: they widen the API surface, multiply test cases, and lock in assumptions that may turn out wrong. Pairs with §7 (no scope creep within a PR) and §5 (no narrative comments about hypothetical callers).

## 8. Name things fully; avoid abbreviations

Prefer the unabbreviated English word for packages, directories, modules, types, and class / struct / field names. Keep the short form only when it's already standard (src, docs, id, unit suffixes like `_ns` / `_ms`, well-known initialisms like `xml` / `json` / `url`, and domain terms already standard in SLAM literature like `imu`, `ikfom`, `esdf`, `jps`). When in doubt, spell it out — a name that makes sense on first read beats one that saves three characters.

## 9. Comparing training results

Generate the comparison with the report tool; don't write a new one:

```bash
python3 -m mapping.benchmark.report.comparison_report <workspace>        # every finished run in it
python3 -m mapping.benchmark.report.comparison_report <run> <run> [...]  # 2 to 8 chosen runs
```

* Run it from the repo root in the gsplat environment, or any Python with numpy, Pillow, PyYAML, and tensorboard. It needs no GPU.
* The page lands beside the runs in `comparison_<YYYYmmdd_HHMMSS>/index.html`. Read what it prints: runs it left out, and why.
* Never load the PLYs: they are gigabytes, often on a slow mount. Scores are in `<run>/stats/`, renders in `<run>/renders/` (ground truth left, render right).
* Take settings from the page or `cfg.yml`; `cfg.proto.txt` misses trainer flags.
* Only runs that differ in one setting show what that setting does. The depth and the code may also differ between dates: check `<run>.log`.
* See [doc/tools.md](doc/tools.md) for what the page holds.
