# Mapping a panorama capture

`mapping/mapping_pipeline.py` turns a stitched equirectangular video into a
cube-map COLMAP reconstruction that gsplat trains on directly. It runs
learned features, on a Triton inference server or in-process with ONNX Runtime,
and solves the scene with global SfM (GLOMAP):

1. **Cube-map rig database** — each sampled panorama frame is reprojected into
   90-degree-FOV pinhole cube faces and registered as one COLMAP frame of a
   single rig. The front face is the rig's reference sensor; every other face
   is mounted on it by a pure rotation, since all faces share the panorama's
   optical centre. Global SfM then solves one pose per panorama instead of one
   per face, with the faces' relative orientations held at their exact values.
   FFmpeg decodes the video on NVDEC when the GPU supports it, keeping frames on
   the GPU until the unsampled ones are dropped; an 8K HEVC video decodes about
   ten times faster than on the CPU, which it falls back to otherwise.
   No image files are written: each face goes into one record per cube face,
   `records/images/<face>.{data,index}` (`common/record/recorder.py`), as a
   `record.Image` holding its JPEG, its focal length in pixels, and its GPS fix
   when the video has one. The database lists the faces FFmpeg actually
   decoded, which a video's frame count only estimates.
2. **Feature extraction** — decoded from the records, SuperPoint keypoints and descriptors into the
   database's own tables, one SALAD place-recognition descriptor per image into
   a `global_features.npz` sidecar, which COLMAP's schema has nowhere to put.
   COLMAP types its descriptors table `uint8`, so the float descriptors are
   stored byte-reinterpreted under a learned-extractor tag. That is lossless
   and the mapper never reads the tag, but COLMAP's own matchers dispatch on
   it: this database is for this pipeline, not for `colmap matcher`. Detection
   runs on the face downscaled to 960 pixels and the keypoints are scaled back,
   so `--face-size` sets the stored resolution rather than the detector's. Each
   image keeps its 512 strongest detections, LightGlue's exported input size.
3. **Matching** — [LightGlue, FlexGlue, or both](#choosing-the-matcher) over two
   sets of candidate pairs: each image against the next `--num-sequential`
   images of the same cube face and video, and against its `--num-retrieval` nearest images by SALAD descriptor.
   Retrieval skips same-face images of the same video within
   `--num-retrieval-excluded` frames, which sequential matching already covers,
   so what it contributes is revisits of a place from elsewhere in the capture.
   It also skips images more than `--max-retrieval-distance` metres (default
   100) apart horizontally when both have GPS: they only look alike. Faces are matched only against
   themselves: 90-degree faces of one panorama do not overlap, and the rig, not
   a match, is what ties them together.
4. **Global mapping** — `pycolmap.global_mapping` into `sparse/0/`. The cube
   faces' intrinsics and rig mounting come from the reprojection rather than a
   calibration, so bundle adjustment holds both fixed. The solved map is then
   rotated so `+Z` is up: global SfM fixes the world frame on whichever image it
   starts from, but the rig is carried upright, so its own down axis is gravity
   and averaging that over the registered frames says which way the map leans.
   It is a rotation about the origin, so positions and scale are untouched.

A re-run picks up where the last one stopped through the first three stages:
the database is kept when it holds the requested number of sampled cube-face
images, its GPS priors are kept once written, extraction is skipped once the
sidecar is written, and matching skips the pairs the database already holds a
two-view geometry for. Global mapping always reruns, overwriting `sparse/`: it
is the cheap stage, and it is where levelling and GPS alignment happen, so
skipping it would leave a changed track or a changed alignment out of the saved
model. Database creation shows a progress bar for each video. A changed
sample count rebuilds the database and global-descriptor sidecar; stages 2 and
3 otherwise write into the same `database.db` that stage 1 builds.

## Choosing the matcher

`--matcher` selects what matches the SuperPoint keypoints: `lightglue` (the
default) compares their descriptors, `flexglue` ignores those and matches
through dense features of both images. Changing the matcher needs no new
extraction. `--match-threshold` overrides the matcher's default score threshold.

`--matcher merged` runs LightGlue, then FlexGlue on the pairs LightGlue leaves
with fewer than the 15 geometrically verified matches COLMAP needs, and keeps
whichever result verifies more. A wrong LightGlue result that still verifies 15
matches is kept, so FlexGlue does not get to correct it. Both use their default
thresholds. Where the FlexGlue models are missing, it logs a warning and matches
with LightGlue only.

Matching keeps the pairs `database.db` already holds, whichever matcher made
them. To compare matchers, use a workspace copied before its matching stage.

FlexGlue is the heavier model. It decodes the images again, keeps the features
of 256 of them in about 1 GB of memory, and sends 8 MB per pair to Triton, so a
remote server needs a fast network. At most 2 of its requests are on Triton at
once, whatever `--num-threads` is: the server runs one matcher, so more only
queue there.

## Serving the models

Without `--triton-url` or `TRITON_URL`, the pipeline runs the `superpoint`,
`lightglue` and/or `flexglue_*`, and `salad` ONNX models from
`third_party/EasyTensorRT/model_repository/` in-process with ONNX Runtime, on
CUDA when available. The submodule keeps them in Git LFS, so run
`git lfs pull` in it if they are pointers. Triton instead serves many clients at once and can use
TensorRT plans; it serves those models over gRPC from
[`third_party/EasyTensorRT`](https://github.com/MapMindAI/EasyTensorRT),
which ships both the model repository and the clients this repo wraps:

```
git submodule update --init third_party/EasyTensorRT
cd third_party/EasyTensorRT
docker run --gpus all --rm --name tritonserver -p 8011:8001 \
  -v "$(pwd)":/repo ghcr.io/mapmindai/tritonserver_amd64:latest \
  tritonserver --model-repository=/repo/model_repository
```

The submodule carries the model weights, so expect the checkout to be around
700 MB.

The submodule's own `run_server_onnx.sh` publishes Triton's standard gRPC port
8001, which is often already taken; the command above is that script with the
host side moved to 8011, which is what this repo defaults to. `run_server_trt.sh`
serves TensorRT plans instead, which it builds for your GPU on the first run
(slow the first time, faster afterwards).

The host-side scripts default `TRITON_URL` to `host.docker.internal:8011` and
map that name to the Docker host, so a server started as above needs no
configuration. Point `TRITON_URL` at `host:port` to use a server elsewhere.

## Running it

```
docker run -it --rm -v $(pwd):/workspace -w /workspace \
  --add-host host.docker.internal:host-gateway \
  ghcr.io/mapmindai/gaussiansplatting:latest \
  conda run --no-capture-output -n gsplat python3 -m mapping.mapping_pipeline \
    --workspace_path data/pano_mapping \
    --triton-url host.docker.internal:8011
```

`--workspace_path` contains the stitched MP4 videos and receives the
reconstruction. Every MP4 under it is sampled into one cube-map rig.
`--frame-rate` (frames/sec sampled from the video) defaults to 2, `--face-size`
(cube-face width/height in pixels) to a quarter of the video width — which
keeps the panorama's angular resolution — and `--faces` to all six. Drop `down`
to leave out the nadir, which mostly shows whoever is carrying the rig. The face
list must contain `front`, the rig's reference sensor. `--num-sequential`, `--num-retrieval`,
`--num-retrieval-excluded`, and `--max-retrieval-distance` tune pair selection, and `--matcher`
[selects LightGlue, FlexGlue, or both](#choosing-the-matcher); `--help` lists everything.

Inside the container, `scripts/run_panorama_mapping.sh <workspace> [output_size]
[mapping_pipeline flags...]` first stitches every INSV under the workspace to
an MP4 beside it (`output_size` defaults to `8000x4000`; existing MP4s at that
size are kept), then runs the mapping on the workspace, on Triton when
`TRITON_URL` is set and in-process otherwise. It runs `--stage database`,
`extraction`, `matching`, then `mapping`, each in a fresh process, then
[image selection](#leaving-images-out-of-training):

```
scripts/run_panorama_mapping.sh data/pano_mapping 4000x2000 --frame-rate 1
```

The workspace ends up holding `records/`, `database.db`,
`global_features.npz`, `sparse/0/`, and `excluded_images.txt`; point colours
come from the records. Segmentation, depth, and training read them too, and
write the masks and depths into `records/segmentations/` and `records/depths/`.

`record.Image.meta` holds optional `META` metadata; its optional `int64 timestamp`
is the capture time in Unix nanoseconds (UTC). Current writers leave it unset.

## Adding images the map left out

Global mapping keeps one connected set of images, so a video that no pair links
to the rest is missing from `sparse/0/`. Inside the container, after
`run_panorama_mapping.sh`:

```
scripts/remap_unregistered.sh data/pano_mapping --triton-url <host>:<port>
```

It matches each unregistered image with FlexGlue against its `--num-retrieval`
(default 3) most similar registered images by SALAD descriptor, of any face and
within `--max-retrieval-distance`, replacing earlier matches of those pairs that
failed verification. If any pair verifies, it reruns global mapping over all
matches, then places each added part against the old map.

Global mapping alone gets that placement wrong when a few dozen pairs link two
parts of thousands of images. So the step takes the linking matches whose
keypoints both have a 3D point, finds the scale, rotation, and position that at
least 15 distinct points agree on, and moves the part by them as one piece. A
part without such agreement is left out.

The placed map shows which images see the same scene, so a second pass matches
the `--num-overlap-pairs` (default 500, `0` disables it) untried pairs whose
images see most of each other's points from similar directions, spread over the
capture, and places the parts again with the links it finds. It adds links to a
placement; it cannot help when the first pass finds none.

The step then triangulates the whole map again and runs bundle adjustment with
every pose and point free, so the parts can still bend slightly; camera
intrinsics and the cube-face rig stay fixed.

Once a part is placed, it copies the old `sparse/` and `local_to_world.json` to
`sparse_backup_<time>/`, writes the joined map, and redoes the image selection;
otherwise the map is left as it is. Pass the `--frame-rate` mapping used. An
interrupted run can be started again. To add images to a map the step already
replaced, restore `sparse/` from the backup first.

GPS only aligns the finished map, so `horizontal_residual_rms_metres` in
`local_to_world.json` checks the placement: compare it with the backup's.
Run it before generating depths, whose scale follows the model.

## Leaving images out of training

`python3 -m mapping.image_selection <workspace>` reads `sparse/0/` and lists
the images training should skip in `<workspace>/excluded_images.txt`, one name
per line. An image is listed when:

* its triangulated points fill under `--min-point-coverage` (0.25) of an 8×8
  grid over it: an up face of sky whose only points sit on a building's edge.
  Raw point counts do not separate these, since clouds pass 100 points while a
  plain facade or tree can fall below that.
* an earlier kept image, in name order, sits within `--translation-factor`
  (0.002) of the scene scale and looks within `--rotation-degrees` (10) of it:
  a hovering or static camera, or a revisit of the same view.

`0` turns either check off. On `data/wuxi_chongansi_complete` (8052 faces) the
defaults list 1084: 524 up faces by coverage and no other face, and 97 hovering
frames' worth of every face. The trainer drops the listed images from both
splits when the file is present; delete it to train on every image.

## Exporting image records

`python3 -m mapping.export_records --workspace_path <workspace> --face-size N`
renders the cube faces again from the videos and writes the images `sparse/0/`
registered, in the database stage's record layout, into
`<workspace>/records_export/` (or `--output`). The rig poses hold at
any face size, since every size shares the panorama's centre and 90-degree
field of view. Pass the `--frame-rate` mapping used: the export exits when the
database's image count shows another sampling, which would pair names with the
wrong panoramas.

`python3 -m mapping.images_to_records --workspace_path <workspace>` converts an
older workspace's files into records: `images/<face>/*.jpg` into
`records/images/`, copying the JPEG bytes unchanged and each face's EXIF GPS,
and any `masks/` and `depths/` into `records/segmentations/` and
`records/depths/`. The files stay in place. `scripts/gsplat_train.sh` runs it
on a workspace with `sparse/` and `images/` but no `records/`.

## Georeferencing with the capture's GPS

The database stage reads each video's DJI SRT beside it (same basename) or,
failing that, the matching Insta360 LRV under the workspace, interpolated to
each frame's time, and writes it into each face's record and the position priors.
The mapping stage reads the track back from the front face's record, or from the
SRT or LRV for faces written without GPS. The camera number may differ between
the MP4 and LRV:

```
VID_20260904_155849_00_009.mp4
LRV_20260904_155849_01_009.lrv
```

Videos with no image GPS, SRT, or matching LRV still reconstruct without GPS
priors or map alignment.

DJI writes a WGS84 fix per video frame into the SRT; Insta360 writes about one a
second into LRV telemetry. Each fix is projected into the capture's UTM zone and written to `database.db` as a COLMAP
position prior, one per image -- every face of a panorama shares its optical
centre, so they share its position. Matching reads those priors to limit how far
apart retrieval pairs are, but the map is not solved with them:
`pycolmap.global_mapping` reads pose priors only for their gravity, and the
position-prior bundle adjuster belongs to the incremental mapper. What
georeferences the map is the fit below.

The solved map is then levelled to gravity as usual and fitted to the track for
scale, heading and position. That fit is restricted to a turn about the vertical
so it cannot undo the levelling: a track's altitudes wander over ten metres
where its horizontal fixes are good to a few, so the rig's own gravity is the
better vertical. The worst-fitting frames are dropped and the fit repeated once.
GPS positions must span at least 10 m horizontally; otherwise, as for an indoor
capture with stationary fixes, the map stays unaligned.

The result is metric, +Z up, and centred on the map's own middle, so it stays
near the origin whatever UTM zone it came from. `local_to_world.json` records
the way back:

```json
{
  "epsg": 32649,
  "crs": "WGS 84 / UTM zone 49N",
  "scale": 1.0,
  "rotation_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
  "translation": [758056.17, 2521539.32, 39.79],
  "frames_aligned": 13,
  "horizontal_residual_rms_metres": 5.59,
  "gps_source": "data/LRV_xxx.lrv"
}
```

Adding the coordinates in `translation` to a point in `sparse/0/` puts it back
in that EPSG. `horizontal_residual_rms_metres` is how well the track and the
map agreed: metres on a capture whose GPS only covers part of the run, tens of
centimetres on a clean one. The map is left alone, unaligned, when fewer than
three frames have both a pose and a fix.

The file stays in the mapping workspace: a trained model is in the `sparse/0/`
frame, and the file puts it back in world coordinates.

`scripts/run_pipeline.sh` runs this stage between stitching and training as part
of the whole pipeline, passing `TRITON_URL` through to it.
