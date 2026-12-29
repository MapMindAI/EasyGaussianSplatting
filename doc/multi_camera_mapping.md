# Mapping a multi-camera capture

`mapping/multi_camera_pipeline.py` reconstructs a capture of one to four rigidly
mounted cameras from its image records. It shares features, matching, and global
mapping with the [panorama pipeline](panorama_mapping.md), whose models and
matching flags apply unchanged.

## Input

```text
<capture>/records/images/
├── front.data, front.index      # Required: the rig's reference camera.
├── left.data, left.index        # Any of right, back, left, up, down.
└── trajectory.json              # Optional GPS, for the scale.
```

Each record holds `record.Image` messages named `<camera>/<number>.jpg`, with
`meta.timestamp` and `focal_length_pixels` set. `trajectory.json` lists fixes as
`{"timestamp", "latitude", "longitude", "altitude"}`, on the images' clock in
Unix nanoseconds.

## Running it

Inside the container:

```
scripts/run_multi_camera_mapping.sh <capture> --triton-url <host>:<port>
```

`--stage` runs `database`, `extraction`, `matching`, `mapping`, or `undistortion`
alone. A re-run resumes as the panorama pipeline does; global mapping and
undistortion always rerun.

The output lands in `<capture>/colmap/`: `database.db`, `global_features.npz`,
`sparse/0/`, `mapping_report.md`, and `local_to_world.json` when GPS aligned the map. Its `records` is a
link to the capture's, which makes the directory a workspace for the later tools.

## How it works

1. **Rig database.** Every front image starts a frame. Each other camera's image
   joins the front image nearest in time if they are under 50 ms apart; otherwise
   it is left out of the database, as is the further of two images nearest to the
   same front image.
   Cameras are `FULL_OPENCV`, starting from the records' focal length, a centred
   principal point, and no distortion.
2. **Extraction and matching**, as for a panorama. Images are matched in sequence
   within a camera, and by retrieval across all of them.
3. **Global mapping** with fixed intrinsics. The cameras' mounting starts at the
   orientation their name gives, such as 90° to the right with no offset, and is
   refined. Without that start the mapper finds no model on the example
   capture, as few matches link the cameras directly.
4. **Final bundle adjustment** of poses, points, mounting, and all intrinsics.
   Freeing the intrinsics during global mapping instead lost 44% of the
   observations on the example capture and misplaced a frame.
5. **Scale.** The map is levelled by the front camera's down axis, then scaled,
   turned about the vertical, and placed by the GPS track, as in
   [Georeferencing](panorama_mapping.md#georeferencing-with-the-captures-gps).
   Without a usable track, the scale is arbitrary.

A front camera mounted with a pitch tilts the levelled map by that pitch.

## The report

Every mapping run writes `mapping_report.md`, replacing the last run's:

* **Map**: images and frames mapped, points, observations, track length, and
  reprojection error.
* **Cameras**: images recorded, kept in the database, and mapped; the solved
  intrinsics and mounting; and the distortion. Distortion is measured in pixels
  from the best-fitting pinhole camera, as `FULL_OPENCV`'s coefficients largely
  cancel each other and say little on their own. The largest value sits in the
  corners, where few keypoints constrain it.
* **GPS accuracy**: the horizontal distance between the map and the track over all
  frames with a fix. An RMS far above the median means part of the track is off,
  as GPS is indoors; the fit leaves out the worst frames, but these figures
  count them.

On the example capture the front, right, and back cameras differ from a pinhole
by 1.1 to 1.4 px on average within 450 px of the image centre, and fits to either
half of the capture agree to 0.4 px. The left camera's 0.6 px is close to that noise.

## Undistorted images and training

gsplat's loader does not read `FULL_OPENCV` cameras, so the last stage undistorts
the mapped images:

```text
<capture>/
├── records_undistorted/
│   ├── images/              # One record per camera, names, timestamps, and GPS kept.
│   └── sparse/0/            # The same map with PINHOLE cameras and moved keypoints.
└── colmap_undistorted/      # Links to both, the workspace to train on.
```

```
scripts/gsplat_train.sh <capture>/colmap_undistorted
```

Images keep their size and get no blank border: each shows the largest upright
rectangle its distorted image fills, which makes the horizontal and vertical focal
lengths differ slightly. `--stage undistortion` redoes the stage alone, for an existing
map. Mapping again changes the cameras and the scale, so delete
`records_undistorted/segmentations/` and `depths/`, and
`colmap_undistorted/depth_points.ply`, to make those again too; the stage warns
about the first two.
