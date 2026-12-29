"""Build a COLMAP rig database from the image records of a multi-camera capture.

The front camera is the rig's reference sensor. Every other camera is mounted
on it at a nominal orientation, which mapping refines, and its images join the
front image nearest in time.
"""
import sys
from collections import Counter

import numpy as np
import pycolmap
from pycolmap import logging

from common.record.face_records import face_of

from .image_records import RECORDS_DIRECTORY, decode, image_records
from .panorama_database import FACE_AXES, REFERENCE_FACE, write_rig_database
from .triton.extraction import GLOBAL_FEATURES_FILENAME

# Images further apart than this do not share a rig pose.
MAX_TIME_DIFFERENCE_NS = 50_000_000


def nearest_in_time(reference_timestamps, timestamps):
    """The index into `timestamps` that belongs to each reference index, for the
    pairs under MAX_TIME_DIFFERENCE_NS apart. An image joins only its nearest
    reference, and a reference keeps only its nearest image."""
    reference_timestamps = np.asarray(reference_timestamps, dtype=np.int64)
    nearest = {}
    for index, timestamp in enumerate(timestamps):
        differences = np.abs(reference_timestamps - timestamp)
        reference = int(np.argmin(differences))
        difference = int(differences[reference])
        if difference < MAX_TIME_DIFFERENCE_NS and (
            reference not in nearest or difference < nearest[reference][0]
        ):
            nearest[reference] = (difference, index)
    return {reference: index for reference, (_, index) in nearest.items()}


def full_opencv_camera(camera_id, focal_length, width, height):
    """An undistorted FULL_OPENCV camera, for mapping to refine."""
    camera = pycolmap.Camera.create_from_model_name(
        camera_id, "FULL_OPENCV", focal_length, width, height
    )
    camera.has_prior_focal_length = True
    return camera


def read_images(records):
    """Each camera's (timestamp, name) pairs in capture order, reference camera
    first, and its FULL_OPENCV camera."""
    names = {}
    for name in records.names():
        names.setdefault(face_of(name), []).append(name)
    if REFERENCE_FACE not in names:
        sys.exit(f"The records hold no '{REFERENCE_FACE}' camera, the rig's reference sensor")
    if unknown := set(names) - set(FACE_AXES):
        sys.exit(f"Unknown camera(s): {', '.join(sorted(unknown))}; "
                 f"expected {', '.join(FACE_AXES)}")

    images, cameras = {}, {}
    for camera_id, camera_name in enumerate(
        (name for name in FACE_AXES if name in names), start=1
    ):
        images[camera_name] = []
        for name in names[camera_name]:
            message = records.read(name)
            if not message.meta.HasField("timestamp"):
                sys.exit(f"{name} has no timestamp")
            images[camera_name].append((message.meta.timestamp, name))
        images[camera_name].sort()
        if not message.HasField("focal_length_pixels"):
            sys.exit(f"{name} has no focal length")
        height, width = decode(message).shape[:2]
        cameras[camera_name] = full_opencv_camera(
            camera_id, message.focal_length_pixels, width, height
        )
    return images, cameras


def group_frames(images):
    """One {camera name: image name} per reference image, in capture order,
    from `read_images`' images."""
    reference_timestamps = [timestamp for timestamp, _ in images[REFERENCE_FACE]]
    frames = [{REFERENCE_FACE: name} for _, name in images[REFERENCE_FACE]]
    for camera_name, camera_images in images.items():
        if camera_name == REFERENCE_FACE:
            continue
        matched = nearest_in_time(
            reference_timestamps, [timestamp for timestamp, _ in camera_images]
        )
        for reference, index in matched.items():
            frames[reference][camera_name] = camera_images[index][1]
        logging.info(f"{camera_name}: dropped {len(camera_images) - len(matched)} of "
                     f"{len(camera_images)} images without a {REFERENCE_FACE} image in time")
    return frames


def build_database(workspace_path):
    """Writes `<workspace_path>/database.db` from its image records: one
    FULL_OPENCV camera per record, the rig holding them, and one frame per
    front image. A complete database is kept, as later stages write into it."""
    database_path = workspace_path / "database.db"
    with image_records(workspace_path / RECORDS_DIRECTORY) as records:
        images, cameras = read_images(records)
    frames = group_frames(images)
    num_images = sum(map(len, frames))
    if database_path.exists():
        with pycolmap.Database.open(database_path) as database:
            if database.num_images() == num_images:
                logging.info(f"{database_path} already holds images, keeping it")
                return
        database_path.unlink()
    (workspace_path / GLOBAL_FEATURES_FILENAME).unlink(missing_ok=True)
    write_rig_database(database_path, cameras, dict(enumerate(frames, start=1)))
    sizes = Counter(map(len, frames))
    logging.info(f"Registered {num_images} images in {len(frames)} frames; frames by "
                 f"number of cameras: {dict(sorted(sizes.items()))}")
