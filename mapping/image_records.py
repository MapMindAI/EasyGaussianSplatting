"""A workspace's records, one per cube face and kind under records/: the
images the database stage writes in place of image files, and the training
masks (segmentations/) and depths (depths/) derived from them."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common.proto import record_pb2
from common.record.face_records import FaceRecords

RECORDS_DIRECTORY = "records"
IMAGES = "images"
SEGMENTATIONS = "segmentations"
DEPTHS = "depths"


def image_record_path(records_path, face):
    return Path(records_path) / IMAGES / face


def image_records(records_path):
    return FaceRecords(Path(records_path) / IMAGES, record_pb2.Image)


def segmentation_records(records_path):
    return FaceRecords(Path(records_path) / SEGMENTATIONS, record_pb2.Segmentation)


def depth_records(records_path):
    return FaceRecords(Path(records_path) / DEPTHS, record_pb2.Depth)


def image_message(jpeg, focal_length, fix):
    """A record Image of one face, with the GPS `fix` when there is one."""
    image = record_pb2.Image(jpeg=jpeg, focal_length_pixels=focal_length)
    if fix is not None:
        image.gps.CopyFrom(
            record_pb2.GpsFix(latitude=fix.latitude, longitude=fix.longitude, altitude=fix.altitude)
        )
    return image


def decode(image):
    """An Image message's JPEG as a BGR array."""
    return cv2.imdecode(np.frombuffer(image.jpeg, np.uint8), cv2.IMREAD_COLOR)


def encode(image_bgr):
    """A BGR array as an Image message's JPEG."""
    encoded, jpeg = cv2.imencode(".jpg", image_bgr)
    if not encoded:
        raise RuntimeError("Could not encode an image")
    return jpeg.tobytes()


def segmentation_message(training_mask):
    """A uint8 training mask, 255 where training looks, as a Segmentation."""
    return record_pb2.Segmentation(mask_png=cv2.imencode(".png", training_mask)[1].tobytes())


def decode_mask(segmentation):
    """A Segmentation's training mask as a bool array, True where training looks."""
    return cv2.imdecode(np.frombuffer(segmentation.mask_png, np.uint8), cv2.IMREAD_GRAYSCALE) > 127


def _observed_colors(image, records):
    """The point ids `image` observes and their bilinear RGB samples."""
    observations = [point for point in image.points2D if point.has_point3D()]
    if not observations:
        return np.empty(0, np.int64), np.empty((0, 3))
    bgr = decode(records.read(image.name))
    # COLMAP puts the upper-left pixel's centre at (0.5, 0.5).
    xy = np.array([point.xy for point in observations], dtype=np.float32) - 0.5
    colors = cv2.remap(
        bgr, xy[:, None, 0], xy[:, None, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[:, 0, ::-1]
    return np.array([point.point3D_id for point in observations]), colors.astype(np.float64)


def point_colors(reconstruction, records):
    """Sets each 3D point's color to the mean of its observations' pixels,
    sampled bilinearly as COLMAP's ExtractColorsForAllImages does from files."""
    images = [image for image in reconstruction.images.values() if image.has_pose]
    # cv2 releases the GIL, so the images decode in parallel.
    with ThreadPoolExecutor() as pool:
        observed = list(pool.map(lambda image: _observed_colors(image, records), images))
    if not observed:
        return
    point_ids, point_index = np.unique(
        np.concatenate([ids for ids, _ in observed]), return_inverse=True
    )
    sums = np.zeros((len(point_ids), 3))
    np.add.at(sums, point_index, np.concatenate([colors for _, colors in observed]))
    counts = np.bincount(point_index, minlength=len(point_ids))[:, None]
    for point3D_id, color in zip(point_ids, np.rint(sums / counts).astype(np.uint8)):
        reconstruction.point3D(int(point3D_id)).color = color
