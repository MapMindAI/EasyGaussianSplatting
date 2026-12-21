#!/usr/bin/env python3
"""Convert an older workspace's image, mask, and depth files into the per-face
records under records/ the stages now write (mapping/image_records.py).

images/<face>/*.jpg carry their EXIF GPS over, and masks/<image_name>.png
their PNG, both bytes unchanged, so features, colors, and masks stay the same;
depths/<image_name>.npz carry their depth and the fusion summary. The files
are left in place. A new records/ is written under another name and renamed
when complete, so an interrupted conversion is redone rather than taken as done.
"""

import argparse
import io
import shutil
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image
from tqdm import tqdm

from common.proto import record_pb2
from common.record.face_records import FaceRecordWriter
from common.record.recorder import RecordWriter

from .depth.cross_view_fusion import SUMMARY_NAME
from .depth.depth_maps import CONFIDENCE_STEP, DepthMap, depth_message
from .image_records import (
    DEPTHS,
    RECORDS_DIRECTORY,
    SEGMENTATIONS,
    image_message,
    image_record_path,
)
from .panorama_database import face_focal_length, image_name


DEPTH_SUFFIX = ".npz"


def load_depth_map(path):
    """A depth file as a DepthMap, or None for an image without depth."""
    with np.load(path) as stored:
        if stored["depth"].size == 0:
            return None
        return DepthMap(
            stored["depth"].astype(np.float32),
            stored["confidence"] * np.float32(CONFIDENCE_STEP),
            float(stored["scale"]),
        )


def _degrees(degrees_minutes_seconds, reference, negative_reference):
    degrees, minutes, seconds = (float(value) for value in degrees_minutes_seconds)
    value = degrees + minutes / 60 + seconds / 3600
    return -value if reference == negative_reference else value


def exif_fix(image):
    """The GPS fix in a PIL image's EXIF, or None."""
    gps = image.getexif().get_ifd(ExifTags.IFD.GPSInfo)
    if ExifTags.GPS.GPSLatitude not in gps or ExifTags.GPS.GPSLongitude not in gps:
        return None
    altitude = float(gps.get(ExifTags.GPS.GPSAltitude, 0.0))
    if gps.get(ExifTags.GPS.GPSAltitudeRef) in (1, b"\x01"):
        altitude = -altitude
    return record_pb2.GpsFix(
        latitude=_degrees(gps[ExifTags.GPS.GPSLatitude], gps.get(ExifTags.GPS.GPSLatitudeRef), "S"),
        longitude=_degrees(gps[ExifTags.GPS.GPSLongitude], gps.get(ExifTags.GPS.GPSLongitudeRef), "W"),
        altitude=altitude,
    )


def convert_face(face_directory, record_path):
    """Writes every JPEG in `face_directory` into the record at `record_path`,
    named as the database stage names them; returns the number written."""
    paths = sorted(face_directory.glob("*.jpg"))
    with RecordWriter(record_path) as writer:
        for path in tqdm(paths, desc=face_directory.name, unit="image"):
            jpeg = path.read_bytes()
            with Image.open(io.BytesIO(jpeg)) as image:
                # Cube faces span 90 degrees, so the focal length follows from the width.
                message = image_message(jpeg, face_focal_length(image.width), exif_fix(image))
            writer.write(image_name(face_directory.name, int(path.stem)), message)
    return len(paths)


def convert_files(directory, suffix, record_directory, message):
    """Writes each "<image_name><suffix>" file under `directory` as
    `message(path)` into the face records under `record_directory`; returns
    the number written."""
    paths = sorted(directory.glob(f"*/*{suffix}"))
    with FaceRecordWriter(record_directory) as writer:
        for path in tqdm(paths, desc=directory.name, unit="file"):
            writer.write(path.relative_to(directory).as_posix().removesuffix(suffix), message(path))
    return len(paths)


def convert_workspace(workspace_path):
    final_records_path = workspace_path / RECORDS_DIRECTORY
    records_path = final_records_path
    if not final_records_path.exists():
        records_path = workspace_path / f".{RECORDS_DIRECTORY}_converting"
        shutil.rmtree(records_path, ignore_errors=True)
        records_path.mkdir()
    image_directory, mask_directory, depth_directory = (
        workspace_path / name for name in ("images", "masks", "depths")
    )
    if not any(directory.is_dir() for directory in (image_directory, mask_directory, depth_directory)):
        raise SystemExit(f"{workspace_path} holds no images/, masks/, or depths/")
    if image_directory.is_dir():
        for face_directory in sorted(path for path in image_directory.iterdir() if path.is_dir()):
            count = convert_face(face_directory, image_record_path(records_path, face_directory.name))
            print(f"{face_directory.name}: {count} images")
    if mask_directory.is_dir():
        count = convert_files(mask_directory, ".png", records_path / SEGMENTATIONS,
                              lambda path: record_pb2.Segmentation(mask_png=path.read_bytes()))
        print(f"{count} masks")
    if depth_directory.is_dir():
        count = convert_files(depth_directory, DEPTH_SUFFIX, records_path / DEPTHS,
                              lambda path: depth_message(load_depth_map(path)))
        if (depth_directory / SUMMARY_NAME).exists():
            shutil.copy(depth_directory / SUMMARY_NAME, records_path / DEPTHS / SUMMARY_NAME)
        print(f"{count} depths")
    records_path.rename(final_records_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace_path", required=True, type=Path,
                        help="workspace holding images/, masks/, or depths/")
    convert_workspace(parser.parse_args().workspace_path)


if __name__ == "__main__":
    main()
