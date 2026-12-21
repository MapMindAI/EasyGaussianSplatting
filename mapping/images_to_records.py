#!/usr/bin/env python3
"""Convert an older workspace's images/<face>/*.jpg into the per-face image
records the database stage now writes, carrying each JPEG's EXIF GPS over.

The JPEG bytes are copied unchanged, so features and colors stay the same.
The image files are left in place.
"""

import argparse
import io
from pathlib import Path

from PIL import ExifTags, Image
from tqdm import tqdm

from common.proto import record_pb2
from common.record.recorder import RecordWriter

from .image_records import RECORDS_DIRECTORY, image_message, image_record_path
from .panorama_database import face_focal_length, image_name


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


def convert_workspace(workspace_path):
    face_directories = sorted(path for path in (workspace_path / "images").iterdir() if path.is_dir())
    if not face_directories:
        raise SystemExit(f"{workspace_path / 'images'} holds no face directories")
    records_path = workspace_path / RECORDS_DIRECTORY
    for face_directory in face_directories:
        count = convert_face(face_directory, image_record_path(records_path, face_directory.name))
        print(f"{face_directory.name}: {count} images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace_path", required=True, type=Path,
                        help="workspace holding images/<face>/*.jpg")
    convert_workspace(parser.parse_args().workspace_path)


if __name__ == "__main__":
    main()
