import numpy as np
import pytest
from PIL import ExifTags, Image

from common.proto import record_pb2
from common.record.recorder import RecordReader
from mapping.image_records import decode, image_record_path
from mapping.images_to_records import convert_workspace


def write_face(path, fix=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if fix is not None:
        latitude, longitude, altitude = fix
        exif[ExifTags.IFD.GPSInfo] = {
            ExifTags.GPS.GPSLatitudeRef: "S",
            ExifTags.GPS.GPSLatitude: (float(int(-latitude)), 30.0, 0.0),
            ExifTags.GPS.GPSLongitudeRef: "E",
            ExifTags.GPS.GPSLongitude: (float(int(longitude)), 15.0, 0.0),
            ExifTags.GPS.GPSAltitudeRef: b"\x01",
            ExifTags.GPS.GPSAltitude: float(-altitude),
        }
    Image.fromarray(np.full((16, 16, 3), 200, np.uint8)).save(path, exif=exif)


def test_convert_workspace_copies_jpegs_with_gps_and_focal_length(tmp_path):
    write_face(tmp_path / "images/front/000000.jpg", fix=(-12.5, 3.25, -4.0))
    write_face(tmp_path / "images/front/000001.jpg")
    write_face(tmp_path / "images/up/000000.jpg")

    convert_workspace(tmp_path)

    with RecordReader(image_record_path(tmp_path / "records", "front"), record_pb2.Image) as record:
        assert record.names() == ["front/000000.jpg", "front/000001.jpg"]
        first = record.read("front/000000.jpg")
        assert first.jpeg == (tmp_path / "images/front/000000.jpg").read_bytes()
        assert first.focal_length_pixels == 8.0
        assert (first.gps.latitude, first.gps.longitude) == pytest.approx((-12.5, 3.25))
        assert first.gps.altitude == pytest.approx(-4.0)
        assert not record.read("front/000001.jpg").HasField("gps")
        assert decode(first).shape == (16, 16, 3)
    with RecordReader(image_record_path(tmp_path / "records", "up"), record_pb2.Image) as record:
        assert record.names() == ["up/000000.jpg"]


def test_convert_workspace_refuses_a_workspace_without_faces(tmp_path):
    (tmp_path / "images").mkdir()
    with pytest.raises(SystemExit):
        convert_workspace(tmp_path)
