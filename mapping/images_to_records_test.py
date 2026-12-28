import numpy as np
import pytest
from PIL import ExifTags, Image

from common.proto import record_pb2
from common.record.recorder import RecordReader
from mapping.depth.depth_maps import depth_map_from_message
from mapping.image_records import (
    decode,
    decode_mask,
    depth_records,
    image_record_path,
    segmentation_records,
)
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


def test_convert_workspace_carries_masks_depths_and_the_fusion_summary(tmp_path):
    (tmp_path / "masks/front").mkdir(parents=True)
    mask = np.array([[0, 255]], dtype=np.uint8)
    Image.fromarray(mask).save(tmp_path / "masks/front/000000.jpg.png")
    (tmp_path / "depths/front").mkdir(parents=True)
    np.savez(tmp_path / "depths/front/000000.jpg.npz", depth=np.full((2, 2), 3.0, np.float16),
             confidence=np.full((2, 2), 20, np.uint8), scale=np.float64(1.5))
    np.savez(tmp_path / "depths/front/000001.jpg.npz", depth=np.zeros((0, 0), np.float16),
             confidence=np.zeros((0, 0), np.uint8), scale=np.float64(np.nan))
    (tmp_path / "depths/fusion.json").write_text("{}")

    convert_workspace(tmp_path)

    with segmentation_records(tmp_path / "records") as masks:
        assert decode_mask(masks.read("front/000000.jpg")).tolist() == [[False, True]]
    with depth_records(tmp_path / "records") as depths:
        depth = depth_map_from_message(depths.read("front/000000.jpg"))
        assert depth.depth.tolist() == [[3.0, 3.0], [3.0, 3.0]] and depth.scale == 1.5
        assert depth_map_from_message(depths.read("front/000001.jpg")) is None
    assert (tmp_path / "records/depths/fusion.json").read_text() == "{}"


def test_convert_workspace_refuses_a_workspace_without_files(tmp_path):
    with pytest.raises(SystemExit):
        convert_workspace(tmp_path)


def test_convert_workspace_redoes_an_interrupted_conversion(tmp_path):
    write_face(tmp_path / "images/front/000000.jpg")
    (tmp_path / ".records_converting/images").mkdir(parents=True)
    (tmp_path / ".records_converting/images/stale.data").write_bytes(b"partial")

    convert_workspace(tmp_path)

    assert not (tmp_path / ".records_converting").exists()
    assert not (tmp_path / "records/images/stale.data").exists()
    with RecordReader(image_record_path(tmp_path / "records", "front"), record_pb2.Image) as record:
        assert record.names() == ["front/000000.jpg"]
