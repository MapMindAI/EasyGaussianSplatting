from pathlib import Path

import cv2
import numpy as np
import pycolmap
import pytest

from common.proto import record_pb2
from common.record.recorder import RecordReader, index_path
from mapping import export_records, panorama_database
from mapping.gps import GpsFix
from mapping.panorama_database import SampledVideo, build_remap, render_face


def panoramas(count):
    generator = np.random.default_rng(0)
    return [generator.integers(0, 256, (32, 64, 3), dtype=np.uint8) for _ in range(count)]


def test_exports_only_registered_images_with_focal_length_and_gps(tmp_path, monkeypatch):
    frames = {"first.mp4": panoramas(2), "second.mp4": panoramas(1)}
    monkeypatch.setattr(
        panorama_database, "iter_panorama_frames", lambda path, frame_rate: iter(frames[path.name])
    )
    # third.mp4 has no frames to decode: none of its panoramas registered.
    videos = [
        SampledVideo(Path("first.mp4"), 0, 2, 0.5),
        SampledVideo(Path("second.mp4"), 2, 3, 0.5),
        SampledVideo(Path("third.mp4"), 3, 4, 0.5),
    ]
    names = {"front/000000.jpg", "front/000002.jpg", "right/000001.jpg"}
    fix = GpsFix(0.5, 1.0, 2.0, 3.0)

    written = export_records.export_images(videos, 2.0, 16, names, {1: fix}, tmp_path)

    assert written == 3
    with RecordReader(tmp_path / "images" / "front", record_pb2.Image) as front:
        assert front.names() == ["front/000000.jpg", "front/000002.jpg"]
        image = front.read("front/000002.jpg")
        assert image.focal_length_pixels == 8 and not image.HasField("gps")
        assert image.jpeg == render_face(frames["second.mp4"][0], build_remap("front", 16, 64, 32))
        decoded = cv2.imdecode(np.frombuffer(image.jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == (16, 16, 3)
    with RecordReader(tmp_path / "images" / "right", record_pb2.Image) as right:
        assert right.names() == ["right/000001.jpg"]
        gps = right.read("right/000001.jpg").gps
        assert (gps.latitude, gps.longitude, gps.altitude) == (1.0, 2.0, 3.0)


def test_failed_decode_leaves_no_index(tmp_path, monkeypatch):
    def failing(path, frame_rate):
        yield panoramas(1)[0]
        raise SystemExit("FFmpeg failed")

    monkeypatch.setattr(panorama_database, "iter_panorama_frames", failing)
    with pytest.raises(SystemExit):
        export_records.export_images(
            [SampledVideo(Path("a.mp4"), 0, 2, 0.5)], 2.0, 16,
            {"front/000000.jpg"}, {}, tmp_path,
        )
    assert not index_path(tmp_path / "images" / "front").exists()


def test_check_sampling_refuses_another_frame_rate(tmp_path):
    database_path = tmp_path / "database.db"
    with pycolmap.Database.open(database_path) as database:
        for camera_id in (1, 2):
            database.write_camera(
                pycolmap.Camera.create_from_model_name(camera_id, "PINHOLE", 8, 16, 16),
                use_camera_id=True,
            )
        for image_id in range(1, 5):
            database.write_image(
                pycolmap.Image(name=f"{image_id}.jpg", camera_id=1 + image_id % 2, image_id=image_id),
                use_image_id=True,
            )

    export_records.check_sampling(database_path, [SampledVideo(Path("a.mp4"), 0, 2, 0.5)])
    with pytest.raises(SystemExit):
        export_records.check_sampling(database_path, [SampledVideo(Path("a.mp4"), 0, 3, 0.5)])
