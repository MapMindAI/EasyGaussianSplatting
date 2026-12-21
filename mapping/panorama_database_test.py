from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pycolmap
import pytest

from common.proto import record_pb2
from common.record.recorder import RecordReader, index_path
from mapping import panorama_database
from mapping.gps import GpsFix
from mapping.image_records import decode, image_record_path, image_records
from mapping.panorama_database import SampledVideo, expected_image_count


def test_expected_image_count_uses_all_sampled_frames_and_faces():
    videos = [
        SampledVideo(Path("first.mp4"), 0, 4, 0.5),
        SampledVideo(Path("second.mp4"), 4, 7, 0.5),
    ]

    assert expected_image_count(videos, ("front", "right", "up")) == 21


def test_cuda_decoding_selects_on_the_gpu_before_downloading():
    command = panorama_database.decode_command("pano.mp4", 15, "yuv420p10le", use_cuda=True)

    assert command[command.index("-hwaccel_output_format") + 1] == "cuda"
    assert command[command.index("-vf") + 1] == (
        "select=not(mod(n\\,15)),hwdownload,format=p010le"
    )
    assert command[-5:] == ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]


def test_cpu_decoding_only_selects():
    command = panorama_database.decode_command("pano.mp4", 15, "yuv420p", use_cuda=False)

    assert "-hwaccel" not in command
    assert command[command.index("-vf") + 1] == "select=not(mod(n\\,15))"


def test_the_cuda_probe_decodes_one_frame_on_the_gpu(monkeypatch):
    commands = []
    monkeypatch.setattr(
        panorama_database.subprocess, "run",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )

    assert panorama_database.cuda_decodes("pano.mp4", 15, "yuv420p")
    command = commands[0]
    assert command[command.index("-frames:v") + 1] == "1"
    assert command[command.index("-hwaccel_output_format") + 1] == "cuda"


def panoramas(count):
    generator = np.random.default_rng(0)
    return [generator.integers(0, 256, (32, 64, 3), dtype=np.uint8) for _ in range(count)]


def test_writes_only_the_named_images_with_focal_length_and_gps(tmp_path, monkeypatch):
    frames = {"first.mp4": panoramas(2), "second.mp4": panoramas(1)}
    monkeypatch.setattr(
        panorama_database, "iter_panorama_frames", lambda path, frame_rate: iter(frames[path.name])
    )
    # third.mp4 has no frames to decode: none of its panoramas is named.
    videos = [
        SampledVideo(Path("first.mp4"), 0, 2, 0.5),
        SampledVideo(Path("second.mp4"), 2, 3, 0.5),
        SampledVideo(Path("third.mp4"), 3, 4, 0.5),
    ]
    names = {"front/000000.jpg", "front/000002.jpg", "right/000001.jpg"}
    fix = GpsFix(0.5, 1.0, 2.0, 3.0)

    written = panorama_database.write_image_records(videos, 2.0, 16, names, {1: fix}, tmp_path)

    assert written == ["front/000000.jpg", "right/000001.jpg", "front/000002.jpg"]
    with RecordReader(image_record_path(tmp_path, "front"), record_pb2.Image) as front:
        assert front.names() == ["front/000000.jpg", "front/000002.jpg"]
    with image_records(tmp_path) as records:
        image = records.read("front/000002.jpg")
        assert image.focal_length_pixels == 8 and not image.HasField("gps")
        remap = panorama_database.build_remap("front", 16, 64, 32)
        assert image.jpeg == panorama_database.render_face(frames["second.mp4"][0], remap)
        assert decode(image).shape == (16, 16, 3)
        gps = records.read("right/000001.jpg").gps
        assert (gps.latitude, gps.longitude, gps.altitude) == (1.0, 2.0, 3.0)


def test_failed_decode_leaves_no_index(tmp_path, monkeypatch):
    def failing(path, frame_rate):
        yield panoramas(1)[0]
        raise SystemExit("FFmpeg failed")

    monkeypatch.setattr(panorama_database, "iter_panorama_frames", failing)
    with pytest.raises(SystemExit):
        panorama_database.write_image_records(
            [SampledVideo(Path("a.mp4"), 0, 2, 0.5)], 2.0, 16, {"front/000000.jpg"}, {}, tmp_path,
        )
    assert not index_path(image_record_path(tmp_path, "front")).exists()


def test_database_lists_the_decoded_faces_as_rig_frames(tmp_path, monkeypatch):
    # The frame count promised three panoramas; FFmpeg decoded two.
    monkeypatch.setattr(
        panorama_database, "sampled_videos",
        lambda paths, frame_rate: [SampledVideo(Path(paths[0]), 0, 3, 0.5)],
    )
    monkeypatch.setattr(panorama_database, "iter_panorama_frames", lambda *args: iter(panoramas(2)))

    panorama_database.build_database(["a.mp4"], tmp_path, 2.0, 16, ["front", "up"], {})

    assert sorted(path.name for path in (tmp_path / "records/images").glob("*.index")) == [
        "front.index", "up.index",
    ]
    with RecordReader(image_record_path(tmp_path / "records", "up"), record_pb2.Image) as up:
        assert up.names() == ["up/000000.jpg", "up/000001.jpg"]
    with pycolmap.Database.open(tmp_path / "database.db") as database:
        assert sorted(image.name for image in database.read_all_images()) == [
            "front/000000.jpg", "front/000001.jpg", "up/000000.jpg", "up/000001.jpg",
        ]
        frames = database.read_all_frames()
        assert len(frames) == 2 and all(len(frame.data_ids) == 2 for frame in frames)
    assert not (tmp_path / "images").exists()


@pytest.mark.parametrize("face, left_column_u, right_column_u", [
    ("front", 0.375, 0.625),
    ("right", 0.625, 0.875),
    ("back", 0.875, 0.125),
    ("left", 0.125, 0.375),
])
def test_faces_are_not_mirrored(face, left_column_u, right_column_u):
    width, height, face_size = 4000, 2000, 64
    map_x, _ = cv2.convertMaps(
        *panorama_database.build_remap(face, face_size, width, height), cv2.CV_32FC1
    )
    row = map_x[face_size // 2] / width

    assert row[0] == pytest.approx(left_column_u, abs=0.01)
    assert row[-1] == pytest.approx(right_column_u, abs=0.01)


@pytest.mark.parametrize("face, top_middle_u, top_middle_v", [
    # The top of the up face is behind the viewer; of the down face, ahead.
    ("up", 0.0, 0.25),
    ("down", 0.5, 0.75),
])
def test_up_and_down_faces_are_not_mirrored(face, top_middle_u, top_middle_v):
    width, height, face_size = 4000, 2000, 64
    map_x, map_y = cv2.convertMaps(
        *panorama_database.build_remap(face, face_size, width, height), cv2.CV_32FC1
    )
    middle = face_size // 2
    top_u = (map_x[0, middle] / width) % 1.0

    assert min(abs(top_u - top_middle_u), 1 - abs(top_u - top_middle_u)) < 0.01
    assert map_y[0, middle] / height == pytest.approx(top_middle_v, abs=0.01)
    # The left column is the viewer's left.
    assert map_x[middle, 0] / width == pytest.approx(0.25, abs=0.01)
