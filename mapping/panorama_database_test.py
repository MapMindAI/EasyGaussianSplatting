from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import ExifTags, Image

from mapping import panorama_database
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


def test_exif_segment_carries_the_focal_length_and_gps_fix():
    segment = panorama_database.exif_segment(SimpleNamespace(
        latitude=-31.578604, longitude=120.296219, altitude=-53.5,
    ))
    assert segment[:2] == b"\xff\xe1"
    assert int.from_bytes(segment[2:4], "big") == len(segment) - 2

    exif = Image.Exif()
    exif.load(segment[4:])
    focal = exif.get_ifd(ExifTags.IFD.Exif)
    assert float(focal[ExifTags.Base.FocalLength]) == panorama_database.FOCAL_LENGTH_IN_35MM_FORMAT
    position = exif.get_ifd(ExifTags.IFD.GPSInfo)
    degrees, minutes, seconds = map(float, position[ExifTags.GPS.GPSLatitude])
    assert position[ExifTags.GPS.GPSLatitudeRef] == "S"
    assert degrees + minutes / 60 + seconds / 3600 == pytest.approx(31.578604, abs=1e-9)
    degrees, minutes, seconds = map(float, position[ExifTags.GPS.GPSLongitude])
    assert position[ExifTags.GPS.GPSLongitudeRef] == "E"
    assert degrees + minutes / 60 + seconds / 3600 == pytest.approx(120.296219, abs=1e-9)
    assert position[ExifTags.GPS.GPSAltitudeRef] == b"\x01"
    assert float(position[ExifTags.GPS.GPSAltitude]) == pytest.approx(53.5)


def test_exif_segment_without_a_fix_has_no_gps():
    exif = Image.Exif()
    exif.load(panorama_database.exif_segment()[4:])

    assert not exif.get_ifd(ExifTags.IFD.GPSInfo)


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
