from pathlib import Path
from types import SimpleNamespace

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
