import argparse
import pathlib

import pytest
from PIL import Image

from video_refinement import difix_sequential

PROBE = {
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080,
         "r_frame_rate": "60000/1001", "nb_read_packets": "3614", "pix_fmt": "yuv420p"},
        {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2},
    ],
    "format": {"duration": "60.231055"},
}


def test_summarize_probe_keeps_exact_frame_rate_and_audio():
    summary = difix_sequential.summarize_probe(PROBE, pathlib.Path("video.mp4"))
    assert summary["frame_rate"] == "60000/1001"
    assert summary["frames_per_second"] == pytest.approx(59.94, abs=1e-2)
    assert (summary["width"], summary["height"], summary["frame_count"]) == (1920, 1080, 3614)
    assert summary["audio"] == [{"codec": "aac", "sample_rate": "48000", "channels": 2}]


def test_summarize_probe_without_audio():
    probe = {"streams": PROBE["streams"][:1], "format": PROBE["format"]}
    assert difix_sequential.summarize_probe(probe, pathlib.Path("video.mp4"))["audio"] == []


def test_parse_size_requires_multiples_of_eight():
    assert difix_sequential.parse_size("1024x576") == (1024, 576)
    with pytest.raises(argparse.ArgumentTypeError):
        difix_sequential.parse_size("1920x1081")


def test_representative_frames_include_first_middle_and_last():
    indices = difix_sequential.representative_frame_indices(3614)
    assert indices[0] == 0 and indices[-1] == 3613 and 1806 in indices
    assert len(indices) == difix_sequential.CONTACT_SHEET_FRAMES
    assert difix_sequential.representative_frame_indices(1) == [0]


def test_contact_sheet_places_original_and_enhanced_side_by_side():
    original = Image.new("RGB", (64, 32), "red")
    enhanced = Image.new("RGB", (64, 32), "blue")
    sheet = difix_sequential.contact_sheet([(0, original, enhanced), (9, original, enhanced)], tile_width=32)
    assert sheet.size == (64, 2 * (28 + 16))
    assert sheet.getpixel((16, 36)) == (255, 0, 0)
    assert sheet.getpixel((48, 36)) == (0, 0, 255)
