import argparse
import pathlib

import numpy as np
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


def test_parse_processing_size_requires_multiples_of_eight():
    assert difix_sequential.parse_processing_size("1024x576") == (1024, 576)
    assert difix_sequential.parse_processing_size("full") is None
    assert difix_sequential.parse_processing_size("INPUT") is None
    with pytest.raises(argparse.ArgumentTypeError):
        difix_sequential.parse_processing_size("1920x1081")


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


def textured_image(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))


def test_optical_flow_motion_is_zero_for_identical_frames_and_grows_with_displacement():
    frame = textured_image(7)
    shifted = Image.fromarray(np.roll(np.asarray(frame), 8, axis=1))
    assert difix_sequential.optical_flow_motion(frame, frame) == 0.0
    assert difix_sequential.optical_flow_motion(frame, shifted) > 0.01


def test_keyframe_reference_is_held_until_motion_reaches_the_threshold(monkeypatch):
    motions = iter([0.01, 0.02, 0.09, 0.01])
    monkeypatch.setattr(difix_sequential, "optical_flow_motion", lambda *_: next(motions))
    originals = [textured_image(index) for index in range(5)]
    enhanced = [Image.new("RGB", (64, 64), colour) for colour in ("red", "green", "blue", "white", "black")]
    keyframes = difix_sequential.KeyframeReference(motion_threshold=0.05)

    reference, starts_keyframe = keyframes.reference_for(originals[0])
    assert reference is None and starts_keyframe
    keyframes.commit(originals[0], enhanced[0], starts_keyframe)

    reference, starts_keyframe = keyframes.reference_for(originals[1])
    assert reference is enhanced[0] and not starts_keyframe
    keyframes.commit(originals[1], enhanced[1], starts_keyframe)

    reference, starts_keyframe = keyframes.reference_for(originals[2])
    assert reference is enhanced[0] and not starts_keyframe
    keyframes.commit(originals[2], enhanced[2], starts_keyframe)
    assert keyframes.count == 1

    reference, starts_keyframe = keyframes.reference_for(originals[3])
    assert reference is enhanced[2] and starts_keyframe
    keyframes.commit(originals[3], enhanced[3], starts_keyframe)
    assert keyframes.count == 2

    reference, starts_keyframe = keyframes.reference_for(originals[4])
    assert reference is enhanced[3] and not starts_keyframe


def test_uniform_keyframe_is_replaced_without_optical_flow(monkeypatch):
    monkeypatch.setattr(difix_sequential, "optical_flow_motion",
                        lambda *_: pytest.fail("flow is undefined on a uniform keyframe"))
    keyframes = difix_sequential.KeyframeReference(motion_threshold=0.05)
    blank = Image.new("RGB", (64, 64), "white")
    enhanced = Image.new("RGB", (64, 64), "blue")
    keyframes.commit(blank, enhanced, True)

    reference, starts_keyframe = keyframes.reference_for(textured_image(0))
    assert reference is enhanced and starts_keyframe

