"""Tests for the in-process models' input and keypoint scaling."""

import numpy as np
import pytest

from mapping.onnx_session import IMAGENET_MEAN, IMAGENET_STD
from mapping.triton import onnx_models
from mapping.triton.onnx_models import SuperPoint, salad_input


def test_salad_input_is_the_normalized_centre_square():
    image = np.zeros((40, 60, 3), np.uint8)
    image[:, 10:50, 2] = 255  # Red in OpenCV's BGR, only inside the centre square.
    tensor = salad_input(image, 8)
    assert tensor.shape == (1, 3, 8, 8)
    assert tensor.dtype == np.float16
    np.testing.assert_allclose(
        tensor[0, :, 0, 0], (np.array([1, 0, 0]) - IMAGENET_MEAN) / IMAGENET_STD, rtol=1e-3
    )


class _RecordingSession:
    def run(self, output_names, inputs):
        self.image_shape = inputs["image"].shape
        keypoints = np.array([[[10.0, 20.0]]], np.float32)
        return keypoints, np.ones((1, 1), np.float32), np.zeros((1, 1, 256), np.float32)


@pytest.fixture
def recording_session(monkeypatch):
    session = _RecordingSession()
    monkeypatch.setattr(onnx_models, "_Model", lambda name: session)
    return session


def test_superpoint_detects_downscaled_and_scales_keypoints_back(recording_session):
    keypoints, _, _ = SuperPoint(100).run(np.zeros((150, 400, 3), np.uint8))
    assert recording_session.image_shape == (1, 1, 37, 100)
    np.testing.assert_allclose(keypoints[0, 0], [10.0 * 4.0, 20.0 * 150 / 37])


def test_superpoint_keeps_a_small_image_as_is(recording_session):
    keypoints, _, _ = SuperPoint(960).run(np.zeros((150, 400, 3), np.uint8))
    assert recording_session.image_shape == (1, 1, 150, 400)
    np.testing.assert_allclose(keypoints[0, 0], [10.0, 20.0])
