"""Tests for the in-process models' inputs and keypoint scaling."""

import numpy as np
import pytest

from common.onnx_session import IMAGENET_MEAN, IMAGENET_STD
from mapping.triton import onnx_models
from mapping.triton.onnx_models import FlexGlue, SuperPoint, salad_input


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


class _FlexGlueSession:
    input_shape = [1, 3, 8, 8]

    def run(self, output_names, inputs):
        self.inputs = inputs
        if output_names == ["features"]:
            return [np.zeros((1, 256, 64, 64), np.float32)]
        return np.array([[0]]), np.ones((1, 1), np.float32), np.ones(1, np.float32)


def test_flexglue_inputs(monkeypatch):
    sessions = {}
    monkeypatch.setattr(
        onnx_models, "_Model", lambda name: sessions.setdefault(name, _FlexGlueSession())
    )
    flexglue = FlexGlue(filter_threshold=0.3)

    image = np.zeros((40, 60, 3), np.uint8)
    image[..., 2] = 255  # Red in OpenCV's BGR.
    features = flexglue.describe(image)
    tensor = sessions["flexglue_descriptor"].inputs["image"]
    assert tensor.shape == (1, 3, 8, 8)
    np.testing.assert_allclose(tensor[0, :, 0, 0], [1.0, 0.0, 0.0])

    keypoints = np.array([[10.0, 20.0]])
    matches, _, _ = flexglue.match(features, features, keypoints, keypoints, (40, 60), (30, 50))
    inputs = sessions["flexglue_matcher"].inputs
    np.testing.assert_allclose(inputs["kpts0"], [[[10.5, 20.5]]])
    np.testing.assert_allclose(inputs["image_size0"], [[60, 40]])
    np.testing.assert_allclose(inputs["image_size1"], [[50, 30]])
    np.testing.assert_allclose(inputs["filter_threshold"], [0.3])
    assert matches.tolist() == [0]
