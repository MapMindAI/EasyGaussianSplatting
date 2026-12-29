"""Tests for undistorting a mapped capture's images and model."""

import cv2
import numpy as np
import pycolmap
import pytest

from common.proto import record_pb2
from common.record.recorder import RecordWriter
from mapping.image_records import decode, image_record_path, image_records
from mapping.multi_camera.undistortion import undistort_capture, undistorted_camera, undistortion_map

BARREL = [200.0, 205.0, 165.0, 118.0, -0.2, 0.05, 0.001, -0.001, 0.0, 0.0, 0.0, 0.0]
PINCUSHION = [200.0, 205.0, 165.0, 118.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def full_opencv_camera(params):
    camera = pycolmap.Camera.create_from_model_name(1, "FULL_OPENCV", 200.0, 320, 240)
    camera.params = params
    return camera


@pytest.mark.parametrize("params", [BARREL, PINCUSHION])
def test_the_undistorted_image_keeps_its_size_and_has_no_blank_border(params):
    camera = full_opencv_camera(params)

    pinhole = undistorted_camera(camera)
    x, y = undistortion_map(camera, pinhole)

    assert (pinhole.width, pinhole.height) == (320, 240)
    assert x.shape == (240, 320)
    # Within half a pixel of the outer pixels' centres.
    assert x.min() >= -0.5 and x.max() <= 319.5
    assert y.min() >= -0.5 and y.max() <= 239.5


def test_an_undistorted_camera_is_left_alone():
    camera = full_opencv_camera([200.0, 205.0, 165.0, 118.0] + [0.0] * 8)

    pinhole = undistorted_camera(camera)
    x, y = undistortion_map(camera, pinhole)

    assert pinhole.params == pytest.approx([200.0, 205.0, 165.0, 118.0])
    assert x[7] == pytest.approx(np.arange(320), abs=1e-3)
    assert y[:, 7] == pytest.approx(np.arange(240), abs=1e-3)


def test_a_capture_is_undistorted_consistently(tmp_path):
    """A blob drawn at each keypoint is at the keypoint the new model holds."""
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_cameras_per_rig = 1
    options.num_frames_per_rig = 3
    options.num_points3D = 12
    options.num_points2D_without_point3D = 0
    options.camera_model_id = pycolmap.CameraModelId.FULL_OPENCV
    options.camera_width, options.camera_height = 320, 240
    options.camera_params = BARREL
    model = pycolmap.synthesize_dataset(options)
    with RecordWriter(image_record_path(tmp_path / "records", "front")) as writer:
        for image in model.images.values():
            image.name = f"front/{image.image_id:06d}.jpg"
            pixels = np.zeros((240, 320, 3), np.uint8)
            for point in image.points2D:
                centre = tuple(int(round((value - 0.5) * 16)) for value in point.xy)
                cv2.circle(pixels, centre, 3 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
            message = record_pb2.Image(jpeg=cv2.imencode(".jpg", pixels)[1].tobytes())
            message.meta.timestamp = image.image_id
            writer.write(image.name, message)
    (tmp_path / "sparse").mkdir()
    model.write(tmp_path / "sparse")

    undistort_capture(tmp_path / "sparse", tmp_path / "records", tmp_path / "records_undistorted",
                      tmp_path / "undistorted")

    undistorted = pycolmap.Reconstruction(tmp_path / "undistorted")
    (camera,) = undistorted.cameras.values()
    assert camera.model.name == "PINHOLE"
    assert undistorted.compute_mean_reprojection_error() < 1e-2
    checked = 0
    with image_records(tmp_path / "records_undistorted") as records:
        for image in undistorted.images.values():
            message = records.read(image.name)
            assert message.meta.timestamp == image.image_id
            assert message.focal_length_pixels == pytest.approx(camera.mean_focal_length())
            pixels = decode(message)
            for point in image.get_observation_points2D():
                x, y = (int(value) for value in point.xy)
                assert 0 <= x < 320 and 0 <= y < 240
                assert pixels[y, x].min() > 200
                checked += 1
    assert checked > 10
