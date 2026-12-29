"""Tests for the mapping report: the distortion measure and what it lists."""

import numpy as np
import pycolmap
import pytest

from mapping.mapping_report import REPORT_FILENAME, distortion_displacements, write_report


def camera(model="FULL_OPENCV", **changes):
    camera = pycolmap.Camera.create_from_model_name(1, model, 400.0, 800, 600)
    params = np.array(camera.params)
    for index, value in changes.items():
        params[int(index[1:])] = value
    camera.params = params
    return camera


def test_focal_length_and_principal_point_are_not_distortion():
    changed = camera(p0=390.0, p1=410.0, p2=420.0, p3=280.0)

    assert distortion_displacements(changed) == pytest.approx(0.0, abs=1e-6)


def test_rational_terms_that_cancel_are_not_distortion():
    # k1 to k3 equal k4 to k6, however large.
    cancelling = camera(p4=1.5, p5=0.5, p8=3.0, p9=1.5, p10=0.5, p11=3.0)

    assert distortion_displacements(cancelling) == pytest.approx(0.0, abs=1e-3)


def test_radial_distortion_is_measured_in_pixels():
    displacements = distortion_displacements(camera(p4=-0.05))

    assert displacements.max() > 2.0


@pytest.fixture
def workspace(tmp_path):
    """A workspace's database and its model of two cameras, one image unmapped."""
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_cameras_per_rig = 2
    options.num_frames_per_rig = 3
    options.num_points3D = 50
    model = pycolmap.synthesize_dataset(options)
    camera_names = dict(zip(sorted(model.cameras), ("front", "left")))
    for image in model.images.values():
        image.name = f"{camera_names[image.camera_id]}/{image.frame_id:06d}.jpg"
    with pycolmap.Database.open(tmp_path / "database.db") as database:
        for model_camera in model.cameras.values():
            database.write_camera(model_camera, use_camera_id=True)
        for image in model.images.values():
            database.write_image(
                pycolmap.Image(name=image.name, camera_id=image.camera_id, image_id=image.image_id),
                use_image_id=True,
            )
        database.write_image(pycolmap.Image(
            name="left/000099.jpg", camera_id=max(model.cameras), image_id=99,
        ), use_image_id=True)
    return tmp_path, model


def report(workspace, residuals):
    path, model = workspace
    records = [image.name for image in model.images.values()] + ["left/000099.jpg", "left/000100.jpg"]
    write_report(path, model, records, residuals, "trajectory.json")
    return (path / REPORT_FILENAME).read_text()


def test_the_report_counts_images_per_camera(workspace):
    text = report(workspace, None)

    assert "| Images mapped | 6 of 7 (85.7%) |" in text
    assert "| front | 3 | 3 | 3 |" in text
    assert "| left | 5 | 4 | 3 |" in text
    assert "scale is arbitrary" in text


def test_the_report_gives_the_gps_residuals(workspace):
    text = report(workspace, np.array([0.5, 1.5, 1.5, 10.0]))

    assert "| Median | 1.50 m |" in text
    assert "| Within 2 m | 75.0% |" in text
    assert "| Largest | 10.00 m |" in text
