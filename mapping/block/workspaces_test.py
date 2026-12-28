import os

import numpy as np
import pycolmap

from mapping.block import workspaces


def scene():
    """Three images of one camera; point 1 seen by a and b, point 2 by c."""
    reconstruction = pycolmap.Reconstruction()
    reconstruction.add_camera_with_trivial_rig(pycolmap.Camera(
        model="PINHOLE", width=100, height=100, params=[50.0, 50.0, 50.0, 50.0], camera_id=1))
    for image_id, name in enumerate(["a.jpg", "b.jpg", "c.jpg"], start=1):
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([float(image_id), 0.0, 0.0]))
        reconstruction.add_image_with_trivial_frame(
            pycolmap.Image(name=name, keypoints=np.array([[10.0, 10.0]]), camera_id=1, image_id=image_id), pose)
    for xyz, image_ids in [([0.0, 0.0, 5.0], [1, 2]), ([1.0, 1.0, 5.0], [3])]:
        point_id = reconstruction.add_point3D(np.array(xyz), pycolmap.Track(), np.array([10, 20, 30], np.uint8))
        for image_id in image_ids:
            reconstruction.add_observation(point_id, pycolmap.TrackElement(image_id, 0))
    return reconstruction


def test_held_out_takes_every_nth_name_in_order():
    assert workspaces.held_out(["d", "a", "c", "b", "e"], 2) == {"a", "c", "e"}


def test_block_reconstruction_keeps_the_images_and_the_points_they_observe():
    reconstruction = scene()
    observed = workspaces.observed_points(reconstruction)
    assert {image_id: len(points) for image_id, points in observed.items()} == {1: 1, 2: 1, 3: 1}
    block = workspaces.block_reconstruction(reconstruction, observed, {"a.jpg", "b.jpg"})
    assert sorted(image.name for image in block.images.values()) == ["a.jpg", "b.jpg"]
    assert np.allclose(block.images[2].cam_from_world().translation, [2.0, 0.0, 0.0])
    assert [point.xyz.tolist() for point in block.points3D.values()] == [[0.0, 0.0, 5.0]]
    assert block.points3D[next(iter(block.points3D))].color.tolist() == [10, 20, 30]


def test_write_block_workspace_writes_the_model_and_links_the_folders(tmp_path):
    workspace = tmp_path / "workspace"
    for folder in ["records", "images"]:
        (workspace / folder).mkdir(parents=True)
    (workspace / "excluded_images.txt").write_text("a.jpg\n")
    directory = workspace / "block_training" / "blocks" / "block_00"
    reconstruction = scene()
    workspaces.write_block_workspace(
        str(workspace), reconstruction, workspaces.observed_points(reconstruction), {"c.jpg"}, str(directory))
    written = pycolmap.Reconstruction(str(directory / "sparse" / "0"))
    assert [image.name for image in written.images.values()] == ["c.jpg"]
    assert len(written.points3D) == 1
    assert os.readlink(directory / "records") == "../../../records"
    assert (directory / "images").is_dir() and not (directory / "masks").exists()
    assert (directory / "excluded_images.txt").read_text() == "a.jpg\n"
