"""Tests for placing weakly linked parts of a map against each other."""

import numpy as np
import pycolmap
import pytest

from mapping.join_parts import connected_parts, place_parts, refine

NUM_BASE_FRAMES = 6


@pytest.fixture
def scene(tmp_path):
    """A synthetic model, its database's path, and the first frames' image names."""
    pycolmap.set_random_seed(0)
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_cameras_per_rig = 1
    options.num_frames_per_rig = 2 * NUM_BASE_FRAMES
    options.num_points3D = 100
    options.camera_model_id = pycolmap.CameraModelId.PINHOLE
    options.camera_params = [1280, 1280, 512, 384]
    path = tmp_path / "database.db"
    with pycolmap.Database.open(path) as database:
        model = pycolmap.synthesize_dataset(options, database)
    base_names = {
        image.name for image in model.images.values() if image.frame_id <= NUM_BASE_FRAMES
    }
    return model, path, base_names


def split(model, base_names, misplacement):
    """Gives the images outside `base_names` their own copy of the points, and
    moves them and it by `misplacement`, as weakly linked global mapping does."""
    added_ids = {image.image_id for image in model.images.values() if image.name not in base_names}
    for point3D_id, point in list(model.points3D.items()):
        track = pycolmap.Track()
        for element in list(point.track.elements):
            if element.image_id in added_ids:
                track.add_element(element.image_id, element.point2D_idx)
        xyz = misplacement * point.xyz
        for element in track.elements:
            model.delete_observation(element.image_id, element.point2D_idx)
        model.add_point3D(xyz, track, np.zeros(3, np.uint8))
    for frame in model.frames.values():
        if frame.frame_id > NUM_BASE_FRAMES:
            frame.rig_from_world = misplacement.transform_camera_world(frame.rig_from_world)


def centers(model):
    return {image.name: image.projection_center() for image in model.images.values()}


def test_a_misplaced_part_is_returned_to_its_place(scene):
    model, database_path, base_names = scene
    true_centers = centers(model)
    split(model, base_names, pycolmap.Sim3d(
        0.4, pycolmap.Rotation3d(np.array([0.0, 0.1, 0.0])), np.array([3.0, -1.0, 2.0])
    ))

    assert place_parts(model, database_path, base_names)
    # The points moved along, so placing the part again leaves it where it is.
    placed_centers = centers(model)
    assert place_parts(model, database_path, base_names)
    for name, center in centers(model).items():
        np.testing.assert_allclose(center, placed_centers[name], atol=1e-2)
    joined = refine(model, database_path)

    names = sorted(true_centers)
    joined_centers = centers(joined)
    expected = np.array([true_centers[name] for name in names])
    actual = np.array([joined_centers[name] for name in names])
    # Bundle adjustment leaves the joined map's own frame free.
    np.testing.assert_allclose(
        pycolmap.estimate_sim3d(actual, expected) * actual, expected, atol=1e-2
    )
    in_both = [
        point for point in joined.points3D.values()
        if len({joined.image(element.image_id).name in base_names
                for element in point.track.elements}) == 2
    ]
    assert len(in_both) > 50


def test_nothing_is_joined_when_the_matches_agree_on_no_placement(scene):
    model, database_path, base_names = scene
    split(model, base_names, pycolmap.Sim3d())
    rng = np.random.default_rng(0)
    for point in model.points3D.values():
        point.xyz = rng.uniform(-1, 1, 3)
    assert not place_parts(model, database_path, base_names)


def test_frames_are_grouped_by_the_pairs_connecting_them():
    frame_of = {1: 10, 2: 10, 3: 11, 4: 12}
    # Image 9 is not among them, so it connects nothing.
    parts = connected_parts(frame_of, [(2, 3, None), (9, 4, None), (9, 1, None)])
    assert sorted(map(sorted, parts)) == [[10, 11], [12]]
