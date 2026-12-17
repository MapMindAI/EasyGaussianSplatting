from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gsplat_server.parameters import load_default_parameters, load_parameters
from gsplat_server.proto import gsplat_pb2
from mapping.backend.observation_scale_mcmc import (
    Cameras,
    capture_groups,
    capture_key,
    close_scores,
    closest_observations,
    observation_scale_prior,
    observation_scales,
    relocation_weights,
    track_observation_scales,
    validate_observation_scale,
    validate_observation_scale_configuration,
)

FACES = {"front": (1, 0, 0), "right": (0, -1, 0), "back": (-1, 0, 0),
         "left": (0, 1, 0), "up": (0, 0, 1), "down": (0, 0, -1)}


def looking_along(forward):
    """Camera-to-world rotation whose z axis is `forward`."""
    forward = np.asarray(forward, dtype=float)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward], axis=1)


def make_cameras(poses, focal=(50.0, 50.0), size=100):
    """Cameras from (name, centre, forward) poses; a 90-degree field of view by default."""
    camera_to_world = []
    for _, centre, forward in poses:
        matrix = np.eye(4)
        matrix[:3, :3] = looking_along(forward)
        matrix[:3, 3] = centre
        camera_to_world.append(matrix)
    camera_to_world = np.stack(camera_to_world)
    intrinsics = np.array([[focal[0], 0, size / 2], [0, focal[1], size / 2], [0, 0, 1]])
    return Cameras(
        names=[name for name, _, _ in poses],
        world_to_camera=np.linalg.inv(camera_to_world),
        intrinsics=np.repeat(intrinsics[None], len(poses), axis=0),
        sizes=np.tile([size, size], (len(poses), 1)).astype(float),
        centres=camera_to_world[:, :3, 3],
    )


def cube_poses(centres):
    return [(f"{face}/{frame:06d}.jpg", np.asarray(centre, float), forward)
            for frame, centre in enumerate(centres) for face, forward in FACES.items()]


def single_view(points, cameras, view=0):
    return observation_scales(np.asarray(points, float),
                              np.full((len(points), 1), view), cameras)


def test_projection_matches_the_pinhole_model():
    # Camera at (0, 0, -10) looking down world +z: u = 100 + 100 * x / 10, v = 60 + 80 * y / 10.
    camera_to_world = np.eye(4)
    camera_to_world[2, 3] = -10
    cameras = Cameras(names=["a"], world_to_camera=np.linalg.inv(camera_to_world)[None],
                      intrinsics=np.array([[[100.0, 0, 100], [0, 80, 60], [0, 0, 1]]]),
                      sizes=np.array([[200.0, 120.0]]), centres=camera_to_world[None, :3, 3])
    scale, depth = single_view([[9.9, 7.4, 0], [10.1, 0, 0], [0, -7.6, 0]], cameras)
    assert depth[0, 0] == pytest.approx(10)
    assert scale[0, 0] == pytest.approx(np.sqrt(100 * 80) / 10)
    # u = 201 and v = -0.8 fall outside the 200 x 120 image.
    assert (scale[1:, 0] == 0).all()


def test_points_behind_or_outside_the_image_are_invalid():
    cameras = make_cameras([("a", (0, 0, 0), (1, 0, 0))])
    scale, depth = single_view([[5, 0, 0], [-5, 0, 0], [5, 10, 0], [5, 0, 10]], cameras)
    assert scale[0, 0] == pytest.approx(50 / 5)
    assert (scale[1:, 0] == 0).all() and np.isinf(depth[1:, 0]).all()


def test_padded_views_are_invalid():
    cameras = make_cameras([("a", (0, 0, 0), (1, 0, 0))])
    scale, _ = observation_scales(np.array([[5.0, 0, 0]]), np.array([[-1, 0]]), cameras)
    assert scale[0, 0] == 0 and scale[0, 1] > 0


def test_unequal_focal_lengths_use_their_geometric_mean():
    cameras = make_cameras([("a", (0, 0, 0), (1, 0, 0))], focal=(200, 50))
    scale, _ = single_view([[10, 0, 0]], cameras)
    assert scale[0, 0] == pytest.approx(np.sqrt(200 * 50) / 10)


def test_cameras_closer_than_the_tolerance_share_a_group():
    centres = np.array([[0, 0, 0], [1e-7, 0, 0], [1, 0, 0], [1, 1e-7, 0], [5, 5, 5]])
    labels = capture_groups(centres, 1e-5)
    assert labels[0] == labels[1] and labels[2] == labels[3]
    assert len(set(labels)) == 3


def test_cube_faces_of_one_panorama_form_one_group():
    cameras = make_cameras(cube_poses([(0, 0, 0), (10, 0, 0), (0, 10, 0)]))
    labels = capture_groups(cameras.centres, 1e-4)
    assert np.bincount(labels).tolist() == [6, 6, 6]
    assert len(set(labels[:6])) == 1
    keys = [capture_key(name) for name in cameras.names]
    assert len(set(zip(labels.tolist(), keys))) == len(set(keys)) == 3


def test_capture_key_drops_the_face():
    assert capture_key("down/000012.jpg") == "000012.jpg"
    assert capture_key("image.jpg") is None


def test_a_close_gaussian_outscores_a_far_one():
    cameras = make_cameras(cube_poses([(0, 0, 0), (100, 0, 0)]))
    labels = capture_groups(cameras.centres, 1e-4)
    # Observed from 5 and 50 units; filler spreads the percentiles between them.
    points = np.array([[0, 5, 0], [0, -50, 0]] + [[0, 0, d] for d in np.linspace(5, 50, 20)], float)
    scale, depth, ranks = closest_observations(points, cameras, labels, 8)
    assert scale[0] == pytest.approx(50 / 5) and scale[1] == pytest.approx(50 / 50)
    assert depth[0] == pytest.approx(5) and depth[1] == pytest.approx(50)
    assert (ranks == 1).all()
    scores, _, _ = close_scores(scale)
    assert scores[0] > scores[1]


def test_the_best_face_of_the_nearest_capture_position_wins():
    poses = [("near", (0, 0, 0), (1, 0, 0)), ("near_wide", (0, 0, 0), (1, 0, 0))]
    cameras = make_cameras(poses)
    cameras.intrinsics[1, 0, 0] = cameras.intrinsics[1, 1, 1] = 80
    scale, _, _ = closest_observations(np.array([[10.0, 0, 0]]), cameras, np.array([0, 0]), 8)
    assert scale[0] == pytest.approx(80 / 10)


def test_a_point_the_nearest_position_misses_falls_back_to_the_next():
    # The nearest position looks away from the point; the next one, further off, sees it.
    poses = [("near", (0, 0, 0), (-1, 0, 0)), ("far", (-20, 0, 0), (1, 0, 0))]
    cameras = make_cameras(poses)
    labels = np.array([0, 1])
    scale, depth, ranks = closest_observations(np.array([[3.0, 0, 0]]), cameras, labels, 8)
    assert ranks[0] == 2 and depth[0] == pytest.approx(23)
    scale, _, ranks = closest_observations(np.array([[3.0, 0, 0]]), cameras, labels, 1)
    assert scale[0] == 0 and ranks[0] == 0


def test_a_farther_position_with_a_smaller_depth_wins():
    # A sees the point at depth 10 from 10.00 away; B, 10.63 away, at depth 8 off its axis.
    poses = [("a", (0, 0, 0), (1, 0, 0)), ("b", (2, 7, 0), (1, 0, 0))]
    cameras = make_cameras(poses)
    point = np.array([[10.0, 0, 0]])
    assert np.linalg.norm(point - cameras.centres, axis=1) == pytest.approx([10, 10.63], abs=0.01)
    scale, depth, ranks = closest_observations(point, cameras, np.array([0, 1]), 8)
    assert ranks[0] == 2 and depth[0] == pytest.approx(8) and scale[0] == pytest.approx(50 / 8)


def test_chunks_give_the_same_answer():
    cameras = make_cameras(cube_poses([(0, 0, 0), (7, 3, 1)]))
    labels = capture_groups(cameras.centres, 1e-4)
    points = np.random.default_rng(0).uniform(-20, 20, (257, 3))
    whole = closest_observations(points, cameras, labels, 8)
    chunked = closest_observations(points, cameras, labels, 8, chunk_size=10)
    for left, right in zip(whole, chunked):
        np.testing.assert_array_equal(left, right)


def test_unobserved_points_score_zero():
    scale = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    scores, _, _ = close_scores(scale)
    assert scores[0] == 0
    weights = relocation_weights(np.full(5, 0.3), scores, 1.0)
    assert weights[0] == pytest.approx(0.3)


def test_percentiles_ignore_outliers():
    scale = np.exp(np.linspace(0, 1, 101))
    with_outlier = np.append(scale, 1e12)
    scores, low, high = close_scores(scale)
    outlier_scores, outlier_low, outlier_high = close_scores(with_outlier)
    assert outlier_high == pytest.approx(high, rel=0.02) and outlier_low == pytest.approx(low, rel=0.02)
    assert outlier_scores[-1] == 1.0
    np.testing.assert_allclose(outlier_scores[:-1], scores, atol=0.02)
    assert scores.min() == 0 and scores.max() == 1


def test_a_constant_scale_disables_the_prior():
    assert close_scores(np.full(10, 3.0))[0] is None
    assert close_scores(np.zeros(10))[0] is None


def test_weights_normalize_and_favour_close_gaussians():
    opacities = np.full(4, 0.5)
    scores = np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float32)
    weights = relocation_weights(opacities, scores, 0.5)
    probabilities = weights / weights.sum()
    assert probabilities.sum() == pytest.approx(1)
    assert (np.diff(probabilities) > 0).all()
    assert weights[-1] / weights[0] == pytest.approx(1.5)


def test_zero_strength_leaves_the_opacity_weights_unchanged():
    opacities = np.random.default_rng(1).uniform(0, 1, 100).astype(np.float32)
    scores = np.random.default_rng(2).uniform(0, 1, 100).astype(np.float32)
    np.testing.assert_array_equal(relocation_weights(opacities, scores, 0.0), opacities)


def test_track_scales_use_every_training_image_of_the_track():
    cameras = make_cameras([("a", (0, 0, 0), (1, 0, 0)), ("b", (5, 0, 0), (1, 0, 0))])
    points = np.array([[10.0, 0, 0], [20.0, 0, 0]])
    best, valid, total = track_observation_scales(
        {"a": np.array([0, 1]), "b": np.array([0]), "validation": np.array([1])}, points, cameras)
    assert best[0] == pytest.approx(50 / 5) and best[1] == pytest.approx(50 / 20)
    assert valid == total == 3


def make_parser(poses, points, point_indices):
    cameras = make_cameras(poses)
    return SimpleNamespace(
        camtoworlds=np.linalg.inv(cameras.world_to_camera),
        camera_ids=[1] * len(poses),
        Ks_dict={1: cameras.intrinsics[0]},
        imsize_dict={1: (100, 100)},
        image_names=cameras.names,
        scene_scale=10.0,
        point_indices=point_indices,
        points=points,
    )


def test_prior_diagnostics_describe_groups_and_tracks():
    poses = cube_poses([(0, 0, 0), (10, 0, 0), (0, 10, 0)])
    points = np.random.default_rng(3).uniform(-15, 25, (500, 3)).astype(np.float32)
    points[:3] = [[5, 0, 0], [6, 1, 0], [7, -1, 1]]
    parser = make_parser(poses, points, {"front/000000.jpg": np.array([0, 1, 2])})
    scores, diagnostics = observation_scale_prior(parser, np.arange(len(poses)), points, 8, 2.0)
    assert len(scores) == len(points)
    assert diagnostics["capture_groups"] == 3 and diagnostics["capture_group_sizes"] == {"6": 3}
    assert diagnostics["filename_groups"] == diagnostics["position_and_filename_pairs"] == 3
    assert diagnostics["group_tolerance"] == pytest.approx(1e-4 * 10 / 2)
    assert diagnostics["observed_fraction"] > 0.99
    assert diagnostics["prior_enabled"] and sum(diagnostics["close_score_histogram"]) == diagnostics["observed"]
    track_check = diagnostics["track_check"]
    assert track_check["sfm_points_with_training_tracks"] == 3
    assert track_check["track_observations_in_frustum"] == 1
    assert track_check["frustum_at_least_track_fraction"] == 1


def test_the_prior_is_off_in_every_shipped_config():
    for path in (Path(__file__).resolve().parents[2] / "gsplat_server" / "config").glob("*.proto.txt"):
        parameters = load_parameters(path)
        assert not parameters.mcmc_observation_scale_enabled, path
        assert not parameters.mcmc_observation_scale_refresh, path
        validate_observation_scale(parameters)
    defaults = load_default_parameters()
    assert defaults.mcmc_observation_scale_strength == pytest.approx(0.5)
    assert defaults.mcmc_observation_scale_candidate_groups == 8


@pytest.mark.parametrize("field, value", [
    ("strategy", gsplat_pb2.STRATEGY_DEFAULT),
    ("mcmc_observation_scale_strength", -0.1),
    ("mcmc_observation_scale_strength", float("nan")),
    ("mcmc_observation_scale_candidate_groups", 0),
    ("pose_opt", True),
    ("mcmc_prune_every", 1000),
])
def test_unsupported_parameters_are_rejected(field, value):
    parameters = load_default_parameters()
    parameters.mcmc_observation_scale_enabled = True
    validate_observation_scale(parameters)
    setattr(parameters, field, value)
    with pytest.raises(ValueError):
        validate_observation_scale(parameters)


def test_refresh_requires_the_prior():
    parameters = load_default_parameters()
    parameters.mcmc_observation_scale_refresh = True
    with pytest.raises(ValueError):
        validate_observation_scale(parameters)
    parameters.mcmc_observation_scale_enabled = True
    validate_observation_scale(parameters)


@pytest.mark.parametrize("change", [
    {"patch_size": 256}, {"init_type": "random"}, {"data_type": "ncore"}, {"with_ut": True},
    {"camera_model": "fisheye"},
])
def test_unsupported_trainer_configurations_are_rejected(change):
    configuration = dict(patch_size=None, init_type="sfm", data_type="colmap", with_eval3d=False,
                         with_ut=False, camera_model="pinhole")
    validate_observation_scale_configuration(SimpleNamespace(**configuration), 1)
    with pytest.raises(ValueError):
        validate_observation_scale_configuration(SimpleNamespace(**configuration), 2)
    with pytest.raises(ValueError):
        validate_observation_scale_configuration(SimpleNamespace(**{**configuration, **change}), 1)
