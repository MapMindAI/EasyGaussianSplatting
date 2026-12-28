from types import SimpleNamespace

import numpy as np
import pytest

from common.parameters import load_default_parameters, load_parameters
from common.proto import gsplat_pb2
from common.record.face_records import FaceRecordWriter
from mapping.image_records import segmentation_message, segmentation_records
from mapping.backend.pruning import (
    load_training_mask, pruning_steps, removal_mask, validate_pruning,
    validate_pruning_configuration,
)


def test_pruning_is_disabled_by_default():
    parameters = load_default_parameters()
    assert not pruning_steps(parameters)
    validate_pruning(parameters)


def test_pruning_settings_survive_parameter_loading(tmp_path):
    path = tmp_path / "pruning.proto.txt"
    path.write_text("mcmc_prune_start_iter: 1000\nmcmc_prune_stop_iter: 2500\nmcmc_prune_every: 500\n"
                    "mcmc_prune_keep_fraction: 0.6\nmcmc_prune_keep_cap_max: true\n")
    parameters = load_parameters(path)
    validate_pruning(parameters)
    assert list(pruning_steps(parameters)) == [1000, 1500, 2000, 2500]
    assert parameters.mcmc_prune_keep_fraction == pytest.approx(0.6)
    assert parameters.mcmc_prune_scoring_views == 32
    assert parameters.mcmc_prune_resolution == 256
    assert parameters.mcmc_prune_keep_cap_max


@pytest.mark.parametrize("start,stop,every", [
    (0, 1000, 500), (2000, 1000, 500), (1000, 30000, 500), (1000, 2000, -1),
])
def test_invalid_pruning_schedule_is_rejected(start, stop, every):
    parameters = load_default_parameters()
    parameters.mcmc_prune_start_iter = start
    parameters.mcmc_prune_stop_iter = stop
    parameters.mcmc_prune_every = every
    with pytest.raises(ValueError, match="mcmc_prune"):
        validate_pruning(parameters)


@pytest.mark.parametrize("field,value", [
    ("strategy", gsplat_pb2.STRATEGY_DEFAULT),
    ("mcmc_prune_keep_fraction", 0), ("mcmc_prune_keep_fraction", 1),
    ("mcmc_prune_keep_fraction", float("nan")),
    ("mcmc_prune_scoring_views", 0), ("mcmc_prune_resolution", 0),
])
def test_invalid_pruning_parameters_are_rejected(field, value):
    parameters = load_default_parameters()
    parameters.mcmc_prune_every = 10000
    setattr(parameters, field, value)
    with pytest.raises(ValueError):
        validate_pruning(parameters)


def test_retention_uses_global_ranking_and_preserves_original_row_order():
    scores = np.array([10, 1, 4, 0, 8, 3])
    mask = removal_mask(scores, 0.5)
    assert np.flatnonzero(~mask).tolist() == [0, 2, 4]
    assert scores[~mask].tolist() == [10, 4, 8]


def test_ties_keep_original_order_and_small_models_keep_one_primitive():
    assert np.flatnonzero(~removal_mask([2, 2, 2, 1], 0.5)).tolist() == [0, 1]
    assert removal_mask([1], 0.1).tolist() == [False]


@pytest.mark.parametrize("scores", [[], [0, 0], [1, np.nan], [1, np.inf], [1, -1], [[1, 2]]])
def test_invalid_or_invisible_models_cannot_be_pruned(scores):
    with pytest.raises(ValueError):
        removal_mask(scores, 0.5)


@pytest.mark.parametrize("field,value", [
    ("patch_size", 128), ("with_eval3d", True),
    ("with_ut", True), ("camera_model", "fisheye"),
])
def test_incompatible_resolved_configuration_is_rejected(field, value):
    configuration = SimpleNamespace(patch_size=None, with_eval3d=False,
                                    with_ut=False, camera_model="pinhole")
    setattr(configuration, field, value)
    with pytest.raises(ValueError):
        validate_pruning_configuration(configuration, 1)


@pytest.mark.parametrize("world_size", [0, 2])
def test_pruning_requires_one_gpu(world_size):
    configuration = SimpleNamespace(patch_size=None)
    with pytest.raises(ValueError, match="one GPU"):
        validate_pruning_configuration(configuration, world_size)


def write_masks(records_path, masks):
    with FaceRecordWriter(records_path / "segmentations") as writer:
        for name, mask in masks.items():
            writer.write(name, segmentation_message(mask))
    return segmentation_records(records_path)


def test_training_mask_missing_or_all_black_preserves_camera_mask(tmp_path):
    masks = write_masks(tmp_path, {"rig/black.jpg": np.zeros((2, 2), dtype=np.uint8)})
    assert load_training_mask(masks, "rig/face.jpg", (4, 4)) is None
    assert load_training_mask(masks, "rig/black.jpg", (4, 4)) is None


def test_training_mask_uses_nearest_resize_and_threshold(tmp_path):
    values = np.array([[0, 127], [128, 255]], dtype=np.uint8)
    mask = load_training_mask(write_masks(tmp_path, {"rig/face.jpg": values}), "rig/face.jpg", (4, 4))
    np.testing.assert_array_equal(mask, np.repeat(np.repeat(values > 127, 2, axis=0), 2, axis=1))
