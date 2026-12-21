import math
from types import SimpleNamespace

import numpy as np
import pytest

from gsplat_server.parameters import load_default_parameters
from gsplat_server.proto import gsplat_pb2
from mapping.backend.detail_split import (
    validate_detail_split,
    validate_detail_split_configuration,
    view_depths,
)


def enabled_parameters(**fields):
    parameters = load_default_parameters()
    parameters.strategy = gsplat_pb2.STRATEGY_MCMC
    parameters.mcmc_detail_split_enabled = True
    for name, value in fields.items():
        setattr(parameters, name, value)
    return parameters


def test_defaults_are_off_and_valid():
    parameters = load_default_parameters()
    assert not parameters.mcmc_detail_split_enabled
    assert parameters.random_seed == 42
    validate_detail_split(enabled_parameters())


@pytest.mark.parametrize("fields", [
    {"strategy": gsplat_pb2.STRATEGY_DEFAULT},
    {"mcmc_detail_split_fraction": 0},
    {"mcmc_detail_split_fraction": 1.5},
    {"mcmc_detail_split_min_radius": -1},
    {"mcmc_detail_split_max_radius": 4},
    {"mcmc_detail_split_close_weight": -1},
    {"mcmc_detail_split_offset": 0},
    {"mcmc_detail_split_offset": 1},
    {"mcmc_prune_every": 1000},
])
def test_rejects_invalid_settings(fields):
    with pytest.raises(ValueError):
        validate_detail_split(enabled_parameters(**fields))


def test_disabled_settings_are_not_checked():
    validate_detail_split(enabled_parameters(mcmc_detail_split_enabled=False, mcmc_detail_split_fraction=5))


def test_configuration_needs_one_gpu_and_no_eval3d():
    validate_detail_split_configuration(SimpleNamespace(with_eval3d=False), 1)
    with pytest.raises(ValueError):
        validate_detail_split_configuration(SimpleNamespace(with_eval3d=False), 2)
    with pytest.raises(ValueError):
        validate_detail_split_configuration(SimpleNamespace(with_eval3d=True), 1)


def test_view_depths_take_the_median_in_front_of_the_camera():
    parser = SimpleNamespace(
        image_names=["a", "b"],
        camtoworlds=np.stack([np.eye(4), np.eye(4)]),
        points=np.array([[0, 0, 2.0], [0, 0, 4.0], [0, 0, 6.0], [0, 0, -1.0]]),
        point_indices={"a": np.array([0, 1, 2, 3])},
    )
    depths = view_depths(parser, world_scale=2.0)
    assert depths["a"] == pytest.approx(2.0)
    assert math.isnan(depths["b"])


torch = pytest.importorskip("torch")
from mapping.backend.detail_split import SignalSums, close_scores, observed_signals, split_scores  # noqa: E402


def test_close_scores_map_log_scale_percentiles_onto_the_unit_range():
    closest = torch.tensor([0.0, *np.geomspace(1, 1000, 11)], dtype=torch.float32)
    scores = close_scores(closest)
    assert scores[0] == 0
    assert scores[1] == 0 and scores[-1] == 1
    assert scores[6].item() == pytest.approx(0.5, abs=1e-5)
    assert not close_scores(torch.tensor([0.0, 5, 5, 5])).any()


def info_with(gradient, radii, depths, focal=100.0, **packed):
    means2d = torch.zeros(*gradient.shape)
    means2d.absgrad = gradient
    return {"means2d": means2d, "radii": radii, "depths": depths, "width": 2, "height": 2, "n_cameras": 1,
            "gaussian_ids": None, "Ks": torch.diag(torch.tensor([focal, focal, 1.0]))[None], **packed}


GRADIENT = torch.tensor([[[0.3, 0.4], [0.0, 0.0], [0.6, 0.8]]])
RADII = torch.tensor([[[5, 3], [9, 9], [2, 7]]])
DEPTHS = torch.tensor([[2.0, 1.0, 4.0]])


def test_unpacked_signals_are_dense_and_zero_without_a_gradient():
    sums = SignalSums(3, "cpu")
    sums.add(*observed_signals(info_with(GRADIENT, RADII, DEPTHS)))
    assert sums.observations.tolist() == [1, 0, 1]
    assert sums.gradient.tolist() == pytest.approx([0.5, 0, 1.0])
    assert sums.radius.tolist() == [5, 0, 7]
    assert sums.closest.tolist() == pytest.approx([50, 0, 25])


def test_packed_signals_add_by_gaussian_id():
    info = info_with(GRADIENT[0], RADII[0], DEPTHS[0], gaussian_ids=torch.tensor([2, 0, 2]),
                     camera_ids=torch.zeros(3, dtype=torch.long))
    sums = SignalSums(3, "cpu")
    sums.add(*observed_signals(info))
    assert sums.observations.tolist() == [0, 0, 2]
    assert sums.gradient.tolist() == pytest.approx([0, 0, 1.5])
    assert sums.closest.tolist() == pytest.approx([0, 0, 50])


def test_scores_need_a_footprint_above_the_minimum_and_favour_close_views():
    sums = SignalSums(4, "cpu")
    sums.add(torch.tensor([0, 1, 2, 2]), torch.ones(4), torch.tensor([1.0, 1, 1, 3]),
             torch.tensor([3.0, 10, 10, 10]), torch.tensor([10.0, 10, 1000, 10]))
    assert sums.closest.tolist() == [10, 10, 1000, 0]
    gradient, radius = sums.means()
    assert gradient[2] == 2 and radius[2] == 10
    score, close = split_scores(sums, min_radius=4, max_radius=0, close_weight=0)
    assert score.tolist() == [0, 6, 12, 0]
    capped, _ = split_scores(sums, min_radius=4, max_radius=6, close_weight=0)
    assert capped.tolist() == [0, 2, 4, 0]
    weighted, _ = split_scores(sums, min_radius=4, max_radius=0, close_weight=1)
    assert weighted[2] == pytest.approx(12 * (1 + close[2].item()))
    assert close[2] == 1
