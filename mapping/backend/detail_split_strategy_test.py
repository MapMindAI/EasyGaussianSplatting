import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
strategy_module = pytest.importorskip("gsplat.strategy")

from mapping.backend.detail_split_strategy import (  # noqa: E402
    CHILD_OPACITY,
    DetailSplitMCMCStrategy,
    SignalSums,
    close_scores,
    long_axis_children,
    long_axis_split,
    observed_signals,
    split_scores,
)

PARAMETERS = SimpleNamespace(mcmc_detail_split_fraction=1, mcmc_detail_split_min_radius=4,
                             mcmc_detail_split_max_radius=0,
                             mcmc_detail_split_close_weight=0, mcmc_detail_split_offset=0.45)


def gaussians(opacities):
    count = len(opacities)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.arange(count * 3, dtype=torch.float32).reshape(count, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]]).repeat(count, 1)),
        "scales": torch.nn.Parameter(torch.tensor([[0.3, 0.1, 0.1]]).log().repeat(count, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.tensor(opacities))),
        "sh0": torch.nn.Parameter(torch.arange(count, dtype=torch.float32)[:, None, None].repeat(1, 1, 3)),
    })
    return params, {name: torch.optim.Adam([value], lr=0.1) for name, value in params.items()}


def test_children_split_the_longest_axis_and_end_where_the_parent_did():
    half = math.sqrt(0.5)
    means = torch.tensor([[1.0, 2, 3]])
    quaternions = torch.tensor([[half, 0, 0, half]])  # local x along world y
    scales = torch.tensor([[0.4, 0.1, 0.2]])
    offset = 0.45
    first, second, log_scales, logit = long_axis_children(
        means, quaternions, scales.log(), torch.logit(torch.tensor([0.5])), offset)
    assert torch.allclose((first + second) / 2, means)
    assert torch.allclose(second - first, torch.tensor([[0, 2 * offset * 0.4, 0]]), atol=1e-6)
    children = log_scales.exp()[0]
    assert children[0] == pytest.approx((1 - offset) * 0.4)
    assert children[1:].tolist() == pytest.approx((scales[0, 1:] * math.sqrt(1 - offset ** 2)).tolist())
    assert torch.sigmoid(logit).item() == pytest.approx(CHILD_OPACITY * 0.5)


def test_split_replaces_the_parent_and_fills_the_slot():
    params, optimizers = gaussians([0.8, 0.001, 0.5, 0.9])
    for name, value in params.items():
        # Unrotated, so the longest axis stays world x.
        value.grad = torch.zeros_like(value) if name == "quats" else torch.ones_like(value)
    for optimizer in optimizers.values():
        optimizer.step()
    before = {name: value.detach().clone() for name, value in params.items()}
    moments = {name: optimizer.state[params[name]]["exp_avg"].clone() for name, optimizer in optimizers.items()}
    long_axis_split(params, optimizers, torch.tensor([0]), torch.tensor([1]), 0.5)
    means = params["means"].detach()
    longest = before["scales"][0].exp().max()
    assert torch.allclose(means[0] + means[1], 2 * before["means"][0])
    assert torch.allclose(means[1] - means[0], torch.tensor([longest, 0, 0]), atol=1e-6)
    assert torch.equal(params["sh0"][1], before["sh0"][0])
    assert torch.equal(params["means"][2:], before["means"][2:])
    opacity = CHILD_OPACITY * torch.sigmoid(before["opacities"][0]).item()
    assert torch.sigmoid(params["opacities"][:2]).tolist() == pytest.approx([opacity] * 2, rel=1e-4)
    for name, optimizer in optimizers.items():
        state = optimizer.state[params[name]]
        assert not state["exp_avg"][:2].any()
        assert torch.equal(state["exp_avg"][2:], moments[name][2:])


def test_refinement_splits_the_top_score_into_a_dead_row_and_restarts_the_sums():
    params, optimizers = gaussians([0.8, 0.001, 0.5, 0.9])
    strategy = DetailSplitMCMCStrategy.from_strategy(strategy_module.MCMCStrategy(cap_max=4), PARAMETERS)
    strategy.sums = SignalSums(4, "cpu")
    # Gaussian 2 scores 3 · (10 − 4), above Gaussian 0's and 3's.
    strategy.sums.add(torch.tensor([0, 2, 3]), torch.ones(3), torch.tensor([1.0, 3, 2]),
                      torch.tensor([10.0, 10, 3]), torch.ones(3))
    parent = params["means"][2].detach().clone()
    assert strategy._relocate_gs(params, optimizers, binoms=None) == 0
    means = params["means"].detach()
    assert torch.allclose(means[1] + means[2], 2 * parent)
    assert torch.sigmoid(params["opacities"][1]) > strategy.min_opacity
    assert strategy._add_new_gs(params, optimizers, binoms=None) == 0
    assert strategy.sums is None
    assert set(strategy.__getstate__()) >= {"cap_max", "detail_split_fraction", "detail_split_offset"}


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
    score = split_scores(sums, min_radius=4, max_radius=0, close_weight=0)
    assert score.tolist() == [0, 6, 12, 0]
    capped = split_scores(sums, min_radius=4, max_radius=6, close_weight=0)
    assert capped.tolist() == [0, 2, 4, 0]
    weighted = split_scores(sums, min_radius=4, max_radius=0, close_weight=1)
    assert close_scores(sums.closest)[2] == 1
    assert weighted[2] == pytest.approx(24)
