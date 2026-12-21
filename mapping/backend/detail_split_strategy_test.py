import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
strategy_module = pytest.importorskip("gsplat.strategy")

from mapping.backend.detail_split import (  # noqa: E402
    CHILD_OPACITY,
    SignalSums,
    long_axis_children,
    long_axis_split,
)
from mapping.backend.detail_split_strategy import DetailSplitMCMCStrategy  # noqa: E402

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


def test_refinement_splits_the_top_score_into_a_dead_row_and_restarts_the_sums(tmp_path):
    params, optimizers = gaussians([0.8, 0.001, 0.5, 0.9])
    log = tmp_path / "detail_split.jsonl"
    strategy = DetailSplitMCMCStrategy.from_strategy(
        strategy_module.MCMCStrategy(cap_max=4), PARAMETERS, log)
    strategy.current_step = 600
    strategy.sums = SignalSums(4, "cpu")
    # Gaussian 2 scores 3 · (10 − 4), above Gaussian 0's and 3's.
    strategy.sums.add(torch.tensor([0, 2, 3]), torch.ones(3), torch.tensor([1.0, 3, 2]),
                      torch.tensor([10.0, 10, 3]), torch.ones(3))
    parent = params["means"][2].detach().clone()
    assert strategy._relocate_gs(params, optimizers, binoms=None) == 0
    means = params["means"].detach()
    assert torch.allclose(means[1] + means[2], 2 * parent)
    assert torch.sigmoid(params["opacities"][1]) > strategy.min_opacity
    record = json.loads(log.read_text())
    assert (record["dead"], record["eligible"], record["split"], record["relocated"]) == (1, 2, 1, 0)
    assert record["split_gradient"] == 3 and record["eligible_gradient"] == 2
    assert strategy._add_new_gs(params, optimizers, binoms=None) == 0
    assert strategy.sums is None
    assert set(strategy.__getstate__()) >= {"cap_max", "detail_split_fraction", "detail_split_offset"}
