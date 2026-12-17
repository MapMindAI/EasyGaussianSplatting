from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from gsplat_server.parameters import load_default_parameters, load_parameters, parameters_to_complete_text
from gsplat_server.proto import gsplat_pb2
from mapping.backend.error_aware_mcmc import (
    ErrorAwareRefinement,
    UNOBSERVED_GROUP,
    depth_groups,
    error_aware_mcmc_active,
    observation_groups,
    validate_error_aware_configuration,
    validate_error_aware_mcmc,
)


def enabled_parameters():
    parameters = load_default_parameters()
    parameters.mcmc_error_enabled = True
    return parameters


def test_error_aware_mcmc_is_off_by_default():
    parameters = load_default_parameters()
    validate_error_aware_mcmc(parameters)
    assert not error_aware_mcmc_active(parameters)
    assert parameters.random_seed == 42


def test_zero_mix_bypasses_error_aware_mcmc():
    parameters = enabled_parameters()
    parameters.mcmc_error_mix = 0
    validate_error_aware_mcmc(parameters)
    assert not error_aware_mcmc_active(parameters)


def test_error_aware_settings_survive_parameter_loading(tmp_path):
    parameters = enabled_parameters()
    parameters.mcmc_error_relocate = False
    parameters.mcmc_error_mix = 0.25
    path = tmp_path / "parameters.proto.txt"
    path.write_text(parameters_to_complete_text(parameters))
    loaded = load_parameters(path)
    assert error_aware_mcmc_active(loaded)
    assert not loaded.mcmc_error_relocate and loaded.mcmc_error_add
    assert loaded.mcmc_error_mix == pytest.approx(0.25)
    assert loaded.mcmc_error_warmup_iter == 1000 and loaded.mcmc_error_detail_weight == 0
    assert loaded.mcmc_error_coverage_tau == pytest.approx(8)
    assert loaded.mcmc_error_decay == pytest.approx(0.9)


@pytest.mark.parametrize("field,value", [
    ("strategy", gsplat_pb2.STRATEGY_DEFAULT),
    ("mcmc_error_mix", -0.1), ("mcmc_error_mix", 1.1), ("mcmc_error_mix", float("nan")),
    ("mcmc_error_coverage_tau", 0), ("mcmc_error_warmup_iter", -1),
    ("mcmc_error_decay", -0.1), ("mcmc_error_decay", 1.5),
    ("mcmc_error_detail_weight", -0.5), ("mcmc_error_detail_weight", float("nan")),
    ("mcmc_prune_every", 1000),
])
def test_invalid_error_aware_parameters_are_rejected(field, value):
    parameters = enabled_parameters()
    setattr(parameters, field, value)
    with pytest.raises(ValueError):
        validate_error_aware_mcmc(parameters)


def test_error_aware_mcmc_needs_relocation_or_addition():
    parameters = enabled_parameters()
    parameters.mcmc_error_relocate = parameters.mcmc_error_add = False
    with pytest.raises(ValueError, match="mcmc_error_relocate"):
        validate_error_aware_mcmc(parameters)


@pytest.mark.parametrize("change", [
    {"patch_size": 256}, {"camera_model": "fisheye"}, {"with_ut": True},
    {"random_bkgd": True}, {"post_processing": "bilateral_grid"}, {"batch_size": 2},
])
def test_unsupported_training_modes_are_rejected(change):
    configuration = SimpleNamespace(**{
        "patch_size": None, "with_eval3d": False, "with_ut": False, "camera_model": "pinhole",
        "random_bkgd": False, "post_processing": None, "batch_size": 1, **change,
    })
    with pytest.raises(ValueError):
        validate_error_aware_configuration(configuration, 1)


def test_depth_groups_split_by_tertile_and_keep_unobserved_apart():
    labels = depth_groups([1, 2, 3, 4, 5, 6, np.nan])
    assert labels.tolist() == ["close", "close", "medium", "medium", "far", "far", UNOBSERVED_GROUP]


def make_parser(tmp_path, depths):
    # Camera i looks down +z from the origin at a point at depth depths[i].
    points = np.array([[0, 0, depth] for depth in depths], dtype=np.float64)
    return SimpleNamespace(
        data_dir=str(tmp_path), image_names=[f"front/{index:03d}.jpg" for index in range(len(depths))],
        camtoworlds=np.stack([np.eye(4)] * len(depths)), points=points,
        point_indices={f"front/{index:03d}.jpg": np.array([index]) for index in range(len(depths))},
    )


def test_observation_groups_come_from_sfm_depth(tmp_path):
    parser = make_parser(tmp_path, [9, 1, 5])
    assert observation_groups(parser).tolist() == ["far", "close", "medium"]


def test_observation_group_manifest_overrides_geometry(tmp_path):
    parser = make_parser(tmp_path, [9, 1, 5])
    (tmp_path / "observation_groups.txt").write_text("front/000.jpg flight_a\nfront/002.jpg flight_b\n")
    assert observation_groups(parser).tolist() == ["flight_a", "unlisted", "flight_b"]


def test_rgb_error_alone_without_a_detail_weight():
    torch = pytest.importorskip("torch")
    from mapping.backend.error_aware_mcmc import error_map

    render = torch.zeros(4, 4, 3)
    truth = torch.zeros(4, 4, 3)
    truth[..., 0] = 0.3
    error, rgb_error, detail_error = error_map(render, truth, torch.ones(4, 4, dtype=torch.bool), 0)
    torch.testing.assert_close(error, torch.full((4, 4), 0.1))
    assert rgb_error is error and detail_error is None


def test_detail_error_marks_missing_edges_away_from_invalid_neighbourhoods():
    torch = pytest.importorskip("torch")
    from mapping.backend.error_aware_mcmc import error_map

    # A vertical edge the render lacks, a uniform colour offset everywhere, and a masked last row.
    truth = torch.full((8, 8, 3), 0.2)
    truth[:, 4:] = 0.8
    render = torch.full((8, 8, 3), 0.25)
    valid = torch.ones(8, 8, dtype=torch.bool)
    valid[7] = False
    error, rgb_error, detail_error = error_map(render, truth, valid, 0.5)
    # Detail appears only beside the edge, inside the image and off the mask's neighbourhood.
    assert (detail_error[1:6, 3:5] > 0).all()
    assert (detail_error[:, :3] == 0).all() and (detail_error[:, 5:] == 0).all()
    assert (detail_error[0] == 0).all() and (detail_error[6:] == 0).all()
    # Rescaled to the view's mean RGB error over their own valid pixels.
    assert detail_error[1:6, 1:7].mean() == pytest.approx(float(rgb_error[valid].mean()), rel=1e-5)
    torch.testing.assert_close(error, rgb_error + 0.5 * detail_error)


def test_error_scores_normalize_by_p95_and_weigh_reliability():
    torch = pytest.importorskip("torch")
    from mapping.backend.error_aware_mcmc import error_scores

    coverage = torch.tensor([100.0, 100.0, 100.0, 1.0, 0.0])
    mean_error = torch.tensor([0.1, 0.2, 0.4, 0.4, 0.0])
    error_sum = mean_error * coverage
    score, statistics = error_scores(error_sum, coverage, tau=8)
    torch.testing.assert_close(error_sum, mean_error * coverage)
    assert statistics["observed"] == 4
    # P95 of the supported errors [0.1, 0.2, 0.4] is 0.38; their clamped ratios average the prior.
    prior = (0.1 / 0.38 + 0.2 / 0.38 + 1) / 3
    assert statistics["prior_score"] == pytest.approx(prior, rel=1e-4)
    # An unseen Gaussian scores the prior.
    assert score[4] == pytest.approx(prior, rel=1e-4)
    assert score[2] == pytest.approx(100 / 108 + 8 / 108 * prior, rel=1e-4)
    assert score[0] < score[1] < score[2]
    # Same error, far less coverage: the score stays near the prior.
    assert score[3] == pytest.approx(1 / 9 + 8 / 9 * prior, rel=1e-4)


@pytest.mark.parametrize("coverage,error,reason", [
    ([0.0, 0.0], [0.0, 0.0], "coverage tau"),
    ([10.0, 10.0], [0.0, 0.0], "zero"),
])
def test_unsupported_error_scores_fall_back(coverage, error, reason):
    torch = pytest.importorskip("torch")
    from mapping.backend.error_aware_mcmc import error_scores

    coverage = torch.tensor(coverage)
    score, statistics = error_scores(torch.tensor(error) * coverage, coverage, tau=8)
    assert score is None and reason in statistics["fallback"]


def test_target_weights_mix_opacity_and_error_distributions():
    torch = pytest.importorskip("torch")
    from mapping.backend.error_aware_mcmc import target_weights

    opacity = torch.tensor([0.5, 0.5, 0.2, 0.8])
    score = torch.tensor([0.0, 1.0, 0.5, 0.0])
    weights = target_weights(opacity, score, 0.5)
    assert weights.sum().item() == pytest.approx(1)
    torch.testing.assert_close(target_weights(opacity, score, 0.0), opacity / opacity.sum())
    assert weights[1] > weights[0] and weights[2] > (opacity / opacity.sum())[2]
    # Without a scored candidate the opacity distribution is used as is.
    assert target_weights(opacity, torch.zeros(4), 0.5) is opacity


def test_expected_scores_reference_the_opacity_draw():
    torch = pytest.importorskip("torch")
    from mapping.backend.error_aware_mcmc import expected_scores, target_weights

    opacity = torch.tensor([0.1, 0.9])
    score = torch.tensor([1.0, 0.0])
    # The unweighted mean is 0.5; upstream MCMC draws the first only 10 % of the time.
    expected = expected_scores(opacity, opacity, score)
    assert expected["mcmc_expected_error_score"] == pytest.approx(0.1)
    assert expected["expected_error_score"] == pytest.approx(0.1)
    # Half the draws by opacity·score, which only the first has: 0.5 · 0.1 + 0.5 · 1.
    mixed = expected_scores(opacity, target_weights(opacity, score, 0.5), score)
    assert mixed["expected_error_score"] == pytest.approx(0.55)


@dataclass
class StandInStrategy:
    cap_max: int = 10
    refine_every: int = 100
    refine_stop_iter: int = 0

    def step_post_backward(self, params, optimizers, state, step, info, lr, scene=None):
        self._relocate_gs(params)
        self._add_new_gs(params)

    def _relocate_gs(self, params):
        return "upstream relocate"

    def _add_new_gs(self, params):
        return "upstream add"


def test_attach_redirects_refinement_and_keeps_the_dumped_config():
    yaml = pytest.importorskip("yaml")
    strategy = StandInStrategy()
    dumped = yaml.dump({"strategy": strategy})
    refinement = ErrorAwareRefinement.__new__(ErrorAwareRefinement)
    refinement.strategy = strategy
    refinement.parameters = enabled_parameters()
    refinement.training_view = {"info": {}}
    calls = []
    refinement.relocate_gs = lambda params: calls.append(("relocate", refinement.step))
    refinement.add_new_gs = lambda params: calls.append(("add", refinement.step))
    refinement.attach()

    assert isinstance(strategy, StandInStrategy)
    # simple_trainer yaml-dumps the strategy into cfg.yml.
    assert yaml.dump({"strategy": strategy}) == dumped
    strategy.step_post_backward({}, {}, {}, 7, {}, 0.1)
    assert calls == [("relocate", 7), ("add", 7)]
    assert refinement.event is None and refinement.training_view == {}
    assert refinement.original_relocate({}) == "upstream relocate"


def test_forgetting_clears_changed_rows_and_extends_to_added_ones():
    torch = pytest.importorskip("torch")
    refinement = ErrorAwareRefinement.__new__(ErrorAwareRefinement)
    refinement.error_sum = torch.tensor([1.0, 2.0, 3.0])
    refinement.coverage_sum = torch.tensor([4.0, 5.0, 6.0])
    refinement.group_bits = torch.tensor([1, 3, 2], dtype=torch.uint8)
    refinement.forget(torch.tensor([1]), count=5)
    torch.testing.assert_close(refinement.error_sum, torch.tensor([1.0, 0, 3, 0, 0]))
    torch.testing.assert_close(refinement.coverage_sum, torch.tensor([4.0, 0, 6, 0, 0]))
    assert refinement.group_bits.tolist() == [1, 0, 2, 0, 0]
