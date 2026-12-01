"""Tests for the JobParameters text-protobuf helpers."""

import pytest

from gsplat_server.parameters import (
    apply_overrides,
    DEFAULT_PARAMETERS_PATH,
    load_default_parameters,
    load_parameters,
    parameters_from_dict,
    parameters_to_dict,
    parameters_to_complete_text,
    parameters_to_text,
)
from gsplat_server.proto import gsplat_pb2


def test_defaults_carry_the_shipped_values():
    parameters = load_default_parameters()
    # assert parameters.iterations == 30000
    assert parameters.sh_degree == 3
    assert parameters.ssim_lambda == pytest.approx(0.5)
    assert parameters.means_lr == pytest.approx(1.6e-4)
    assert parameters.scales_lr == pytest.approx(5e-3)
    assert parameters.opacities_lr == pytest.approx(5e-3)
    assert parameters.quats_lr == pytest.approx(1e-3)
    assert parameters.sh0_lr == pytest.approx(2.5e-3)
    assert parameters.shN_lr == pytest.approx(1.25e-4)
    assert parameters.pose_opt_lr == pytest.approx(1e-5)
    assert parameters.strategy == gsplat_pb2.STRATEGY_MCMC
    assert parameters.min_opacity == pytest.approx(0.01)
    assert parameters.absgrad is True
    assert parameters.test_every == 8
    assert parameters.opacity_reg_weight == pytest.approx(0.01)
    assert parameters.scale_reg_weight == pytest.approx(0.01)
    assert parameters.stop_regularization_after_refinement is False


def test_omitted_fields_keep_the_default_rather_than_proto3_zero(tmp_path):
    """The layering load_parameters exists for: a partial file is not a reset."""
    path = tmp_path / "partial.textproto"
    path.write_text("iterations: 7000\n")

    parameters = load_parameters(path)

    assert parameters.iterations == 7000
    assert parameters.sh_degree == 3
    assert parameters.ssim_lambda == pytest.approx(0.5)
    assert parameters.means_lr == pytest.approx(1.6e-4)
    assert parameters.strategy == gsplat_pb2.STRATEGY_MCMC


def test_named_fields_override_the_default(tmp_path):
    path = tmp_path / "override.textproto"
    path.write_text(
        "strategy: STRATEGY_DEFAULT\nsh_degree: 1\nabsgrad: false\n"
        "means_lr: 0.0003\npose_opt_lr: 0.00002\n"
    )

    parameters = load_parameters(path)

    assert parameters.strategy == gsplat_pb2.STRATEGY_DEFAULT
    assert parameters.sh_degree == 1
    assert parameters.absgrad is False
    assert parameters.means_lr == pytest.approx(3e-4)
    assert parameters.pose_opt_lr == pytest.approx(2e-5)
    assert parameters.iterations == 30000


def test_mcmc_min_opacity_override(tmp_path):
    path = tmp_path / "mcmc.textproto"
    path.write_text("min_opacity: 0.02\n")

    parameters = load_parameters(path)

    assert parameters.strategy == gsplat_pb2.STRATEGY_MCMC
    assert parameters.min_opacity == pytest.approx(0.02)


def test_regularization_weights_override_independently(tmp_path):
    path = tmp_path / "regularization.textproto"
    path.write_text("opacity_reg_weight: 0\nscale_reg_weight: 0.03\n")

    parameters = load_parameters(path)

    assert parameters.opacity_reg_weight == 0
    assert parameters.scale_reg_weight == pytest.approx(0.03)


@pytest.mark.parametrize("name", sorted(
    path.name for path in (DEFAULT_PARAMETERS_PATH.parent).glob("*.proto.txt")))
def test_shipped_configs_parse(name):
    load_parameters(DEFAULT_PARAMETERS_PATH.parent / name)


def test_unknown_field_is_rejected(tmp_path):
    path = tmp_path / "typo.textproto"
    path.write_text("iteration_count: 10\n")

    with pytest.raises(Exception):
        load_parameters(path)


def test_dict_round_trip_keeps_snake_case_names():
    parameters = parameters_from_dict({"iterations": 500, "sh_degree": 2})

    assert parameters.iterations == 500
    assert parameters_to_dict(parameters) == {"iterations": 500, "sh_degree": 2}


def test_dict_round_trip_preserves_the_enum():
    parameters = parameters_from_dict({"strategy": "STRATEGY_MCMC", "cap_max": 1000})

    assert parameters.strategy == gsplat_pb2.STRATEGY_MCMC
    assert parameters_to_dict(parameters)["strategy"] == "STRATEGY_MCMC"


def test_defaults_survive_a_text_round_trip(tmp_path):
    original = load_default_parameters()
    path = tmp_path / "round_trip.textproto"
    path.write_text(parameters_to_text(original))

    assert load_parameters(path) == original


def test_dict_of_defaults_reparses_to_the_same_message():
    original = load_default_parameters()

    assert parameters_from_dict(parameters_to_dict(original)) == original


def test_complete_text_keeps_zeros_over_nonzero_defaults(tmp_path):
    parameters = load_default_parameters()
    parameters.opacity_reg_weight = 0
    parameters.absgrad = False
    parameters.strategy = gsplat_pb2.STRATEGY_DEFAULT
    path = tmp_path / "resolved.proto.txt"
    path.write_text(parameters_to_complete_text(parameters))

    assert load_parameters(path) == parameters


def test_overrides_replace_scalars_enums_and_repeated_fields():
    parameters = load_default_parameters()
    parameters.mcmc_prune_steps[:] = [5000]
    apply_overrides(parameters, [
        "iterations=1000",
        "sh_degree=0",
        "strategy=STRATEGY_DEFAULT",
        "mcmc_prune_steps=[10000, 20000]",
    ])
    assert parameters.iterations == 1000
    assert parameters.sh_degree == 0
    assert parameters.strategy == gsplat_pb2.STRATEGY_DEFAULT
    assert list(parameters.mcmc_prune_steps) == [10000, 20000]


def test_override_of_an_unknown_field_is_rejected():
    with pytest.raises(ValueError):
        apply_overrides(load_default_parameters(), ["iteration_count=10"])
