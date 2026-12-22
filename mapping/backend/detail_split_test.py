from types import SimpleNamespace

import pytest

from common.parameters import load_default_parameters, load_parameters
from common.proto import gsplat_pb2
from mapping.backend.detail_split import (
    validate_detail_split,
    validate_detail_split_configuration,
)


def enabled_parameters(**fields):
    parameters = load_default_parameters()
    parameters.strategy = gsplat_pb2.STRATEGY_MCMC
    parameters.mcmc_detail_split_enabled = True
    for name, value in fields.items():
        setattr(parameters, name, value)
    return parameters


def test_off_by_default_and_on_in_the_large_config():
    assert not load_default_parameters().mcmc_detail_split_enabled
    large = load_parameters("config/gsplat_train_large.proto.txt")
    assert large.mcmc_detail_split_enabled and large.mcmc_detail_split_max_radius == 8
    validate_detail_split(large)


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
