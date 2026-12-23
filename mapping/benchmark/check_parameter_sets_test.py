"""Tests for the checks before a parameter-set comparison."""

import pytest

from common.parameters import apply_overrides, load_parameters, parameters_to_complete_text
from mapping.benchmark.check_parameter_sets import check_parameter_sets

SETS = ["fast opacities_lr=0.005 min_opacity=0.01", "slow opacities_lr=0.001"]


@pytest.fixture
def parameters_path(tmp_path):
    path = tmp_path / "base.proto.txt"
    path.write_text("background_color { red: 1.0 }\n")
    return path


@pytest.fixture
def trained(tmp_path, parameters_path):
    """The sweep directory, with the first set trained at 2000 iterations."""
    run_dir = tmp_path / "fast"
    run_dir.mkdir()
    parameters = apply_overrides(
        load_parameters(parameters_path), [*SETS[0].split()[1:], "iterations=2000"])
    (run_dir / "cfg.proto.txt").write_text(parameters_to_complete_text(parameters))
    (run_dir / "stats").mkdir()
    (run_dir / "stats/val_step1999.json").touch()
    return tmp_path


def test_unchanged_sets_pass(trained, parameters_path):
    sets = [f"{parameter_set} iterations=2000 --cache_images" for parameter_set in SETS]
    assert check_parameter_sets(trained, parameters_path, sets) == []


def test_changed_set_and_changed_extra_field_are_reported(trained, parameters_path):
    sets = ["fast opacities_lr=0.02 min_opacity=0.01 iterations=3000", SETS[1]]
    (problem,) = check_parameter_sets(trained, parameters_path, sets)
    assert "opacities_lr: trained with 0.005, now 0.02" in problem
    assert "trained with 2000, now 3000" in problem
    assert "min_opacity" not in problem


def test_only_skipped_runs_are_checked(trained, parameters_path):
    (trained / "fast/stats/val_step1999.json").unlink()
    assert check_parameter_sets(trained, parameters_path, SETS) == []
    (trained / "fast/sweep_status.txt").write_text("exit_status 1\nwall_seconds 5\n")
    assert len(check_parameter_sets(trained, parameters_path, SETS)) == 1


@pytest.mark.parametrize("sets", [SETS[:1], [f"set{i}" for i in range(9)], [SETS[0], SETS[0]]])
def test_set_count_and_names(tmp_path, parameters_path, sets):
    assert len(check_parameter_sets(tmp_path, parameters_path, sets)) == 1
