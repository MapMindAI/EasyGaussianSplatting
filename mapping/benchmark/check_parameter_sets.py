#!/usr/bin/env python3
"""Check compare_parameter_sets.sh's sets before hours of training.

Rejects a set count the report cannot show, repeated names, and a set whose
trained run, which would be skipped, used other parameters.
"""

import re
import sys
from pathlib import Path

from common.parameters import apply_overrides, load_parameters
from mapping.benchmark.comparison_report import MAXIMUM_RUNS
from mapping.benchmark.summarize_gsplat_sweep import read_status


def format_value(value):
    return f"{value:g}" if isinstance(value, float) else str(value).replace("\n", " ").strip()


def changed_fields(trained, requested):
    return [
        f"{field.name}: trained with {format_value(getattr(trained, field.name))}, "
        f"now {format_value(getattr(requested, field.name))}"
        for field in requested.DESCRIPTOR.fields
        if getattr(trained, field.name) != getattr(requested, field.name)
    ]


def will_be_skipped(run_dir):
    """As train_sweep_run in sweep_common.sh decides."""
    return (
        any((run_dir / "stats").glob("val_step*.json"))
        or read_status(run_dir / "sweep_status.txt").get("exit_status", "0") != "0"
    )


def check_parameter_sets(sweep_dir, parameters_path, parameter_sets):
    """The problems found, as one message each; a set is "<name> field=value... [trainer flags...]"."""
    sets = [parameter_set.split() for parameter_set in parameter_sets]
    names = [name for name, *_ in sets]
    problems = []
    if not 2 <= len(sets) <= MAXIMUM_RUNS:
        problems.append(f"The report compares 2 to {MAXIMUM_RUNS} sets, got {len(sets)}")
    if len(set(names)) < len(names):
        problems.append(f"Set names repeat: {' '.join(names)}")
    for name, *arguments in sets:
        # As gsplat_train.sh tells overrides from trainer flags.
        overrides = [a for a in arguments if re.match(r"[A-Za-z_][A-Za-z0-9_]*=", a)]
        requested = apply_overrides(load_parameters(parameters_path), overrides)
        run_dir = sweep_dir / name
        if not will_be_skipped(run_dir) or not (run_dir / "cfg.proto.txt").exists():
            continue
        changes = changed_fields(load_parameters(run_dir / "cfg.proto.txt"), requested)
        if changes:
            problems.append("\n  ".join(
                [f"{name} was trained with other parameters; rename the set or delete {run_dir}:",
                 *changes]))
    return problems


def main():
    sweep_dir, parameters_path, *parameter_sets = sys.argv[1:]
    problems = check_parameter_sets(Path(sweep_dir), parameters_path, parameter_sets)
    if problems:
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()
