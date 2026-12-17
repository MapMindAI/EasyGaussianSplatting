#!/usr/bin/env python3
"""Markdown report of an error-aware MCMC sweep, by observation group, face, and flight.

Reads each run's per-image metrics from <run>/renders_test_every_<N>/stats/
(evaluate_sweep.sh), its training stats and sweep_status.txt, and its
error_aware_mcmc/events.jsonl. Views are labelled close/medium/far like the
trainer's scoring groups (<workspace>/observation_groups.txt when present,
else tertiles of median SfM depth), by cube face, and by flight (the image
path above the face folder). "Held out" means never trained on: a multiple
of the run's own test_every in the sorted image list. Each run is compared
with the baseline run of its seed (`_seed<N>` suffix) when there is one.

Usage: python3 -m mapping.benchmark.summarize_error_aware_mcmc <sweep_dir> <workspace>
           [--baseline E0_baseline] [--evaluate-every 8] > report.md
"""

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from mapping.backend.error_aware_mcmc import OBSERVATION_GROUPS_NAME, depth_groups, read_group_manifest
from mapping.benchmark.summarize_gsplat_sweep import latest_step_file, read_json, read_status, table
from mapping.block.workspaces import held_out
from mapping.panorama_database import DEFAULT_FACES

METRICS = ("psnr", "ssim", "lpips")
METRIC_HEADINGS = ["Views", "PSNR", "ΔPSNR", "SSIM", "LPIPS", "ΔLPIPS"]
SEED_SUFFIX = re.compile(r"_seed\d+$")


def face_and_flight(name):
    parts = Path(name).parts
    for index, part in enumerate(parts[:-1]):
        if part in DEFAULT_FACES:
            return part, "/".join(parts[:index]) or "-"
    return "-", "-"


def median_depth(depths):
    """Median of the positive depths, as the trainer's observation groups take it."""
    depths = depths[depths > 0]
    return np.median(depths) if len(depths) else np.nan


def observation_labels(workspace, observations):
    """{image name: group} for every name in `observations` (generate_depth.observed_depths)."""
    names = sorted(observations)
    manifest = Path(workspace) / OBSERVATION_GROUPS_NAME
    if manifest.exists():
        groups = read_group_manifest(manifest)
        return {name: groups.get(name, "unlisted") for name in names}
    return dict(zip(names, depth_groups([median_depth(observations[name].depths) for name in names])))


def read_run(run_dir, evaluate_every):
    per_image = latest_step_file(run_dir / f"renders_test_every_{evaluate_every}" / "stats",
                                 "val_step*_per_image.csv")
    if per_image is None:
        return None
    with per_image.open() as stream:
        rows = {row["image"]: {metric: float(row[metric]) for metric in METRICS}
                for row in csv.DictReader(stream)}
    configuration = (run_dir / "cfg.proto.txt").read_text()
    test_every = int(re.search(r"^test_every: (\d+)", configuration, re.M).group(1))
    run = {"name": run_dir.name, "rows": rows, "test_every": test_every}
    stats = read_json(latest_step_file(run_dir / "stats", "train_step*_rank0.json"))
    run.update(gaussians=stats.get("num_GS"), memory=stats.get("mem"))
    wall_seconds = read_status(run_dir / "sweep_status.txt").get("wall_seconds")
    if wall_seconds:
        run["wall_seconds"] = int(wall_seconds)
    events = run_dir / "error_aware_mcmc" / "events.jsonl"
    if events.exists():
        run["events"] = [json.loads(line) for line in events.read_text().splitlines()]
    return run


def means(rows, names):
    values = [rows[name] for name in names if name in rows]
    if not values:
        return None
    return {"views": len(values), **{metric: float(np.mean([value[metric] for value in values]))
                                     for metric in METRICS}}


def metric_cells(result, baseline):
    if result is None:
        return ["0", "-", "-", "-", "-", "-"]
    delta = (lambda metric: f"{result[metric] - baseline[metric]:+.3f}") if baseline else (lambda _: "-")
    return [str(result["views"]), f"{result['psnr']:.2f}", delta("psnr"), f"{result['ssim']:.4f}",
            f"{result['lpips']:.4f}", delta("lpips")]


def paired_baselines(runs, baseline_name):
    """{run name: the baseline run of its seed, else `baseline_name`'s run, else None}."""
    by_name = {run["name"]: run for run in runs}
    baselines = {}
    for run in runs:
        seed = SEED_SUFFIX.search(run["name"])
        baselines[run["name"]] = by_name.get(baseline_name + seed.group(0) if seed else baseline_name,
                                             by_name.get(baseline_name))
    return baselines


def baseline_means(baseline, scope):
    return means(baseline["rows"], scope(baseline)) if baseline else None


def grouped_section(title, runs, baselines, labels, scope):
    groups = sorted(set(labels.values()))
    rows = []
    for group in groups:
        def in_group(run):
            return [name for name in scope(run) if labels.get(name) == group]

        for run in runs:
            rows.append([group, f"`{run['name']}`", *metric_cells(means(run["rows"], in_group(run)),
                                                                  baseline_means(baselines[run["name"]], in_group))])
    return f"## {title}\n\n" + table(["Group", "Run", *METRIC_HEADINGS], rows)


def overall_section(runs, baselines, scope, title):
    rows = []
    for run in runs:
        baseline = baselines[run["name"]]
        rows.append([f"`{run['name']}`", f"`{baseline['name']}`" if baseline else "-",
                     *metric_cells(means(run["rows"], scope(run)), baseline_means(baseline, scope)),
                     f"{run.get('gaussians') or '-'}",
                     f"{run['wall_seconds'] / 3600:.2f} h" if "wall_seconds" in run else "-",
                     f"{run['memory']:.1f} GB" if run.get("memory") else "-"])
    return f"## {title}\n\n" + table(["Run", "Baseline", *METRIC_HEADINGS, "Gaussians", "Wall time",
                                        "Peak memory"], rows)


def seed_section(runs, baselines, scope):
    configurations = defaultdict(list)
    for run in runs:
        result = means(run["rows"], scope(run))
        if result:
            configurations[SEED_SUFFIX.sub("", run["name"])].append(
                (result, baseline_means(baselines[run["name"]], scope)))
    rows = []
    for name, seeds in configurations.items():
        if len(seeds) < 2:
            continue
        deltas = {metric: [result[metric] - base[metric] for result, base in seeds if base]
                  for metric in ("psnr", "lpips")}
        rows.append([f"`{name}`", str(len(seeds)),
                     *(f"{np.mean([result[metric] for result, _ in seeds]):.3f} ± "
                       f"{np.std([result[metric] for result, _ in seeds], ddof=1):.3f}" for metric in METRICS),
                     f"{np.mean(deltas['psnr']):+.3f}" if deltas["psnr"] else "-",
                     " / ".join(f"{delta:+.3f}" for delta in deltas["psnr"]) or "-",
                     f"{np.mean(deltas['lpips']):+.4f}" if deltas["lpips"] else "-"])
    if not rows:
        return ""
    return ("## Across seeds (held-out views)\n\nMean ± sample standard deviation over seeds; Δ is the mean "
            "change from each seed's own baseline.\n\n"
            + table(["Configuration", "Seeds", "PSNR", "SSIM", "LPIPS", "ΔPSNR", "ΔPSNR per seed", "ΔLPIPS"], rows))


def events_section(runs):
    rows = []
    for run in runs:
        events = run.get("events")
        if not events:
            continue
        scored = [event for event in events if "fallback" not in event]
        relocation = [event for event in scored if event.get("relocation_targets", {}).get("count")]
        addition = [event for event in scored if event.get("addition_targets", {}).get("count")]

        def lift(selected, key):
            targets = [event[f"{key}_targets"] for event in selected]
            ratios = [target["expected_error_score"] / target["mcmc_expected_error_score"]
                      for target in targets if target.get("mcmc_expected_error_score")]
            return f"{statistics.mean(ratios):.3f}" if ratios else "-"

        rows.append([
            f"`{run['name']}`", str(len(events)), str(len(events) - len(scored)),
            f"{statistics.mean(event['observed_fraction'] for event in events):.2f}",
            f"{sum(event['scoring_seconds'] for event in events) / 60:.1f} min",
            f"{statistics.mean(event['scoring_seconds'] for event in events):.2f} s",
            lift(relocation, "relocation"), lift(addition, "addition"),
            f"{max(event.get('peak_after_event_gib', 0) for event in events):.2f} GiB",
            f"{max(event['peak_after_scoring_gib'] - event['peak_before_gib'] for event in events):.2f} GiB",
        ])
    if not rows:
        return ""
    return ("## Refinement events\n\nTarget lift: a parent's expected error score under the error-aware "
            "draw over that under upstream MCMC's opacity draw; above 1 means capacity went to "
            "higher-error Gaussians. Events logged before this reference was recorded show -.\n\n"
            + table(["Run", "Events", "Fallbacks", "Observed", "Scoring total", "Scoring / event",
                     "Relocation lift", "Addition lift", "Peak after event", "Peak raised by scoring"], rows))


def build_report(runs, baseline_name, labels, faces, flights):
    baselines = paired_baselines(runs, baseline_name)
    held_out_by_test_every = {}

    def never_trained(run):
        if run["test_every"] not in held_out_by_test_every:
            held_out_by_test_every[run["test_every"]] = held_out(labels, run["test_every"])
        return sorted(set(run["rows"]) & held_out_by_test_every[run["test_every"]])

    sections = [
        "# Error-aware MCMC sweep",
        f"Deltas are against the `{baseline_name}` run of the same seed, on the same views"
        + ("." if any(baselines.values()) else f" (`{baseline_name}` not found)."),
        overall_section(runs, baselines, never_trained, "Held-out views"),
        overall_section(runs, baselines, lambda run: list(run["rows"]), "Every evaluated view (some trained on)"),
        seed_section(runs, baselines, never_trained),
        grouped_section("Held-out views by observation distance", runs, baselines, labels, never_trained),
        grouped_section("Held-out views by face", runs, baselines, faces, never_trained),
        grouped_section("Held-out views by flight", runs, baselines, flights, never_trained),
        events_section(runs),
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--baseline", default="E0_baseline")
    parser.add_argument("--evaluate-every", type=int, default=8)
    args = parser.parse_args(arguments)
    runs = [run for run_dir in sorted(args.sweep_dir.iterdir()) if run_dir.is_dir()
            and (run := read_run(run_dir, args.evaluate_every)) is not None]
    import pycolmap
    from mapping.depth.generate_depth import observed_depths

    _, observations = observed_depths(pycolmap.Reconstruction(args.workspace / "sparse" / "0"))
    labels = observation_labels(args.workspace, observations)
    faces, flights = {}, {}
    for name in labels:
        faces[name], flights[name] = face_and_flight(name)
    print(build_report(runs, args.baseline, labels, faces, flights), end="")


if __name__ == "__main__":
    main()
