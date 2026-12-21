#!/usr/bin/env python3
"""Markdown report of the detail-aware splitting benchmark (doc/detail_split_mcmc.md).

Per-view metrics of every run under a sweep directory, by distance tercile
and cube face, each compared view by view with the baseline run of the same
seed and averaged over seeds; then the split statistics and cost.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from mapping.backend.detail_split import LOG_NAME, SIGNALS, VIEW_DEPTHS_NAME
from mapping.backend.per_image_metrics import METRICS
from mapping.benchmark.summarize_gsplat_sweep import latest_step_file, read_json, read_status, table

SEED_SUFFIX = re.compile(r"_seed\d+$")
EVALUATIONS = (("Held-out views (test_every 64, never trained on)", "stats"),
               ("Every 8th view (mostly trained on)", "renders_test_every_8/stats"))


def read_per_image(stats_dir):
    path = latest_step_file(stats_dir, "val_step*_per_image.csv")
    if path is None:
        return {}
    with path.open() as stream:
        return {row["image"]: {name: float(row[name]) for name in METRICS} for row in csv.DictReader(stream)}


def read_view_depths(path):
    """Median depth by image, leaving out images without one."""
    with path.open() as stream:
        depths = {row["image"]: float(row["median_depth"]) for row in csv.DictReader(stream)}
    return {image: depth for image, depth in depths.items() if math.isfinite(depth)}


def view_groups(images, depths):
    """Image lists by distance tercile and cube face; empty groups left out."""
    groups = {"all": list(images)}
    known = [image for image in images if image in depths]
    if known:
        low, high = np.percentile([depths[image] for image in known], [100 / 3, 200 / 3])
        groups[f"close (≤ {low:.1f})"] = [image for image in known if depths[image] <= low]
        groups["medium"] = [image for image in known if low < depths[image] <= high]
        groups[f"far (> {high:.1f})"] = [image for image in known if depths[image] > high]
    for face in sorted({image.split("/")[0] for image in images if "/" in image}):
        groups[f"face {face}"] = [image for image in images if image.startswith(f"{face}/")]
    return {label: members for label, members in groups.items() if members}


def compare(run, baseline, images):
    """Mean metrics of `run` on `images`, and their mean per-view change from `baseline`."""
    shared = [image for image in images if image in run and image in baseline]
    if not shared:
        return None
    row = {"views": len(shared)}
    for name in METRICS:
        row[name] = float(np.mean([run[image][name] for image in shared]))
        row[f"{name}_change"] = float(np.mean([run[image][name] - baseline[image][name] for image in shared]))
    row["not_worse"] = sum(run[image]["psnr"] >= baseline[image]["psnr"] for image in shared)
    return row


def configuration_of(name):
    return SEED_SUFFIX.sub("", name)


def matching_baseline(name, baseline_name, runs):
    """The baseline run with `name`'s seed, else the baseline run itself."""
    match = SEED_SUFFIX.search(name)
    paired = baseline_name + (match.group(0) if match else "")
    return paired if paired in runs else baseline_name


def metric_section(runs, baseline_name, stats_path, depths):
    per_image = {name: read_per_image(run_dir / stats_path) for name, run_dir in runs.items()}
    if not per_image[baseline_name]:
        return "No baseline metrics yet.\n"
    rows, configurations = [], {}
    for label, images in view_groups(sorted(per_image[baseline_name]), depths).items():
        for name in runs:
            baseline = matching_baseline(name, baseline_name, runs)
            row = compare(per_image[name], per_image[baseline], images)
            if row is None:
                continue
            rows.append([label, name, str(row["views"]), f"{row['psnr']:.2f}", f"{row['ssim']:.4f}",
                         f"{row['lpips']:.4f}", f"{row['psnr_change']:+.3f} ({row['not_worse']}/{row['views']})"])
            if configuration_of(name) != configuration_of(baseline_name):
                configurations.setdefault((label, configuration_of(name)), []).append(row)
    paired_rows = [[label, configuration, str(len(seeds)),
                    f"{np.mean([row['psnr_change'] for row in seeds]):+.3f}",
                    " ".join(f"{row['psnr_change']:+.3f}" for row in seeds),
                    f"{np.mean([row['ssim_change'] for row in seeds]):+.4f}",
                    f"{np.mean([row['lpips_change'] for row in seeds]):+.4f}"]
                   for (label, configuration), seeds in configurations.items()]
    paired = ("Change from the same-seed baseline, averaged over seeds.\n\n" + table(
        ["Views", "Configuration", "Seeds", "PSNR change", "Per seed", "SSIM change", "LPIPS change"],
        paired_rows) + "\n\n") if paired_rows else ""
    return paired + table(["Views", "Run", "Count", "PSNR ↑", "SSIM ↑", "LPIPS ↓",
                           "PSNR change (not worse)"], rows) + "\n"


def split_summary(run_dir):
    path = run_dir / LOG_NAME
    records = [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
    if not records:
        return None
    weighted = [record for record in records if record["split"]]

    def mean(key):
        if not weighted:
            return math.nan
        return float(np.average([record[key] for record in weighted], weights=[record["split"] for record in weighted]))

    return {
        "events": len(records),
        "split": sum(record["split"] for record in records),
        "relocated": int(sum(record["relocated"] for record in records)),
        "eligible_fraction": float(np.mean([record["eligible"] / record["gaussians"] for record in records])),
        "seconds": float(np.mean([record["seconds"] for record in records])),
        **{f"{side}_{name}": mean(f"{side}_{name}") for side in ("eligible", "split") for name in SIGNALS},
    }


def split_section(runs):
    rows = []
    for name, run_dir in runs.items():
        summary = split_summary(run_dir)
        if summary is None:
            continue
        rows.append([name, str(summary["events"]), f"{summary['split']:,}", f"{summary['relocated']:,}",
                     f"{summary['eligible_fraction']:.3f}",
                     *(f"{summary[f'eligible_{signal}']:.3g} → {summary[f'split_{signal}']:.3g}" for signal in SIGNALS),
                     f"{summary['seconds']:.3f}"])
    if not rows:
        return ""
    return ("## Splits\n\nSignals are means over the eligible Gaussians → over the split parents, weighted "
            "by each event's split count. Radius is in pixels; close is the close score in [0, 1].\n\n"
            + table(["Run", "Events", "Split", "Relocated", "Eligible fraction",
                     *(signal.replace("_", " ").capitalize() for signal in SIGNALS), "Seconds per event"], rows)
            + "\n")


def cost_section(runs):
    rows = []
    for name, run_dir in runs.items():
        training = read_json(latest_step_file(run_dir / "stats", "train_step*.json"))
        validation = read_json(latest_step_file(run_dir / "stats", "val_step*.json"))
        wall = read_status(run_dir / "sweep_status.txt").get("wall_seconds")
        rows.append([
            name, f"{validation['num_GS']:,}" if "num_GS" in validation else "—",
            f"{float(wall) / 3600:.2f}" if wall else "—",
            f"{training['ellipse_time'] / 3600:.2f}" if "ellipse_time" in training else "—",
            f"{training['mem']:.1f}" if "mem" in training else "—",
            f"{1000 * validation['ellipse_time']:.1f}" if "ellipse_time" in validation else "—",
        ])
    return "## Cost\n\n" + table(["Run", "Gaussians", "Wall hours", "Training hours", "Peak GPU GiB",
                                  "Render ms / view"], rows) + "\n"


def build_report(sweep_dir, baseline_name, depths):
    runs = {path.name: path for path in sorted(sweep_dir.iterdir())
            if path.is_dir() and (path / "cfg.proto.txt").exists()}
    if baseline_name not in runs:
        raise SystemExit(f"no baseline run {baseline_name} under {sweep_dir}")
    runs = {baseline_name: runs.pop(baseline_name), **runs}
    sections = [f"# Detail-aware splitting: `{sweep_dir}`\n",
                f"Changes are mean per-view differences from `{baseline_name}` with the run's seed; distance "
                "terciles split each evaluation's views by the median depth of the SfM points they see.\n"]
    for title, stats_path in EVALUATIONS:
        sections += [f"## {title}\n", metric_section(runs, baseline_name, stats_path, depths)]
    sections += [split_section(runs), cost_section(runs)]
    return "\n".join(section for section in sections if section)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--baseline", default="S0_baseline")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(arguments)
    view_depths = next(iter(sorted(arguments.sweep_dir.glob(f"*/{VIEW_DEPTHS_NAME}"))), None)
    depths = read_view_depths(view_depths) if view_depths else {}
    output = arguments.output or arguments.sweep_dir / "report.md"
    output.write_text(build_report(arguments.sweep_dir, arguments.baseline, depths))
    print(f"Report written to {output}")


if __name__ == "__main__":
    main()
