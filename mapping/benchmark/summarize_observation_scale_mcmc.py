#!/usr/bin/env python3
"""Markdown report of the closest-observation-scale MCMC benchmark.

Per-view PSNR, SSIM, and LPIPS of every run under a sweep directory, split
into close, medium, and far views (terciles of each view's median SfM depth),
cube faces, and flights, each compared view by view with the baseline run;
then relocation statistics, cost, and model geometry. See
doc/observation_scale_mcmc.md.
"""

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from mapping.backend.observation_scale_mcmc import (
    DIAGNOSTICS_NAME,
    RELOCATION_LOG_NAME,
    VIEW_DEPTHS_NAME,
)
from mapping.backend.per_image_metrics import METRICS
from mapping.benchmark.summarize_gsplat_sweep import (
    latest_step_file,
    ply_geometry,
    read_json,
    read_status,
    table,
)

SEED_SUFFIX = re.compile(r"__seed_\d+$")
EVALUATIONS = (("Held-out views (test_every 64, never trained on)", "stats"),
               ("Every 8th view (874 on Wuxi, mostly trained on)", "renders_test_every_8/stats"))
VISUAL_VIEWS = 3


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


def parse_flight(text):
    name, _, frames = text.partition("=")
    start, _, stop = frames.partition("-")
    return name, int(start), int(stop)


def frame_index(image):
    stem = Path(image).stem
    return int(stem) if stem.isdigit() else None


def view_groups(images, depths, flights):
    """Image lists by distance tercile, cube face, and flight; empty groups left out."""
    groups = {"all": list(images)}
    known = [image for image in images if image in depths]
    if known:
        low, high = np.percentile([depths[image] for image in known], [100 / 3, 200 / 3])
        groups[f"close (≤ {low:.1f})"] = [image for image in known if depths[image] <= low]
        groups["medium"] = [image for image in known if low < depths[image] <= high]
        groups[f"far (> {high:.1f})"] = [image for image in known if depths[image] > high]
    for face in sorted({image.split("/")[0] for image in images if "/" in image}):
        label = "downward (down face)" if face == "down" else f"face {face}"
        groups[label] = [image for image in images if image.startswith(f"{face}/")]
    for name, start, stop in flights:
        groups[f"flight {name}"] = [image for image in images
                                    if (frame_index(image) is not None) and start <= frame_index(image) <= stop]
    return {label: members for label, members in groups.items() if members}


def compare(run, baseline, images):
    """Mean metrics of `run` on `images` and its per-view PSNR change from `baseline`."""
    shared = [image for image in images if image in run and image in baseline]
    if not shared:
        return None
    row = {name: float(np.mean([run[image][name] for image in shared])) for name in METRICS}
    change = np.array([run[image]["psnr"] - baseline[image]["psnr"] for image in shared])
    row.update(views=len(shared), change=float(change.mean()), not_worse=int((change >= 0).sum()))
    return row


def number(value, digits=3):
    return "—" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:.{digits}f}"


def metric_section(runs, baseline_name, stats_path, depths, flights):
    per_image = {name: read_per_image(run_dir / stats_path) for name, run_dir in runs.items()}
    baseline = per_image.get(baseline_name) or {}
    if not baseline:
        return "No baseline metrics yet.\n"
    groups = view_groups(sorted(baseline), depths, flights)
    rows = []
    for label, images in groups.items():
        for name in runs:
            row = compare(per_image[name], baseline, images)
            if row is None:
                continue
            rows.append([label, name, row["views"], number(row["psnr"], 2), number(row["ssim"], 4),
                         number(row["lpips"], 4), f"{row['change']:+.2f} ({row['not_worse']}/{row['views']})"])
    return table(["Views", "Run", "Count", "PSNR ↑", "SSIM ↑", "LPIPS ↓", "PSNR change (not worse)"], rows) + "\n"


def relocation_summary(run_dir):
    path = run_dir / RELOCATION_LOG_NAME
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    if not records:
        return None
    relocated = np.array([record["relocated"] for record in records], dtype=float)

    def weighted(key):
        return float(np.average([record[key] for record in records], weights=relocated))

    return {
        "events": len(records),
        "relocated": int(relocated.sum()),
        "eligible_close": weighted("eligible_close_score_mean"),
        "sampled_close": weighted("sampled_close_score_mean"),
        "eligible_top": weighted("eligible_top_decile_fraction"),
        "sampled_top": weighted("sampled_top_decile_fraction"),
        "unique_fraction": float(np.sum([record["unique_parents"] for record in records]) / relocated.sum()),
        "seconds": float(np.mean([record["seconds"] for record in records])),
        "population": records[-1]["population_close_score_histogram"],
    }


def relocation_section(runs):
    rows = []
    for name, run_dir in runs.items():
        summary = relocation_summary(run_dir)
        if summary is None:
            rows.append([name] + ["—"] * 8)
            continue
        population = np.array(summary["population"], dtype=float)
        rows.append([name, summary["events"], f"{summary['relocated']:,}",
                     f"{summary['eligible_close']:.3f} → {summary['sampled_close']:.3f}",
                     f"{summary['eligible_top']:.3f} → {summary['sampled_top']:.3f}",
                     f"{summary['unique_fraction']:.3f}", f"{summary['seconds']:.3f}",
                     f"{population[-2:].sum() / population.sum():.3f}",
                     " ".join(f"{value / population.sum():.2f}" for value in population)])
    return table(["Run", "Events", "Relocated", "Close score: eligible → sampled",
                  "Top decile: eligible → sampled", "Unique parents / relocated",
                  "Seconds per event", "Final share ≥ 0.8", "Final close-score histogram (10 bins)"],
                 rows) + "\n"


def cost_section(runs):
    rows = []
    for name, run_dir in runs.items():
        training = read_json(latest_step_file(run_dir / "stats", "train_step*.json"))
        validation = read_json(latest_step_file(run_dir / "stats", "val_step*.json"))
        diagnostics = read_json(latest_step_file(run_dir, DIAGNOSTICS_NAME))
        ply = latest_step_file(run_dir / "ply", "point_cloud_*.ply")
        geometry = ply_geometry(ply) if ply else {}
        wall = read_status(run_dir / "sweep_status.txt").get("wall_seconds")
        rows.append([
            name, f"{geometry['gaussians']:,}" if geometry else "—",
            number(float(wall) / 3600, 2) if wall else "—",
            number(training.get("ellipse_time", math.nan) / 3600, 2) if training else "—",
            number(training.get("mem"), 1) if training else "—",
            number(diagnostics.get("seconds"), 1) if diagnostics else "—",
            number(1000 * validation["ellipse_time"], 1) if "ellipse_time" in validation else "—",
            number(geometry.get("median_radius"), 4), number(geometry.get("median_opacity"), 3),
        ])
    return table(["Run", "Gaussians", "Wall hours", "Training hours", "Peak GPU GiB",
                  "Prior seconds", "Render ms / view", "Median radius", "Median opacity"], rows) + "\n"


def seed_section(runs, stats_path):
    configurations = {}
    for name, run_dir in runs.items():
        metrics = read_per_image(run_dir / stats_path)
        if metrics:
            psnr = float(np.mean([values["psnr"] for values in metrics.values()]))
            configurations.setdefault(SEED_SUFFIX.sub("", name), []).append(psnr)
    rows = [[name, len(values), f"{np.mean(values):.3f}", f"{np.std(values):.3f}"]
            for name, values in configurations.items() if len(values) > 1]
    if not rows:
        return ""
    return "## Seeds\n\nHeld-out PSNR over seeds.\n\n" + table(
        ["Configuration", "Seeds", "Mean PSNR", "Standard deviation"], rows) + "\n"


def visual_section(runs, baseline_name, render_dir, depths, report_path):
    """Links to the baseline's and each run's render of the closest and farthest held-out views."""
    baseline = read_per_image(runs[baseline_name] / render_dir / "stats")
    if not baseline:
        return ""
    order = list(baseline)
    known = sorted((image for image in order if image in depths), key=lambda image: depths[image])
    chosen = [("close", image) for image in known[:VISUAL_VIEWS]] + \
             [("far", image) for image in known[-VISUAL_VIEWS:]]
    rows = []
    for label, image in chosen:
        cells = [label, image, f"{depths[image]:.1f}"]
        for name, run_dir in runs.items():
            renders = sorted((run_dir / render_dir / "renders").glob(f"val_step*_{order.index(image):04d}.png"))
            cells.append(f"[render]({os.path.relpath(renders[-1], report_path.parent)})" if renders else "—")
        rows.append(cells)
    return ("## Close and far views\n\nGround truth beside the render, from "
            f"`{render_dir}`.\n\n" + table(["Distance", "View", "Median depth", *runs], rows) + "\n")


def build_report(sweep_dir, baseline_name, depths, flights, report_path, render_dir):
    runs = {path.name: path for path in sorted(sweep_dir.iterdir())
            if path.is_dir() and (path / "cfg.proto.txt").exists()}
    if baseline_name not in runs:
        raise SystemExit(f"no baseline run {baseline_name} under {sweep_dir}")
    runs = {baseline_name: runs.pop(baseline_name), **runs}
    sections = [f"# Closest-observation-scale MCMC: `{sweep_dir}`\n",
                f"PSNR change is the mean per-view difference from `{baseline_name}`; distance terciles "
                "split each evaluation's views by the median depth of the SfM points they see.\n"]
    for title, stats_path in EVALUATIONS:
        sections += [f"## {title}\n", metric_section(runs, baseline_name, stats_path, depths, flights)]
    sections += ["## Relocation\n", "Weighted by relocated count over every event. Top decile: close "
                 "score 1, the 10% of initial Gaussians seen from closest.\n", relocation_section(runs),
                 "## Cost and geometry\n", cost_section(runs), seed_section(runs, "stats"),
                 visual_section(runs, baseline_name, render_dir, depths, report_path)]
    return "\n".join(section for section in sections if section)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--baseline", default="D0_baseline")
    parser.add_argument("--view-depths", type=Path,
                        help=f"a {VIEW_DEPTHS_NAME}; defaults to the first run's that has one")
    parser.add_argument("--flight", action="append", default=[], type=parse_flight,
                        help="NAME=FIRST-LAST panorama frame indices, repeatable")
    parser.add_argument("--render-dir", default="renders_held_out",
                        help="evaluation under each run with render images, for the close and far views")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(arguments)
    view_depths = arguments.view_depths or next(iter(sorted(arguments.sweep_dir.glob(f"*/{VIEW_DEPTHS_NAME}"))), None)
    if view_depths is None:
        raise SystemExit(f"no {VIEW_DEPTHS_NAME} under {arguments.sweep_dir}; pass --view-depths")
    output = arguments.output or arguments.sweep_dir / "report.md"
    output.write_text(build_report(arguments.sweep_dir, arguments.baseline, read_view_depths(view_depths),
                                   arguments.flight, output, arguments.render_dir))
    print(f"Report written to {output}")


if __name__ == "__main__":
    main()
