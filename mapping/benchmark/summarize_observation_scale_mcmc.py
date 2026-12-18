#!/usr/bin/env python3
"""Markdown report of the closest-observation-scale MCMC benchmark.

Per-view PSNR, SSIM, and LPIPS of every run under a sweep directory, split
into close, medium, and far views (terciles of each view's median SfM depth),
cube faces, and flights, each compared view by view with the baseline run of
the same seed and averaged over seeds; then relocation statistics, cost, and
model geometry. See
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
    REFRESH_LOG_NAME,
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

SEED_SUFFIX = re.compile(r"_seed\d+$")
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
    """Mean metrics of `run` on `images`, their mean per-view change from `baseline`,
    and the views whose PSNR did not drop."""
    shared = [image for image in images if image in run and image in baseline]
    if not shared:
        return None
    row = {name: float(np.mean([run[image][name] for image in shared])) for name in METRICS}
    row.update({f"{name}_change": float(np.mean([run[image][name] - baseline[image][name] for image in shared]))
                for name in METRICS})
    psnr_change = np.array([run[image]["psnr"] - baseline[image]["psnr"] for image in shared])
    row.update(views=len(shared), change=row["psnr_change"], not_worse=int((psnr_change >= 0).sum()))
    return row


def seed_of(name):
    match = SEED_SUFFIX.search(name)
    return match.group(0) if match else ""


def matching_baseline(name, baseline_name, runs):
    """The baseline run with `name`'s seed, else the baseline run itself."""
    paired = baseline_name + seed_of(name)
    return paired if paired in runs else baseline_name


def number(value, digits=3):
    return "—" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:.{digits}f}"


def metric_section(runs, baseline_name, stats_path, depths, flights):
    per_image = {name: read_per_image(run_dir / stats_path) for name, run_dir in runs.items()}
    if not per_image.get(baseline_name):
        return "No baseline metrics yet.\n"
    groups = view_groups(sorted(per_image[baseline_name]), depths, flights)
    baseline_configuration = SEED_SUFFIX.sub("", baseline_name)
    rows, paired_rows = [], []
    for label, images in groups.items():
        configurations = {}
        for name in runs:
            baseline = matching_baseline(name, baseline_name, runs)
            row = compare(per_image[name], per_image[baseline], images)
            if row is None:
                continue
            rows.append([label, name, baseline, row["views"], number(row["psnr"], 2), number(row["ssim"], 4),
                         number(row["lpips"], 4), f"{row['change']:+.2f} ({row['not_worse']}/{row['views']})"])
            if SEED_SUFFIX.sub("", name) != baseline_configuration:
                configurations.setdefault(SEED_SUFFIX.sub("", name), []).append(row)
        for configuration, seeds in configurations.items():
            paired_rows.append([
                label, configuration, len(seeds),
                f"{np.mean([row['psnr_change'] for row in seeds]):+.2f}",
                " ".join(f"{row['psnr_change']:+.2f}" for row in seeds),
                f"{np.mean([row['ssim_change'] for row in seeds]):+.4f}",
                f"{np.mean([row['lpips_change'] for row in seeds]):+.4f}"])
    paired = ("Change from the same-seed baseline, averaged over seeds.\n\n" + table(
        ["Views", "Configuration", "Seeds", "PSNR change", "Per seed", "SSIM change", "LPIPS change"],
        paired_rows) + "\n\n") if paired_rows else ""
    return paired + table(["Views", "Run", "Baseline", "Count", "PSNR ↑", "SSIM ↑", "LPIPS ↓",
                           "PSNR change (not worse)"], rows) + "\n"


def relocation_summary(run_dir):
    path = run_dir / RELOCATION_LOG_NAME
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    if not records:
        return None
    relocated = np.array([record["relocated"] for record in records], dtype=float)

    def weighted(key):
        if any(key not in record for record in records):
            return None
        return float(np.average([record[key] for record in records], weights=relocated))

    return {
        "events": len(records),
        "relocated": int(relocated.sum()),
        **{f"{draw}_{statistic}": weighted(f"{draw}_{key}")
           for draw in ("opacity_drawn", "weight_drawn", "sampled")
           for statistic, key in (("close", "close_score_mean"), ("top", "top_decile_fraction"))},
        "unique_fraction": float(np.sum([record["unique_parents"] for record in records]) / relocated.sum()),
        "seconds": float(np.mean([record["seconds"] for record in records])),
        "population": records[-1]["population_close_score_histogram"],
    }


def relocation_section(runs):
    rows = []
    for name, run_dir in runs.items():
        summary = relocation_summary(run_dir)
        if summary is None:
            rows.append([name] + ["—"] * 9)
            continue
        population = np.array(summary["population"], dtype=float)
        lift = (summary["weight_drawn_close"] / summary["opacity_drawn_close"]
                if summary["opacity_drawn_close"] else None)
        rows.append([name, summary["events"], f"{summary['relocated']:,}",
                     " → ".join(number(summary[f"{draw}_close"]) for draw in ("opacity_drawn", "weight_drawn", "sampled")),
                     number(lift),
                     " → ".join(number(summary[f"{draw}_top"]) for draw in ("opacity_drawn", "weight_drawn", "sampled")),
                     f"{summary['unique_fraction']:.3f}", f"{summary['seconds']:.3f}",
                     f"{population[-2:].sum() / population.sum():.3f}",
                     " ".join(f"{value / population.sum():.2f}" for value in population)])
    return table(["Run", "Events", "Relocated", "Close score: MCMC → prior → sampled", "Lift over MCMC",
                  "Top decile: MCMC → prior → sampled", "Unique parents / relocated",
                  "Seconds per event", "Final share ≥ 0.8", "Final close-score histogram (10 bins)"],
                 rows) + "\n"


def refresh_section(runs):
    """First and last refresh of each run that rescored its Gaussians during training."""
    rows = []
    for name, run_dir in runs.items():
        path = run_dir / REFRESH_LOG_NAME
        records = [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
        for label, record in (("first", records[0]), ("last", records[-1])) if records else ():
            rows.append([name, f"{label} of {len(records)}", record["step"], f"{record['seen_fraction']:.3f}",
                         f"{record['seen_close_score_mean_before']:.3f} → {record['seen_close_score_mean_after']:.3f}",
                         f"{record['seen_close_score_absolute_change']:.3f}"])
    if not rows:
        return ""
    return "## Score refresh\n\nGaussians that contributed pixels to a training view since the previous refresh.\n\n" + \
        table(["Run", "Refresh", "Step", "Seen fraction", "Seen close score: before → after",
               "Mean absolute change"], rows) + "\n"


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
                f"Changes are mean per-view differences from `{baseline_name}` with the run's seed; distance terciles "
                "split each evaluation's views by the median depth of the SfM points they see.\n"]
    for title, stats_path in EVALUATIONS:
        sections += [f"## {title}\n", metric_section(runs, baseline_name, stats_path, depths, flights)]
    sections += ["## Relocation\n", "Weighted by relocated count over every event. MCMC and prior: a parent's "
                 "expected value when drawn by opacity, as upstream does, and by the prior's weight; sampled: "
                 "the parents drawn. Top decile: close score 1, the 10% of initial Gaussians seen from "
                 "closest.\n", relocation_section(runs), refresh_section(runs),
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
