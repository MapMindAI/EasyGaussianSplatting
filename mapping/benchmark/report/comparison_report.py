#!/usr/bin/env python3
"""Compare training runs of one workspace in an HTML page: scores, renders, and settings.

Reads each run's stats/, renders/, tb/, cfg.proto.txt, cfg.yml, and <run>.log, never its PLY.
"""

import argparse
import csv
import json
import os
import re
from collections import Counter
from datetime import datetime
from functools import partial
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from mapping.benchmark.summarize_gsplat_sweep import (
    IGNORED_PARAMETERS,
    MISSING,
    TagTolerantLoader,
    flatten_parameters,
    format_duration,
    latest_step_file,
    read_json,
    step_number,
)

TEMPLATE_PATH = Path(__file__).with_name("comparison_report.html")
MAXIMUM_RUNS = 8  # The page's line colours.
# simple_trainer's names for JobParameters fields, besides mcmc_ prefixes.
TRAINER_FIELD_NAMES = {
    "max_steps": "iterations",
    "opacity_reg": "opacity_reg_weight",
    "scale_reg": "scale_reg_weight",
}
SIDE_FACES = ("back", "front", "left", "right")
# (label, key, digits, higher is better)
METRICS = (("PSNR", "psnr", 2, True), ("SSIM", "ssim", 3, True), ("LPIPS", "lpips", 3, False))
VIEW_WIDTH = 1280
CROP_SIZE = 640
CROP_COUNT = 4
ERROR_BLOCK = 32
LOSS_BIN_COUNT = 40


def is_finished(run_dir):
    return (
        latest_step_file(run_dir / "stats", "val_step*_per_image.csv") is not None
        and any((run_dir / "renders").glob("val_step*.png"))
    )


def format_setting(value):
    if isinstance(value, bool):
        return str(value).lower()
    return f"{value:g}" if isinstance(value, float) else str(value)


def read_configuration(run_dir):
    """cfg.proto.txt's fields, with the trainer's own cfg.yml winning.

    A trainer flag such as --opacities_lr overrides a field in cfg.yml only.
    """
    # Every field is on its own line, zeros included; older runs' fields may be renamed since.
    text = (run_dir / "cfg.proto.txt").read_text()
    configuration = {
        name: format_setting(yaml.safe_load(value))
        for name, value in re.findall(r"^\s*(\w+): (.+)$", text, re.MULTILINE)
    }
    trainer = yaml.load((run_dir / "cfg.yml").read_text(), Loader=TagTolerantLoader)
    for path, value in flatten_parameters(trainer).items():
        name = path.rsplit(".", 1)[-1]
        if name in IGNORED_PARAMETERS or name == "step_post_backward":
            continue
        name = TRAINER_FIELD_NAMES.get(name, name)
        if f"mcmc_{name}" in configuration:
            name = f"mcmc_{name}"
        configuration[name] = format_setting(value)
    return configuration


def differing_fields(configurations):
    names = sorted({name for configuration in configurations for name in configuration})
    rows = [[name, *(c.get(name, "not set") for c in configurations)] for name in names]
    return [row for row in rows if len(set(row[1:])) > 1]


def read_loss_curve(run_dir):
    """[step, mean L1 loss] pairs, averaged over LOSS_BIN_COUNT spans of the training."""
    # Only the training environment has tensorboard.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    paths = sorted((run_dir / "tb").glob("events.*"), key=lambda path: path.stat().st_mtime)
    if not paths:
        return []
    events = EventAccumulator(str(paths[-1]), size_guidance={"scalars": 0})
    events.Reload()
    if "train/l1loss" not in events.Tags()["scalars"]:
        return []
    scalars = events.Scalars("train/l1loss")
    span = (scalars[-1].step + 1) / LOSS_BIN_COUNT
    bins = {}
    for scalar in scalars:
        bins.setdefault(int(scalar.step / span), []).append(scalar.value)
    return [[round((index + 0.5) * span), float(np.mean(bins[index]))] for index in sorted(bins)]


def read_refinement_counts(log_path):
    """Gaussians (relocated, split) over the whole training, or Nones without a log."""
    if not log_path.exists():
        return None, None
    text = log_path.read_text(errors="replace")
    return tuple(
        sum(map(int, re.findall(pattern, text)))
        for pattern in (r"Step \d+: Relocated (\d+) GSs", r"Detail-aware split: split (\d+)")
    )


def read_run(run_dir):
    scores_path = latest_step_file(run_dir / "stats", "val_step*_per_image.csv")
    stats_name = scores_path.name.replace("_per_image.csv", ".json")
    step = step_number(scores_path.name)
    with scores_path.open() as handle:
        scores = list(csv.DictReader(handle))
    # simple_trainer pads the step in stats/ but not in renders/.
    renders = [run_dir / "renders" / f"val_step{step}_{index:04d}.png" for index in range(len(scores))]
    relocated, split = read_refinement_counts(run_dir.with_name(f"{run_dir.name}.log"))
    return {
        "name": run_dir.name,
        "images": tuple(row["image"] for row in scores),
        "scores": scores,
        "renders": renders,
        "gaussians": read_json(run_dir / "stats" / stats_name).get("num_GS"),
        "train_seconds": read_json(
            latest_step_file(run_dir / "stats", "train_step*.json")
        ).get("ellipse_time"),
        "relocated": relocated,
        "split": split,
        "configuration": read_configuration(run_dir),
        "loss": read_loss_curve(run_dir),
    }


def psnr(error):
    return float(-10 * np.log10(max(np.mean((error / 255.0) ** 2), 1e-10)))


def error_difference_image(first, second):
    """Red where the second run's error is larger, blue where it is smaller."""
    difference = np.clip((second - first) * 6, -255, 255)
    worse, better = np.maximum(difference, 0), np.maximum(-difference, 0)
    channels = (255 - better, 255 - worse - better, 255 - worse)
    return np.stack(channels, axis=-1).astype(np.uint8)


def most_divergent_window(errors):
    """(spread, x, y) of the CROP_SIZE window whose mean error differs most between runs."""
    height, width = errors.shape[1:]
    rows, columns = height // ERROR_BLOCK, width // ERROR_BLOCK
    blocks = errors[:, : rows * ERROR_BLOCK, : columns * ERROR_BLOCK].reshape(
        len(errors), rows, ERROR_BLOCK, columns, ERROR_BLOCK
    ).mean(axis=(2, 4))
    size = min(CROP_SIZE // ERROR_BLOCK, rows, columns)
    windows = np.lib.stride_tricks.sliding_window_view(blocks, (size, size), axis=(1, 2))
    means = windows.mean(axis=(3, 4))
    spread = means.max(axis=0) - means.min(axis=0)
    y, x = np.unravel_index(np.argmax(spread), spread.shape)
    return float(spread[y, x]), int(x) * ERROR_BLOCK, int(y) * ERROR_BLOCK


def load_render(path):
    """(ground truth, render), which a saved render holds side by side."""
    image = np.asarray(Image.open(path).convert("RGB"))
    middle = image.shape[1] // 2
    return image[:, :middle], image[:, middle:]


def shrink(pixels):
    image = Image.fromarray(pixels)
    image.thumbnail((VIEW_WIDTH, VIEW_WIDTH), Image.BILINEAR)
    return image


def compare_view(images_dir, index, render_paths):
    prefix = f"view{index:03d}"
    truth = None
    upper, lower, errors, same_truth = [], [], [], True
    # One run at a time: a decoded render and its error take 80 MB.
    for run, path in enumerate(render_paths):
        run_truth, render = load_render(path)
        if truth is None:
            truth = run_truth
            shrink(truth).save(images_dir / f"{prefix}_truth.jpg", quality=86)
        same_truth = same_truth and np.array_equal(truth, run_truth)
        shrink(render).save(images_dir / f"{prefix}_{run}.jpg", quality=86)
        signed = render.astype(np.float32) - truth
        middle = len(signed) // 2
        upper.append(psnr(signed[:middle]))
        lower.append(psnr(signed[middle:]))
        errors.append(np.abs(signed).mean(axis=2))
    small_errors = [np.asarray(shrink(error)) for error in errors]
    for first, second in combinations(range(len(errors)), 2):
        Image.fromarray(error_difference_image(small_errors[first], small_errors[second])).save(
            images_dir / f"{prefix}_difference_{first}_{second}.jpg", quality=86)
    return {
        "upper": upper,
        "lower": lower,
        "same_truth": same_truth,
        "window": most_divergent_window(np.stack(errors)),
    }


def save_crop(images_dir, index, render_paths, x, y):
    truth, _ = load_render(render_paths[0])
    renders = [load_render(path)[1] for path in render_paths]
    for name, pixels in [("truth", truth), *enumerate(renders)]:
        Image.fromarray(pixels[y : y + CROP_SIZE, x : x + CROP_SIZE]).save(
            images_dir / f"crop{index:03d}_{name}.jpg", quality=93
        )


def choose_crops(faces, windows):
    """Views whose runs diverge most, from different cube faces while there are any left."""
    chosen, seen = [], {}
    for index in sorted(range(len(faces)), key=lambda index: -windows[index][0]):
        face = faces[index]
        seen[face] = seen.get(face, 0) + 1
        chosen.append((seen[face], len(chosen), index))
    return [index for _, _, index in sorted(chosen)[:CROP_COUNT]]


def score_row(label, values, digits, higher_is_better):
    """One table row from [view][run] values: each run's mean and the views it is best in."""
    values = np.asarray(values)
    signed = values if higher_is_better else -values
    return {
        "label": f"{label} ({'higher' if higher_is_better else 'lower'} is better)",
        "values": [f"{mean:.{digits}f}" for mean in values.mean(axis=0)],
        "wins": (signed == signed.max(axis=1, keepdims=True)).sum(axis=0).tolist(),
        "best": int(signed.mean(axis=0).argmax()),
    }


def face_rows(faces, scores):
    rows = []
    for face in sorted(set(faces)):
        selected = [index for index, other in enumerate(faces) if other == face]
        psnrs = scores["psnr"][selected].mean(axis=0)
        lpips = scores["lpips"][selected].mean(axis=0)
        rows.append([f"{face or 'all'} ({len(selected)})",
                     *(f"{value:.2f}" for value in psnrs), *(f"{value:.3f}" for value in lpips)])
    return rows


def format_count(value):
    return MISSING if value is None else f"{value / 1e6:.1f}M"


def find_runs(folders):
    """Each folder that is a training run, and every run directly under one that is a workspace."""
    run_dirs = []
    for folder in folders:
        if (folder / "cfg.proto.txt").exists():
            run_dirs.append(folder)
            continue
        found = sorted(path.parent for path in folder.glob("*/cfg.proto.txt"))
        if not found:
            raise SystemExit(f"{folder} is neither a training run nor a workspace holding some")
        run_dirs += found
    return list(dict.fromkeys(run_dirs))


def select_comparable(run_dirs):
    """(runs to compare, why each other one is left out)."""
    runs, left_out = [], []
    for run_dir in run_dirs:
        if is_finished(run_dir):
            runs.append(read_run(run_dir))
        else:
            left_out.append(f"{run_dir.name} (no final evaluation with saved renders)")
    held_out = Counter(run["images"] for run in runs)
    if held_out:
        images = held_out.most_common(1)[0][0]
        left_out += [f"{run['name']} (other held-out images)" for run in runs if run["images"] != images]
        runs = [run for run in runs if run["images"] == images]
    return runs, left_out


def build_report(run_dirs, output_dir):
    runs, left_out = select_comparable(run_dirs)
    print("Comparing:", *(run["name"] for run in runs), sep="\n  ")
    if left_out:
        print("Left out:", *left_out, sep="\n  ")
    if not 2 <= len(runs) <= MAXIMUM_RUNS:
        raise SystemExit(f"Name 2 to {MAXIMUM_RUNS} comparable runs, got {len(runs)}")
    names = runs[0]["images"]
    faces = [os.path.dirname(name) for name in names]

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    renders = list(zip(*(run["renders"] for run in runs)))
    with Pool(min(8, os.cpu_count())) as pool:
        views = pool.starmap(partial(compare_view, images_dir), enumerate(renders))
        crops = choose_crops(faces, [view["window"] for view in views])
        pool.starmap(
            partial(save_crop, images_dir),
            [(index, renders[index], *views[index]["window"][1:]) for index in crops],
        )

    scores = {  # [view, run]
        key: np.array([[float(row[key]) for row in run["scores"]] for run in runs]).T
        for _, key, _, _ in METRICS
    }
    rows = [score_row(label, scores[key], digits, higher) for label, key, digits, higher in METRICS]
    sides = [view for face, view in zip(faces, views) if face in SIDE_FACES]
    if sides:
        rows += [
            score_row(f"PSNR, {half} half of side views", [view[half] for view in sides], 2, True)
            for half in ("upper", "lower")
        ]
    facts = [
        ["Gaussians", *(format_count(run["gaussians"]) for run in runs)],
        ["Training time", *(format_duration(run["train_seconds"]) for run in runs)],
        ["Gaussians relocated in total", *(format_count(run["relocated"]) for run in runs)],
        ["Gaussians split in total", *(format_count(run["split"]) for run in runs)],
    ]
    refine_stops = {run["configuration"].get("refine_stop_iter") for run in runs}
    data = {
        "title": f"{run_dirs[0].resolve().parent.name}: training comparison",
        "runs": [run["name"] for run in runs],
        "left_out": left_out,
        "different_truth": sum(not view["same_truth"] for view in views),
        "scores": rows,
        "facts": facts,
        "views": [
            {"name": name, "psnr": scores["psnr"][index].tolist(),
             "lpips": scores["lpips"][index].tolist()}
            for index, name in enumerate(names)
        ],
        "crops": crops,
        "faces": face_rows(faces, scores),
        "loss": [run["loss"] for run in runs],
        "refine_stop": int(refine_stops.pop() or 0) if len(refine_stops) == 1 else 0,
        "configuration": differing_fields([run["configuration"] for run in runs]),
    }
    report_path = output_dir / "index.html"
    report_path.write_text(
        TEMPLATE_PATH.read_text().replace("@@DATA", json.dumps(data).replace("<", "\\u003c"))
    )
    print(f"Report written to {report_path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders", type=Path, nargs="+",
        help="training runs, or a workspace to compare every finished run in")
    parser.add_argument(
        "--output-dir", type=Path,
        help="default: comparison_<YYYYmmdd_HHMMSS> beside the first run")
    arguments = parser.parse_args()
    run_dirs = find_runs([folder.resolve() for folder in arguments.folders])
    output_dir = arguments.output_dir or (
        run_dirs[0].parent / datetime.now().strftime("comparison_%Y%m%d_%H%M%S"))
    build_report(run_dirs, output_dir)


if __name__ == "__main__":
    main()
