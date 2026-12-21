#!/usr/bin/env python3
"""Side-by-side renders of runs against a baseline (doc/detail_split_mcmc.md).

Runs may come from different sweeps of one workspace. `select` picks, for each
run and distance tercile of the held-out views, those where the run gains most
PSNR over the baseline, those where it loses most, and those nearest the
tercile's median change, and prints their validation indices for
--render_image_indices. `compose` puts each view's ground truth, the
baseline's render, and every run's (eval's <run>/renders_comparison/renders
PNGs) in a row, with a zoomed crop of the window where the chosen run's error
improves most (a view it gains on) or worsens most (one it loses on) below
them. `config` writes a run's parameters without the fields this checkout does
not know, such as another experiment's training settings, so any sweep's
checkpoints can be rendered.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gsplat_server.proto import gsplat_pb2
from mapping.backend.detail_split import VIEW_DEPTHS_NAME
from mapping.benchmark.summarize_detail_split_mcmc import read_view_depths, view_groups
from mapping.benchmark.summarize_gsplat_sweep import latest_step_file

VIEWS_NAME = "views.csv"
RENDERS_NAME = "renders_comparison"
GROUPS = ("close", "medium", "far")
KINDS = ("gain", "loss", "typical")
TILE_WIDTH = 960
CROP_FRACTION = 1 / 6
LABEL_SIZE = 28


def read_rows(stats_dir):
    """Per-image rows of the latest held-out evaluation, in validation order."""
    path = latest_step_file(stats_dir, "val_step*_per_image.csv")
    if path is None:
        raise SystemExit(f"no per-image metrics under {stats_dir}")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def select_views(baseline_rows, run_rows, depths, count):
    """[(group, kind, run, image, index, baseline PSNR, run PSNR)]: in each tercile
    and for each run of `run_rows` (name: rows), the `count` views with the
    largest PSNR gain, the largest loss, and the change nearest the median, each
    view at most once per tercile."""
    images = [row["image"] for row in baseline_rows]
    if any([row["image"] for row in rows] != images for rows in run_rows.values()):
        raise SystemExit("the baseline and the runs were evaluated on different views")
    baseline_psnr = [float(row["psnr"]) for row in baseline_rows]
    groups = view_groups(images, depths)
    views = []
    for group in GROUPS:
        members = [images.index(image) for image in
                   next(members for label, members in groups.items() if label.startswith(group))]
        chosen = set()
        for kind in KINDS:
            for run, rows in run_rows.items():
                change = {index: float(rows[index]["psnr"]) - baseline_psnr[index] for index in members}
                median = float(np.median(list(change.values())))
                order = {"gain": lambda index: -change[index], "loss": lambda index: change[index],
                         "typical": lambda index: abs(change[index] - median)}[kind]
                ranked = [index for index in sorted(members, key=order) if index not in chosen][:count]
                chosen.update(ranked)
                views += [(group, kind, run, images[index], index, baseline_psnr[index],
                           float(rows[index]["psnr"])) for index in ranked]
    return views


def write_views(path, views):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "kind", "run", "image", "index", "baseline_psnr", "run_psnr"])
        writer.writerows(views)


def read_views(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def crop_window(ground_truth, baseline, run, size, sign):
    """(top, left) of the size × size window where the run's mean absolute error, less
    the baseline's, is lowest (sign -1) or highest (sign 1)."""
    change = (np.abs(run - ground_truth) - np.abs(baseline - ground_truth)).mean(axis=2)
    integral = np.pad(change.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    top, left = np.unravel_index(np.argmax(sign * sums), sums.shape)
    return int(top), int(left)


def read_canvas(run_dir, index):
    """(ground truth, render) halves of eval's side-by-side PNG for this validation index."""
    paths = sorted((run_dir / RENDERS_NAME / "renders").glob(f"val_step*_{index:04d}.png"))
    if not paths:
        return None
    canvas = np.asarray(Image.open(paths[-1]).convert("RGB"), dtype=np.float32) / 255
    width = canvas.shape[1] // 2
    return canvas[:, :width], canvas[:, width:]


def labelled(image, text, font):
    tile = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
    tile = tile.resize((TILE_WIDTH, round(tile.height * TILE_WIDTH / tile.width)), Image.Resampling.NEAREST
                       if tile.width < TILE_WIDTH else Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(tile)
    box = draw.textbbox((8, 8), text, font=font)
    draw.rectangle((box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4), fill="black")
    draw.text((8, 8), text, fill="white", font=font)
    return tile


def compose_view(view, renders, baseline, font):
    """One comparison image: full views on top, the zoomed window around the
    change of the view's run below."""
    ground_truth = renders[baseline][0]
    sign = -1 if float(view["run_psnr"]) >= float(view["baseline_psnr"]) else 1
    size = max(8, round(min(ground_truth.shape[:2]) * CROP_FRACTION))
    top, left = crop_window(ground_truth, renders[baseline][1], renders[view["run"]][1], size, sign)
    images = [("ground truth", ground_truth)] + [(name, render) for name, (_, render) in renders.items()]
    rows = []
    for whole in (True, False):
        tiles = []
        for name, image in images:
            if whole:
                psnr = "" if name == "ground truth" else \
                    f"  {-10 * np.log10(np.mean((image - ground_truth) ** 2) + 1e-12):.2f} dB"
                tile = labelled(image, name + psnr, font)
                scale = tile.width / image.shape[1]
                ImageDraw.Draw(tile).rectangle(
                    (left * scale, top * scale, (left + size) * scale, (top + size) * scale), outline="red", width=3)
            else:
                tile = labelled(image[top:top + size, left:left + size], name, font)
            tiles.append(tile)
        row = Image.new("RGB", (sum(tile.width for tile in tiles), max(tile.height for tile in tiles)))
        x = 0
        for tile in tiles:
            row.paste(tile, (x, 0))
            x += tile.width
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(row.height for row in rows)))
    sheet.paste(rows[0], (0, 0))
    sheet.paste(rows[1], (0, rows[0].height))
    return sheet


def view_depths_path(workspace):
    """A detail-split sweep's view depths: they depend on the workspace only."""
    candidates = sorted(workspace.glob(f"detail_split_mcmc*/*/{VIEW_DEPTHS_NAME}"))
    if not candidates:
        raise SystemExit(f"no {VIEW_DEPTHS_NAME} in a detail_split_mcmc* sweep of {workspace}")
    return candidates[0]


def select(arguments):
    views = select_views(read_rows(arguments.baseline / "stats"),
                         {run.name: read_rows(run / "stats") for run in arguments.runs},
                         read_view_depths(view_depths_path(arguments.workspace)), arguments.count)
    write_views(arguments.output_dir / VIEWS_NAME, views)
    print(",".join(str(view[4]) for view in views))


def compose(arguments):
    font = ImageFont.load_default(size=LABEL_SIZE)
    directories = {run.name: run for run in [arguments.baseline, *arguments.runs]}
    # Sheets of an earlier selection would sit among this one's.
    for stale in arguments.output_dir.glob("*.jpg"):
        stale.unlink()
    for rank, view in enumerate(read_views(arguments.output_dir / VIEWS_NAME)):
        renders = {name: read_canvas(directory, int(view["index"])) for name, directory in directories.items()}
        missing = [name for name, canvas in renders.items() if canvas is None]
        if missing:
            print(f"skipping {view['image']}: no render from {', '.join(missing)}")
            continue
        image = view["image"].replace("/", "_").rsplit(".", 1)[0]
        path = arguments.output_dir / f"{rank:02d}_{view['group']}_{view['kind']}_{view['run']}_{image}.jpg"
        compose_view(view, renders, arguments.baseline.name, font).save(path, quality=95)
    print(f"Comparisons written to {arguments.output_dir}")


def known_fields(text):
    """`text` without its top-level fields JobParameters lacks. Fields are kept as
    written: a reprinted message would drop the zeros, such as sh_degree 0, and
    the trainer would read the shipped defaults in their place."""
    names = gsplat_pb2.JobParameters.DESCRIPTOR.fields_by_name
    kept, depth, skipping = [], 0, False
    for line in text.splitlines():
        stripped = line.strip()
        if depth == 0:
            name = re.match(r"[A-Za-z_]\w*", stripped)
            skipping = name is not None and name.group(0) not in names
        if not skipping:
            kept.append(line)
        depth += stripped.count("{") - stripped.count("}")
    return "\n".join(kept) + "\n"


def config(arguments):
    arguments.destination.write_text(known_fields(arguments.source.read_text()))


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("select", select), ("compose", compose)):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        command.add_argument("output_dir", type=Path)
        command.add_argument("--baseline", type=Path, required=True, help="the baseline run's directory")
        command.add_argument("--runs", type=Path, nargs="+", required=True, help="run directories, named apart")
    commands.choices["select"].add_argument("--workspace", type=Path, required=True)
    commands.choices["select"].add_argument("--count", type=int, default=1, help="views per tercile, kind, and run")
    command = commands.add_parser("config")
    command.set_defaults(function=config)
    command.add_argument("source", type=Path)
    command.add_argument("destination", type=Path)
    arguments = parser.parse_args(arguments)
    arguments.function(arguments)


if __name__ == "__main__":
    main()
