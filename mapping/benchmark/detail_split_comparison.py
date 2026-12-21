#!/usr/bin/env python3
"""Side-by-side renders of the detail-aware splitting benchmark (doc/detail_split_mcmc.md).

`select` picks, in each distance tercile of the held-out views, those where a
run gains most PSNR over the baseline, those where it loses most, and those
nearest the tercile's median change, and prints their validation indices for
--render_image_indices. `compose` puts each view's ground truth and every
run's render (eval's <run>/renders_comparison/renders PNGs) in a row, with a
zoomed crop of the window where the run's error improves most (a view it
gains on) or worsens most (one it loses on) below them, into <sweep>/comparison/. `config` writes a run's parameters
without the fields this checkout does not know, such as another experiment's
training settings, so any sweep's checkpoints can be rendered.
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

COMPARISON_NAME = "comparison"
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
    """[(group, kind, image, index, baseline PSNR, run PSNR)]: in each tercile, the
    `count` views with the largest PSNR gain, the largest loss, and the change
    nearest the median, each view at most once."""
    if [row["image"] for row in baseline_rows] != [row["image"] for row in run_rows]:
        raise SystemExit("the baseline and the run were evaluated on different views")
    psnr = {row["image"]: (index, float(row["psnr"]), float(run_rows[index]["psnr"]))
            for index, row in enumerate(baseline_rows)}
    groups = view_groups(list(psnr), depths)
    views = []
    for group in GROUPS:
        members = next(images for label, images in groups.items() if label.startswith(group))
        change = {image: psnr[image][2] - psnr[image][1] for image in members}
        median = float(np.median(list(change.values())))
        orders = {"gain": lambda image: -change[image], "loss": lambda image: change[image],
                  "typical": lambda image: abs(change[image] - median)}
        chosen = set()
        for kind in KINDS:
            ranked = [image for image in sorted(members, key=orders[kind]) if image not in chosen][:count]
            chosen.update(ranked)
            views += [(group, kind, image, *psnr[image]) for image in ranked]
    return views


def write_views(path, views):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "kind", "image", "index", "baseline_psnr", "run_psnr"])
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


def compose_view(view, renders, run, baseline, font):
    """One comparison image: full views on top, the zoomed window below."""
    ground_truth = renders[baseline][0]
    sign = -1 if float(view["run_psnr"]) >= float(view["baseline_psnr"]) else 1
    size = max(8, round(min(ground_truth.shape[:2]) * CROP_FRACTION))
    top, left = crop_window(ground_truth, renders[baseline][1], renders[run][1], size, sign)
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


def view_depths_path(sweep_dir):
    """The sweep's view depths, else a detail-split sweep's in the same workspace:
    they depend on the workspace only."""
    candidates = [*sorted(sweep_dir.glob(f"*/{VIEW_DEPTHS_NAME}")),
                  *sorted(sweep_dir.parent.glob(f"detail_split_mcmc*/*/{VIEW_DEPTHS_NAME}"))]
    if not candidates:
        raise SystemExit(f"no {VIEW_DEPTHS_NAME} under {sweep_dir} or a detail_split_mcmc* sweep beside it")
    return candidates[0]


def select(arguments):
    depths_path = view_depths_path(arguments.sweep_dir)
    views = select_views(read_rows(arguments.sweep_dir / arguments.baseline / "stats"),
                         read_rows(arguments.sweep_dir / arguments.run / "stats"),
                         read_view_depths(depths_path), arguments.count)
    write_views(arguments.sweep_dir / COMPARISON_NAME / VIEWS_NAME, views)
    print(",".join(str(view[3]) for view in views))


def compose(arguments):
    output_dir = arguments.sweep_dir / COMPARISON_NAME
    font = ImageFont.load_default(size=LABEL_SIZE)
    names = list(dict.fromkeys([arguments.baseline, *arguments.runs, arguments.run]))
    # Sheets of an earlier selection would sit among this one's.
    for stale in output_dir.glob("*.jpg"):
        stale.unlink()
    for rank, view in enumerate(read_views(output_dir / VIEWS_NAME)):
        index = int(view["index"])
        renders = {name: read_canvas(arguments.sweep_dir / name, index) for name in names}
        missing = [name for name, canvas in renders.items() if canvas is None]
        if arguments.baseline in missing or arguments.run in missing:
            print(f"skipping {view['image']}: no render from {', '.join(missing)}")
            continue
        renders = {name: canvas for name, canvas in renders.items() if canvas is not None}
        image = view["image"].replace("/", "_").rsplit(".", 1)[0]
        path = output_dir / f"{rank:02d}_{view['group']}_{view['kind']}_{image}.jpg"
        compose_view(view, renders, arguments.run, arguments.baseline, font).save(path, quality=95)
    print(f"Comparisons written to {output_dir}")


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
        command.add_argument("sweep_dir", type=Path)
        command.add_argument("--run", default="S6_max_radius_8", help="the run the views are chosen for")
        command.add_argument("--baseline", default="S0_baseline")
    commands.choices["select"].add_argument("--count", type=int, default=3, help="views per tercile and kind")
    commands.choices["compose"].add_argument("--runs", nargs="+", default=[], help="runs to show")
    command = commands.add_parser("config")
    command.set_defaults(function=config)
    command.add_argument("source", type=Path)
    command.add_argument("destination", type=Path)
    arguments = parser.parse_args(arguments)
    arguments.function(arguments)


if __name__ == "__main__":
    main()
