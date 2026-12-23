"""Tests for the HTML comparison of training runs."""

import json

import numpy as np
import pytest
from PIL import Image

from mapping.benchmark.report import comparison_report

SIZE = 64


@pytest.fixture(autouse=True)
def no_tensorboard(monkeypatch):
    monkeypatch.setattr(comparison_report, "read_loss_curve", lambda run_dir: [[10, 0.1], [30, 0.05]])


def write_run(run_dir, error, opacities_lr, images=("front/000000.jpg", "down/000000.jpg")):
    for name in ("stats", "renders"):
        (run_dir / name).mkdir(parents=True)
    rows = [f"{image},{30 - error},0.9,{error / 100}" for image in images]
    (run_dir / "stats/val_step0099_per_image.csv").write_text(
        "\n".join(["image,psnr,ssim,lpips", *rows]) + "\n")
    (run_dir / "stats/val_step0099.json").write_text(json.dumps({"num_GS": 2_000_000}))
    (run_dir / "stats/train_step0099_rank0.json").write_text(json.dumps({"ellipse_time": 7200}))
    for index in range(len(images)):
        pixels = np.full((SIZE, 2 * SIZE, 3), 100, np.uint8)
        pixels[: SIZE // 2, SIZE:] += error
        Image.fromarray(pixels).save(run_dir / f"renders/val_step99_{index:04d}.png")
    (run_dir / "cfg.proto.txt").write_text(
        f"refine_stop_iter: 70\nopacities_lr: {opacities_lr}\nbackground_color {{\n  red: 1.0\n}}\n")
    (run_dir / "cfg.yml").write_text(
        f"max_steps: 100\nopacities_lr: {opacities_lr}\nresult_dir: {run_dir}\n"
        "strategy: !!python/object:gsplat.strategy.mcmc.MCMCStrategy\n  refine_stop_iter: 70\n")
    run_dir.with_name(f"{run_dir.name}.log").write_text(
        "it/s]Step 20: Relocated 1000000 GSs. Now\nDetail-aware split: split 500000, relocated 1\n"
        "Step 40: Relocated 2000000 GSs.\n")
    return run_dir


def test_report_compares_finished_runs(tmp_path):
    workspace = tmp_path / "capture"
    good = write_run(workspace / "good", 5, 0.001)
    bad = write_run(workspace / "bad", 20, 0.005)
    training = workspace / "training"
    training.mkdir()
    output_dir = tmp_path / "comparison"
    data = comparison_report.build_report([good, bad, training], output_dir)

    assert data["title"] == "capture: training comparison"
    assert data["runs"] == ["good", "bad"]
    assert data["left_out"] == ["training (no final evaluation with saved renders)"]
    assert data["configuration"] == [["opacities_lr", "0.001", "0.005"]]
    assert [row["best"] for row in data["scores"][:3:2]] == [0, 0]
    assert data["scores"][0]["values"] == ["25.00", "10.00"]
    assert data["scores"][0]["wins"] == [2, 0]
    # Only the upper half holds an error, and down/ is not a side view.
    upper, lower = data["scores"][3:]
    assert upper["values"][0] == f"{-20 * np.log10(5 / 255):.2f}"
    assert (upper["wins"], lower["wins"]) == ([1, 0], [1, 1])
    assert data["facts"] == [
        ["Gaussians", "2.0M", "2.0M"],
        ["Training time", "2 h 00 min", "2 h 00 min"],
        ["Gaussians relocated in total", "3.0M", "3.0M"],
        ["Gaussians split in total", "0.5M", "0.5M"],
    ]
    assert data["different_truth"] == 0

    page = (output_dir / "index.html").read_text()
    assert "@@DATA" not in page
    names = {path.name for path in (output_dir / "images").iterdir()}
    assert {"view000_truth.jpg", "view001_1.jpg", "view000_difference_0_1.jpg", "crop001_0.jpg"} <= names


def test_trainer_configuration_wins(tmp_path):
    run_dir = write_run(tmp_path / "run", 5, 0.005)
    (run_dir / "cfg.proto.txt").write_text(
        "iterations: 80000\nopacities_lr: 0.005\nmin_opacity: 0.01\nscale_ratio: 5.0\n"
        "mcmc_detail_split_offset: 0.45\nmcmc_prune_every: 0\n")
    (run_dir / "cfg.yml").write_text(
        "max_steps: 2000\nopacities_lr: 0.002\nresult_dir: /run\npacked: false\n"
        "strategy: !!python/object:gsplat.strategy.mcmc.MCMCStrategy\n"
        "  min_opacity: 0.01\n  detail_split_offset: 0.44999998807907104\n")
    assert comparison_report.read_configuration(run_dir) == {
        "iterations": "2000", "opacities_lr": "0.002", "min_opacity": "0.01", "scale_ratio": "5",
        "mcmc_detail_split_offset": "0.45", "mcmc_prune_every": "0", "packed": "false"}


def test_report_needs_two_comparable_runs(tmp_path):
    runs = [
        write_run(tmp_path / "a", 5, 0.001),
        write_run(tmp_path / "b", 5, 0.001, ("front/000008.jpg",)),
    ]
    with pytest.raises(SystemExit):
        comparison_report.build_report(runs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_other_held_out_images_are_left_out(tmp_path):
    runs = [
        write_run(tmp_path / "other", 5, 0.001, ("front/000008.jpg",)),
        write_run(tmp_path / "a", 5, 0.001),
        write_run(tmp_path / "b", 5, 0.001),
    ]
    compared, left_out = comparison_report.select_comparable(runs)
    assert [run["name"] for run in compared] == ["a", "b"]
    assert left_out == ["other (other held-out images)"]


def test_find_runs(tmp_path):
    for name in ("run_2", "run_1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "cfg.proto.txt").touch()
    (tmp_path / "sparse").mkdir()
    first, second = tmp_path / "run_1", tmp_path / "run_2"
    assert comparison_report.find_runs([tmp_path]) == [first, second]
    assert comparison_report.find_runs([second, tmp_path]) == [second, first]
    with pytest.raises(SystemExit):
        comparison_report.find_runs([tmp_path / "sparse"])


def test_error_difference_colours():
    image = comparison_report.error_difference_image(np.array([[0.0, 100.0, 7.0]]), np.array([[100.0, 0.0, 7.0]]))
    assert image.tolist() == [[[255, 0, 0], [0, 0, 255], [255, 255, 255]]]


def test_most_divergent_window():
    errors = np.zeros((2, 1920, 1920))
    errors[1, 640:1280, 1280:] = 10
    assert comparison_report.most_divergent_window(errors) == (10.0, 1280, 640)


def test_crops_cover_different_faces_first():
    faces = ["front", "front", "back", "left", "down"]
    windows = [(9, 0, 0), (8, 0, 0), (1, 0, 0), (3, 0, 0), (2, 0, 0)]
    assert comparison_report.choose_crops(faces, windows) == [0, 3, 4, 2]
