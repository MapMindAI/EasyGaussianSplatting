import numpy as np
import pytest
from PIL import Image

from mapping.benchmark.detail_split_comparison import (
    COMPARISON_NAME, RENDERS_NAME, VIEWS_NAME, crop_window, main, read_views, select_views)

IMAGES = [f"front/{index:06d}.jpg" for index in range(6)]
DEPTHS = dict(zip(IMAGES, [1.0, 2, 3, 10, 20, 30]))


def rows(psnr):
    return [{"image": image, "psnr": str(value)} for image, value in zip(IMAGES, psnr)]


def test_selects_the_largest_close_gains_and_far_losses():
    views = select_views(rows([20] * 6), rows([21, 23, 20, 20, 19, 18]), DEPTHS, count=1)
    assert views == [("close", IMAGES[1], 1, 20.0, 23.0), ("far", IMAGES[5], 5, 20.0, 18.0)]


def test_rejects_runs_evaluated_on_different_views():
    with pytest.raises(SystemExit):
        select_views(rows([20] * 6), rows([20] * 6)[::-1], DEPTHS, count=1)


def test_crop_window_finds_where_the_error_changes_most():
    ground_truth = np.zeros((20, 30, 3))
    baseline = np.full_like(ground_truth, 0.5)
    run = baseline.copy()
    run[2:6, 20:24] = 0
    run[12:16, 3:7] = 1
    assert crop_window(ground_truth, baseline, run, 4, -1) == (2, 20)
    assert crop_window(ground_truth, baseline, run, 4, 1) == (12, 3)


def write_run(sweep_dir, name, psnr, render_value):
    stats = sweep_dir / name / "stats"
    stats.mkdir(parents=True)
    lines = ["image,psnr,ssim,lpips"] + [f"{image},{value},0.8,0.2" for image, value in zip(IMAGES, psnr)]
    (stats / "val_step99_per_image.csv").write_text("\n".join(lines) + "\n")
    renders = sweep_dir / name / RENDERS_NAME / "renders"
    renders.mkdir(parents=True)
    for index in range(len(IMAGES)):
        canvas = np.concatenate([np.full((60, 80, 3), 100), np.full((60, 80, 3), render_value)], axis=1)
        Image.fromarray(canvas.astype(np.uint8)).save(renders / f"val_step99_{index:04d}.png")


def test_select_then_compose_writes_one_sheet_per_view(tmp_path, capsys):
    write_run(tmp_path, "S0_baseline", [20] * 6, 120)
    write_run(tmp_path, "S6_max_radius_8", [21, 23, 20, 20, 19, 18], 110)
    lines = ["image,median_depth"] + [f"{image},{depth}" for image, depth in DEPTHS.items()]
    (tmp_path / "S0_baseline" / "detail_split_views.csv").write_text("\n".join(lines) + "\n")

    main(["select", str(tmp_path), "--count", "1"])
    assert capsys.readouterr().out.strip() == "1,5"
    assert [view["image"] for view in read_views(tmp_path / COMPARISON_NAME / VIEWS_NAME)] == [IMAGES[1], IMAGES[5]]

    main(["compose", str(tmp_path), "--runs", "S0_baseline", "S6_max_radius_8"])
    sheets = sorted((tmp_path / COMPARISON_NAME).glob("*.jpg"))
    assert [sheet.name for sheet in sheets] == ["00_close_front_000001.jpg", "01_far_front_000005.jpg"]
    # Ground truth and two runs, full views above the crops.
    assert Image.open(sheets[0]).width == 3 * 960
