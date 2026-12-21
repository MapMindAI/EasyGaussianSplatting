import numpy as np
import pytest
from PIL import Image

from mapping.benchmark.detail_split_comparison import (
    COMPARISON_NAME, RENDERS_NAME, VIEWS_NAME, crop_window, main, read_views, select_views, view_depths_path)
from gsplat_server.parameters import load_parameters

IMAGES = [f"front/{index:06d}.jpg" for index in range(9)]
DEPTHS = dict(zip(IMAGES, [1.0, 2, 3, 10, 11, 12, 20, 30, 40]))
RUN_PSNR = [21, 23, 20, 20, 20.5, 19.5, 19, 18, 20.2]


def rows(psnr):
    return [{"image": image, "psnr": str(value)} for image, value in zip(IMAGES, psnr)]


def test_selects_gains_losses_and_typical_views_in_each_tercile():
    views = select_views(rows([20] * 9), rows(RUN_PSNR), DEPTHS, count=1)
    assert [(group, kind, image) for group, kind, image, *_ in views] == [
        ("close", "gain", IMAGES[1]), ("close", "loss", IMAGES[2]), ("close", "typical", IMAGES[0]),
        ("medium", "gain", IMAGES[4]), ("medium", "loss", IMAGES[5]), ("medium", "typical", IMAGES[3]),
        ("far", "gain", IMAGES[8]), ("far", "loss", IMAGES[7]), ("far", "typical", IMAGES[6])]
    assert views[0][3:] == (1, 20.0, 23.0)


def test_rejects_runs_evaluated_on_different_views():
    with pytest.raises(SystemExit):
        select_views(rows([20] * 9), rows([20] * 9)[::-1], DEPTHS, count=1)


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
    write_run(tmp_path, "S0_baseline", [20] * 9, 120)
    write_run(tmp_path, "S6_max_radius_8", RUN_PSNR, 110)
    lines = ["image,median_depth"] + [f"{image},{depth}" for image, depth in DEPTHS.items()]
    (tmp_path / "S0_baseline" / "detail_split_views.csv").write_text("\n".join(lines) + "\n")

    main(["select", str(tmp_path), "--count", "1"])
    assert capsys.readouterr().out.strip() == "1,2,0,4,5,3,8,7,6"
    assert len(read_views(tmp_path / COMPARISON_NAME / VIEWS_NAME)) == 9

    (tmp_path / COMPARISON_NAME / "00_close_front_000005.jpg").write_bytes(b"stale")
    main(["compose", str(tmp_path), "--runs", "S0_baseline", "S6_max_radius_8"])
    sheets = sorted((tmp_path / COMPARISON_NAME).glob("*.jpg"))
    assert [sheet.name for sheet in sheets[:2]] == ["00_close_gain_front_000001.jpg", "01_close_loss_front_000002.jpg"]
    assert len(sheets) == 9
    # Ground truth and two runs, full views above the crops.
    assert Image.open(sheets[0]).width == 3 * 960


def test_view_depths_come_from_a_detail_split_sweep_beside_the_sweep(tmp_path):
    depths = tmp_path / "detail_split_mcmc" / "S0_baseline" / "detail_split_views.csv"
    depths.parent.mkdir(parents=True)
    depths.write_text("image,median_depth\n")
    (tmp_path / "error_aware_mcmc" / "E0_baseline").mkdir(parents=True)
    assert view_depths_path(tmp_path / "error_aware_mcmc") == depths
    with pytest.raises(SystemExit):
        view_depths_path(tmp_path / "detail_split_mcmc" / "S0_baseline")


def test_config_drops_fields_this_checkout_does_not_know(tmp_path):
    source, destination = tmp_path / "source.proto.txt", tmp_path / "destination.proto.txt"
    source.write_text("cap_max: 123\nmcmc_error_enabled: true\nsh_degree: 0\n"
                      "unknown_message {\n  red: 1\n}\nbackground_color {\n  red: 0.5\n}\n")
    main(["config", str(source), str(destination)])
    parameters = load_parameters(destination)
    assert parameters.cap_max == 123
    # A zero overrides the default rather than falling back to it.
    assert parameters.sh_degree == 0
    assert parameters.background_color.red == 0.5
