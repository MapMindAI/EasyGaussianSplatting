import numpy as np
import pytest
from PIL import Image

from mapping.benchmark.detail_split_comparison import (
    RENDERS_NAME, VIEWS_NAME, crop_window, main, read_views, select_views, view_depths_path)
from gsplat_server.parameters import load_parameters

IMAGES = [f"front/{index:06d}.jpg" for index in range(9)]
DEPTHS = dict(zip(IMAGES, [1.0, 2, 3, 10, 11, 12, 20, 30, 40]))
RUN_PSNR = [21, 23, 20, 20, 20.5, 19.5, 19, 18, 20.2]


def rows(psnr):
    return [{"image": image, "psnr": str(value)} for image, value in zip(IMAGES, psnr)]


def test_selects_gains_losses_and_typical_views_in_each_tercile():
    views = select_views(rows([20] * 9), {"S6": rows(RUN_PSNR)}, DEPTHS, count=1)
    assert [(group, kind, image) for group, kind, _, image, *_ in views] == [
        ("close", "gain", IMAGES[1]), ("close", "loss", IMAGES[2]), ("close", "typical", IMAGES[0]),
        ("medium", "gain", IMAGES[4]), ("medium", "loss", IMAGES[5]), ("medium", "typical", IMAGES[3]),
        ("far", "gain", IMAGES[8]), ("far", "loss", IMAGES[7]), ("far", "typical", IMAGES[6])]
    assert views[0][2:] == ("S6", IMAGES[1], 1, 20.0, 23.0)


def test_each_run_gets_its_own_views_once_per_tercile():
    views = select_views(rows([20] * 9), {"S6": rows(RUN_PSNR), "E4": rows(RUN_PSNR[::-1])}, DEPTHS, count=1)
    # Close changes: S6 +1, +3, 0; E4 +0.2, -2, -1. E4's largest loss is S6's largest gain, already shown.
    assert [(kind, run, image) for group, kind, run, image, *_ in views if group == "close"] == [
        ("gain", "S6", IMAGES[1]), ("gain", "E4", IMAGES[0]), ("loss", "S6", IMAGES[2])]


def test_rejects_runs_evaluated_on_different_views():
    with pytest.raises(SystemExit):
        select_views(rows([20] * 9), {"S6": rows([20] * 9)[::-1]}, DEPTHS, count=1)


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
    return sweep_dir / name


def test_select_then_compose_writes_one_sheet_per_view(tmp_path, capsys):
    baseline = write_run(tmp_path / "error_aware_mcmc", "E0_baseline", [20] * 9, 120)
    run = write_run(tmp_path / "detail_split_mcmc", "S6_max_radius_8", RUN_PSNR, 110)
    lines = ["image,median_depth"] + [f"{image},{depth}" for image, depth in DEPTHS.items()]
    (run / "detail_split_views.csv").write_text("\n".join(lines) + "\n")
    output_dir = tmp_path / "comparison"
    runs = ["--baseline", str(baseline), "--runs", str(run)]

    main(["select", str(output_dir), "--workspace", str(tmp_path), *runs])
    assert capsys.readouterr().out.strip() == "1,2,0,4,5,3,8,7,6"
    assert len(read_views(output_dir / VIEWS_NAME)) == 9

    (output_dir / "00_close_front_000005.jpg").write_bytes(b"stale")
    main(["compose", str(output_dir), *runs])
    sheets = sorted(output_dir.glob("*.jpg"))
    assert [sheet.name for sheet in sheets[:2]] == ["00_close_gain_S6_max_radius_8_front_000001.jpg",
                                                    "01_close_loss_S6_max_radius_8_front_000002.jpg"]
    assert len(sheets) == 9
    # Ground truth, the baseline, and the run, full views above the crops.
    assert Image.open(sheets[0]).width == 3 * 960


def test_view_depths_come_from_a_detail_split_sweep_of_the_workspace(tmp_path):
    with pytest.raises(SystemExit):
        view_depths_path(tmp_path)
    depths = tmp_path / "detail_split_mcmc" / "S0_baseline" / "detail_split_views.csv"
    depths.parent.mkdir(parents=True)
    depths.write_text("image,median_depth\n")
    assert view_depths_path(tmp_path) == depths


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
