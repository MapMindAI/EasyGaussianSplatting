import json

import pytest

from mapping.backend.detail_split import LOG_NAME, SIGNALS, VIEW_DEPTHS_NAME
from mapping.benchmark.summarize_detail_split_mcmc import (
    main,
    matching_baseline,
    split_summary,
    view_groups,
)

IMAGES = [f"{face}/{index:04d}.jpg" for face in ("down", "front") for index in range(3)]


def test_view_groups_split_by_distance_tercile_and_face():
    depths = {image: depth for image, depth in zip(IMAGES, [1, 2, 3, 4, 5, 6])}
    groups = view_groups(IMAGES, depths)
    assert groups["all"] == IMAGES
    assert [len(members) for label, members in groups.items() if label.startswith(("close", "far"))] == [2, 2]
    assert groups["face down"] == IMAGES[:3]


def test_runs_pair_with_the_baseline_of_their_seed():
    runs = {"S0_baseline": 0, "S0_baseline_seed43": 0, "S2": 0, "S2_seed43": 0, "S2_seed44": 0}
    assert matching_baseline("S2_seed43", "S0_baseline", runs) == "S0_baseline_seed43"
    assert matching_baseline("S2", "S0_baseline", runs) == "S0_baseline"
    assert matching_baseline("S2_seed44", "S0_baseline", runs) == "S0_baseline"


def event(split, relocated, value):
    signals = {f"{side}_{name}": value if side == "split" else 1.0
               for side in ("eligible", "split")
               for name in SIGNALS}
    return {"step": 100, "gaussians": 100, "dead": split + relocated, "observed": 50, "eligible": 20,
            "split": split, "relocated": relocated, "seconds": 0.5, **signals}


def test_split_summary_weights_signals_by_split_count(tmp_path):
    (tmp_path / LOG_NAME).write_text("\n".join(json.dumps(record) for record in
                                               [event(1, 5, 2.0), event(3, 1, 4.0), event(0, 4, 0)]) + "\n")
    summary = split_summary(tmp_path)
    assert (summary["events"], summary["split"], summary["relocated"]) == (3, 4, 10)
    assert summary["split_gradient"] == 3.5
    assert summary["eligible_fraction"] == pytest.approx(0.2)


def write_run(sweep, name, psnr, log=None):
    stats = sweep / name / "stats"
    stats.mkdir(parents=True)
    (sweep / name / "cfg.proto.txt").write_text("")
    rows = "".join(f"{image},{psnr + index},0.8,0.2\n" for index, image in enumerate(IMAGES))
    (stats / "val_step79999_per_image.csv").write_text("image,psnr,ssim,lpips\n" + rows)
    if log is not None:
        (sweep / name / LOG_NAME).write_text(json.dumps(log) + "\n")
        (sweep / name / VIEW_DEPTHS_NAME).write_text(
            "image,median_depth\n" + "".join(f"{image},{index + 1}\n" for index, image in enumerate(IMAGES)))


def test_report_compares_each_run_with_its_baseline(tmp_path):
    write_run(tmp_path, "S0_baseline", 20.0)
    write_run(tmp_path, "S2_fraction_0.5", 20.5, event(2, 2, 3.0))
    main([str(tmp_path)])
    report = (tmp_path / "report.md").read_text()
    assert "| all | S2_fraction_0.5 | 1 | +0.500 | +0.500 |" in report
    assert "## Splits" in report and "| 1 → 3 |" in report
