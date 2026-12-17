import json

from mapping.benchmark.summarize_observation_scale_mcmc import (
    compare,
    main,
    matching_baseline,
    parse_flight,
    view_groups,
)

IMAGES = [f"{face}/{frame:06d}.jpg" for frame in range(3) for face in ("front", "down")]


def test_views_split_by_distance_face_and_flight():
    depths = {image: float(index) for index, image in enumerate(IMAGES)}
    groups = view_groups(IMAGES, depths, [parse_flight("first=0-0"), parse_flight("rest=1-2")])
    close, medium, far = (members for label, members in groups.items()
                          if label.startswith(("close", "medium", "far")))
    assert close == IMAGES[:2] and medium == IMAGES[2:4] and far == IMAGES[4:]
    assert groups["downward (down face)"] == IMAGES[1::2]
    assert groups["flight first"] == IMAGES[:2] and len(groups["flight rest"]) == 4


def test_views_without_a_depth_stay_out_of_the_distance_groups():
    groups = view_groups(IMAGES, {IMAGES[0]: 1.0}, [])
    assert [label for label in groups if label.startswith(("close", "medium", "far"))] == ["close (≤ 1.0)"]
    assert len(groups["all"]) == len(IMAGES)


def test_comparison_is_view_by_view():
    baseline = {image: {"psnr": 20.0, "ssim": 0.5, "lpips": 0.3} for image in IMAGES}
    run = {image: {"psnr": 20.0 + index % 2, "ssim": 0.5, "lpips": 0.3} for index, image in enumerate(IMAGES)}
    row = compare(run, baseline, IMAGES[:4])
    assert row["views"] == 4 and row["change"] == 0.5 and row["not_worse"] == 4
    assert row["ssim_change"] == 0 and row["lpips_change"] == 0


def test_runs_pair_with_the_baseline_of_their_seed():
    runs = {"D0_baseline": None, "D0_baseline_seed43": None}
    assert matching_baseline("D2_strength_0.5_seed43", "D0_baseline", runs) == "D0_baseline_seed43"
    assert matching_baseline("D2_strength_0.5_seed44", "D0_baseline", runs) == "D0_baseline"
    assert matching_baseline("D2_strength_0.5", "D0_baseline", runs) == "D0_baseline"


def write_run(directory, psnr, relocations=()):
    (directory / "stats").mkdir(parents=True)
    (directory / "cfg.proto.txt").write_text("")
    lines = ["image,psnr,ssim,lpips"] + [f"{image},{psnr + index},0.8,0.2" for index, image in enumerate(IMAGES)]
    (directory / "stats" / "val_step79999_per_image.csv").write_text("\n".join(lines) + "\n")
    if relocations:
        (directory / "observation_scale_relocation.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in relocations))


def test_report_compares_runs_and_relocation(tmp_path):
    record = {"relocated": 10, "opacity_drawn_close_score_mean": 0.4, "weight_drawn_close_score_mean": 0.48,
              "sampled_close_score_mean": 0.5, "opacity_drawn_top_decile_fraction": 0.1,
              "weight_drawn_top_decile_fraction": 0.14, "sampled_top_decile_fraction": 0.15,
              "unique_parents": 9, "seconds": 0.2, "population_close_score_histogram": [1] * 10}
    old_record = {key: value for key, value in record.items() if not key.startswith(("opacity", "weight"))}
    write_run(tmp_path / "D0_baseline", 20.0)
    write_run(tmp_path / "D0_baseline_seed43", 20.1)
    write_run(tmp_path / "D0_baseline_seed44", 20.9)
    write_run(tmp_path / "D2_strength_0.5", 20.5, [record, record])
    write_run(tmp_path / "D2_strength_0.5_seed43", 20.3, [old_record])
    write_run(tmp_path / "D2_strength_0.5_seed44", 20.7)
    refreshes = [{"step": step, "seen_fraction": 0.9, "seen_close_score_mean_before": 0.5,
                  "seen_close_score_mean_after": 0.6, "seen_close_score_absolute_change": 0.2}
                 for step in (999, 1999, 2999)]
    (tmp_path / "D2_strength_0.5" / "observation_scale_refresh.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in refreshes))
    depths = tmp_path / "views.csv"
    depths.write_text("image,median_depth\n" + "".join(f"{image},{index}\n" for index, image in enumerate(IMAGES)))
    main([str(tmp_path), "--view-depths", str(depths), "--flight", "all_frames=0-2"])
    report = (tmp_path / "report.md").read_text()
    assert "| all | D2_strength_0.5 | D0_baseline | 6 | 23.00 | 0.8000 | 0.2000 | +0.50 (6/6) |" in report
    assert "| all | D2_strength_0.5_seed43 | D0_baseline_seed43 | 6 | 22.80 | 0.8000 | 0.2000 | +0.20 (6/6) |" in report
    assert "| all | D2_strength_0.5 | 3 | +0.17 | +0.50 +0.20 -0.20 | +0.0000 | +0.0000 |" in report
    assert "flight all_frames" in report
    assert "| D2_strength_0.5 | 2 | 20 | 0.400 → 0.480 → 0.500 | 1.200 | 0.100 → 0.140 → 0.150 | 0.900 |" in report
    assert "| D2_strength_0.5_seed43 | 1 | 10 | — → — → 0.500 | — | — → — → 0.150 |" in report
    assert "| D2_strength_0.5 | 3 | 23.000 | 0.163 |" in report
    assert "| D2_strength_0.5 | last of 3 | 2999 | 0.900 | 0.500 → 0.600 | 0.200 |" in report
