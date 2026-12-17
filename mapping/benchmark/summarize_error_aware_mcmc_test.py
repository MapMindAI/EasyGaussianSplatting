import json
from types import SimpleNamespace

import numpy as np

from mapping.benchmark.summarize_error_aware_mcmc import (
    build_report,
    face_and_flight,
    observation_labels,
    read_run,
)


def test_face_and_flight_come_from_the_image_path():
    assert face_and_flight("DJI_0013/front/000001.jpg") == ("front", "DJI_0013")
    assert face_and_flight("down/000001.jpg") == ("down", "-")
    assert face_and_flight("frame.jpg") == ("-", "-")


def observations(*depths):
    return {f"{index}.jpg": SimpleNamespace(depths=np.array(values, dtype=float))
            for index, values in enumerate(depths)}


def test_observation_labels_use_positive_median_depths():
    labels = observation_labels("/nonexistent", observations([1, 2, -50], [5], [9, 9], []))
    assert labels == {"0.jpg": "close", "1.jpg": "medium", "2.jpg": "far", "3.jpg": "unobserved"}


def test_observation_labels_read_the_manifest(tmp_path):
    (tmp_path / "observation_groups.txt").write_text("0.jpg close\n")
    assert observation_labels(tmp_path, observations([1], [2])) == {"0.jpg": "close", "1.jpg": "unlisted"}


def write_run(sweep, name, psnr, test_every=2, events=None):
    run = sweep / name
    stats = run / "renders_test_every_1" / "stats"
    stats.mkdir(parents=True)
    rows = "".join(f"front/{index}.jpg,{psnr + index},0.8,0.2\n" for index in range(4))
    (stats / "val_step0099_per_image.csv").write_text("image,psnr,ssim,lpips\n" + rows)
    (run / "cfg.proto.txt").write_text(f"iterations: 100\ntest_every: {test_every}\n")
    (run / "stats").mkdir()
    (run / "stats" / "train_step0099_rank0.json").write_text(json.dumps({"num_GS": 10, "mem": 1.5}))
    (run / "sweep_status.txt").write_text("exit_status 0\nwall_seconds 3600\n")
    if events:
        (run / "error_aware_mcmc").mkdir()
        (run / "error_aware_mcmc" / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return read_run(run, 1)


def test_report_compares_each_run_with_its_seed_baseline(tmp_path):
    event = {"observed_fraction": 0.5, "scoring_seconds": 2.0, "peak_before_gib": 1.0,
             "peak_after_scoring_gib": 1.25, "peak_after_event_gib": 1.5,
             "relocation_targets": {"count": 3, "mean_error_score": 0.6, "expected_error_score": 0.55,
                                    "mcmc_expected_error_score": 0.5}}
    old_event = {**event, "relocation_targets": {"count": 3, "mean_error_score": 0.6}}
    runs = [write_run(tmp_path, "E0_baseline", 20), write_run(tmp_path, "E0_baseline_seed43", 20.5),
            write_run(tmp_path, "E4_both_mix_0.5", 21, events=[event]),
            write_run(tmp_path, "E4_both_mix_0.5_seed43", 22, events=[old_event]),
            write_run(tmp_path, "E4_both_mix_0.5_seed44", 23)]
    labels = {f"front/{index}.jpg": "close" if index < 2 else "far" for index in range(4)}
    faces = {name: "front" for name in labels}
    report = build_report(runs, "E0_baseline", labels, faces, faces)
    # Held out at test_every 2: front/0 (close) and front/2 (far).
    assert ("| `E4_both_mix_0.5` | `E0_baseline` | 2 | 22.00 | +1.000 | 0.8000 | 0.2000 | +0.000 | 10 | 1.00 h "
            "| 1.5 GB |") in report
    assert "| `E4_both_mix_0.5_seed43` | `E0_baseline_seed43` | 2 | 23.00 | +1.500 |" in report
    # No seed-44 baseline: the default seed's.
    assert "| `E4_both_mix_0.5_seed44` | `E0_baseline` | 2 | 24.00 | +3.000 |" in report
    assert "| close | `E4_both_mix_0.5_seed43` | 1 | 22.00 | +1.500 |" in report
    assert "| far | `E4_both_mix_0.5` | 1 | 23.00 | +1.000 |" in report
    assert ("| `E4_both_mix_0.5` | 3 | 23.000 ± 1.000 | 0.800 ± 0.000 | 0.200 ± 0.000 | +1.833 "
            "| +1.000 / +1.500 / +3.000 | +0.0000 |") in report
    assert "| `E4_both_mix_0.5` | 1 | 0 | 0.50 | 0.0 min | 2.00 s | 1.100 | - | 1.50 GiB | 0.25 GiB |" in report
    assert "| `E4_both_mix_0.5_seed43` | 1 | 0 | 0.50 | 0.0 min | 2.00 s | - | - |" in report
