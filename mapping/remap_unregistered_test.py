"""Tests for linking the images a mapping left out."""

import sys
from contextlib import nullcontext

import numpy as np
import pycolmap
import pytest

from mapping import gps, remap_unregistered
from mapping.remap_unregistered import drop_failed_pairs, main


def test_drops_only_the_pairs_without_enough_verified_matches(tmp_path):
    with pycolmap.Database.open(tmp_path / "database.db") as database:
        camera_id = database.write_camera(pycolmap.Camera.create_from_model_id(
            1, pycolmap.CameraModelId.PINHOLE, 500, 1000, 1000
        ))
        for index in range(4):
            database.write_image(pycolmap.Image(name=f"{index}.jpg", camera_id=camera_id))
        for pair, num_matches in (((1, 2), 15), ((1, 3), 14)):
            matches = np.repeat(np.arange(num_matches, dtype=np.uint32)[:, None], 2, axis=1)
            geometry = pycolmap.TwoViewGeometry()
            geometry.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
            geometry.inlier_matches = matches
            database.write_matches(*pair, matches)
            database.write_two_view_geometry(*pair, geometry)

        assert drop_failed_pairs(database, {(1, 4), (1, 3), (1, 2)}) == [(1, 3), (1, 4)]

        assert database.exists_matches(1, 2) and database.exists_two_view_geometry(1, 2)
        assert not database.exists_matches(1, 3)
        assert not database.exists_two_view_geometry(1, 3)


@pytest.mark.parametrize("num_linked,joined", [(0, False), (2, False), (2, True)])
def test_the_map_is_backed_up_and_replaced_only_when_a_part_joined(
        tmp_path, monkeypatch, num_linked, joined):
    model = tmp_path / "sparse" / "0" / "images.bin"
    model.parent.mkdir(parents=True)
    model.write_text("old")
    (tmp_path / gps.TRANSFORM_FILENAME).write_text("old")

    def run_mapping_stage(workspace_path, frame_rate, revise):
        model.write_text(revise("solved"))
        return model.parent

    monkeypatch.setattr(remap_unregistered, "discover_required_videos", lambda _: [])
    monkeypatch.setattr(remap_unregistered, "check_sampling", lambda *_: None)
    monkeypatch.setattr(remap_unregistered, "registered_names", lambda _: {"front/0.jpg"})
    monkeypatch.setattr(remap_unregistered, "link_unregistered", lambda *_: (set(), num_linked))
    monkeypatch.setattr(remap_unregistered, "link_overlapping", lambda *_: 0)
    monkeypatch.setattr(remap_unregistered, "place_parts", lambda *_: joined)
    monkeypatch.setattr(remap_unregistered, "refine", lambda *_: "joined")
    monkeypatch.setattr(remap_unregistered, "run_mapping_stage", run_mapping_stage)
    monkeypatch.setattr(sys, "argv", ["remap_unregistered", "--workspace_path", str(tmp_path)])

    main()

    backups = list(tmp_path.glob("sparse_backup_*"))
    if not joined:
        assert model.read_text() == "old" and not backups
    else:
        assert model.read_text() == "joined"
        assert (backups[0] / "0" / "images.bin").read_text() == "old"
        assert (backups[0] / gps.TRANSFORM_FILENAME).read_text() == "old"


def test_counts_the_links_an_interrupted_run_left(tmp_path, monkeypatch):
    with pycolmap.Database.open(tmp_path / "database.db") as database:
        camera_id = database.write_camera(pycolmap.Camera.create_from_model_id(
            1, pycolmap.CameraModelId.PINHOLE, 500, 1000, 1000
        ))
        for index in range(3):
            database.write_image(pycolmap.Image(name=f"{index}.jpg", camera_id=camera_id))
    monkeypatch.setattr(remap_unregistered, "read_global_features", lambda _: {
        1: np.array([1.0, 0.0]), 2: np.array([1.0, 0.0]), 3: np.array([1.0, 0.0]),
    })
    monkeypatch.setattr(remap_unregistered, "image_records", lambda _: nullcontext())
    monkeypatch.setattr(remap_unregistered, "FlexGlueMatcher", lambda *_: None)
    monkeypatch.setattr(remap_unregistered, "drop_failed_pairs", lambda _, pairs: [(2, 3)])
    monkeypatch.setattr(remap_unregistered, "match_pairs", lambda *_: 0)

    # Of the pairs (1, 3) and (2, 3), the earlier run linked the first.
    assert remap_unregistered.link_unregistered(
        tmp_path, None, {"0.jpg", "1.jpg"}, 3, 100.0, 1
    ) == ({(1, 3), (2, 3)}, 1)
