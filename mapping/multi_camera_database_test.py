"""Tests for the multi-camera rig database: time association and what it writes."""

import cv2
import numpy as np
import pycolmap
import pytest

from common.proto import record_pb2
from common.record.recorder import RecordWriter
from mapping.image_records import image_record_path
from mapping.multi_camera_database import build_database, nearest_in_time

MILLISECOND = 1_000_000
START = 1646729172608377227


def write_records(workspace_path, timestamps, **fields):
    """One record per camera of `timestamps`, which maps it to milliseconds."""
    jpeg = cv2.imencode(".jpg", np.zeros((8, 16, 3), np.uint8))[1].tobytes()
    for camera, milliseconds in timestamps.items():
        with RecordWriter(image_record_path(workspace_path / "records", camera)) as writer:
            for index, value in enumerate(milliseconds):
                image = record_pb2.Image(jpeg=jpeg, focal_length_pixels=10.0)
                image.meta.timestamp = START + value * MILLISECOND
                writer.write(f"{camera}/{index:06d}.jpg", image)


def read_frames(workspace_path):
    """Each frame's image names, and the database's cameras and rigs."""
    with pycolmap.Database.open(workspace_path / "database.db") as database:
        names = {image.data_id: image.name for image in database.read_all_images()}
        frames = [
            {names[data_id] for data_id in frame.data_ids}
            for frame in sorted(database.read_all_frames(), key=lambda frame: frame.frame_id)
        ]
        return frames, database.read_all_cameras(), database.read_all_rigs()


@pytest.mark.parametrize("difference, joined", [(0, True), (49, True), (-49, True),
                                                (50, False), (80, False)])
def test_only_images_under_50_ms_away_join(difference, joined):
    timestamps = [START + difference * MILLISECOND]

    assert nearest_in_time([START], timestamps) == ({0: 0} if joined else {})


def test_the_nearest_image_wins_a_reference():
    timestamps = [START + offset * MILLISECOND for offset in (-30, 10, 10, 40)]

    assert nearest_in_time([START], timestamps) == {0: 1}


def test_images_join_by_time_rather_than_index(tmp_path):
    write_records(tmp_path, {"front": [0, 100, 200], "left": [95, 260, 330], "back": [1, 101, 201]})

    build_database(tmp_path)

    frames, cameras, (rig,) = read_frames(tmp_path)
    assert frames == [
        {"front/000000.jpg", "back/000000.jpg"},
        {"front/000001.jpg", "back/000001.jpg", "left/000000.jpg"},
        {"front/000002.jpg", "back/000002.jpg"},
    ]
    assert {camera.model.name for camera in cameras} == {"FULL_OPENCV"}
    assert rig.ref_sensor_id.id == 1
    assert len(rig.non_ref_sensors) == 2


def test_a_single_camera_is_a_rig_of_one(tmp_path):
    write_records(tmp_path, {"front": [0, 100]})

    build_database(tmp_path)

    frames, cameras, (rig,) = read_frames(tmp_path)
    assert frames == [{"front/000000.jpg"}, {"front/000001.jpg"}]
    assert len(cameras) == 1
    assert rig.num_sensors() == 1


def test_a_complete_database_is_kept(tmp_path):
    write_records(tmp_path, {"front": [0, 100]})
    build_database(tmp_path)
    (tmp_path / "global_features.npz").touch()

    build_database(tmp_path)

    assert (tmp_path / "global_features.npz").exists()


@pytest.mark.parametrize("cameras", [["left"], ["front", "sideways"]])
def test_a_missing_front_or_an_unknown_camera_is_refused(tmp_path, cameras):
    write_records(tmp_path, {camera: [0] for camera in cameras})

    with pytest.raises(SystemExit):
        build_database(tmp_path)
