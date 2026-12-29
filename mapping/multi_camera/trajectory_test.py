"""Tests for reading a multi-camera capture's GPS trajectory."""

import json

import pytest

from common.proto import record_pb2
from mapping import gps
from mapping.multi_camera.trajectory import read_track, trajectory_path

SECOND = 1_000_000_000
START = 1646729172608377227


class Records:
    def __init__(self, timestamps):
        self._timestamps = timestamps

    def names(self):
        return list(self._timestamps)

    def read(self, name):
        return record_pb2.Image(meta=record_pb2.META(timestamp=self._timestamps[name]))


def test_frames_are_placed_by_their_own_timestamps(tmp_path):
    path = trajectory_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([
        {"id": i, "timestamp": START + i * SECOND, "latitude": 22.78 + i * 1e-5,
         "longitude": 113.51, "altitude": 10.0 + i}
        for i in range(2)
    ]))
    records = Records({
        "front/000000.jpg": START,
        "front/000001.jpg": START + SECOND // 2,
        "front/000002.jpg": START + 10 * SECOND,
        "left/000000.jpg": START + SECOND,
    })

    track = read_track(tmp_path, records)

    first = gps.position_of(track, "front/000000.jpg", None)
    middle = gps.position_of(track, "front/000001.jpg", None)
    assert first[2] == pytest.approx(10.0)
    assert middle[2] == pytest.approx(10.5, abs=1e-6)
    assert middle[1] - first[1] == pytest.approx(0.55, abs=0.01)
    assert gps.position_of(track, "front/000002.jpg", None) is None


def test_a_capture_without_a_trajectory_has_no_track(tmp_path):
    assert read_track(tmp_path, Records({})) is None
