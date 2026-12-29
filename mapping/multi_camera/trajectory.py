"""A multi-camera capture's GPS track, from the trajectory.json beside its image
records: a list of fixes, each a Unix-nanosecond timestamp, latitude, longitude,
and altitude."""
import json

from common.record.face_records import face_of

from .. import gps
from ..image_records import IMAGES, RECORDS_DIRECTORY
from ..panorama_database import REFERENCE_FACE, parse_image_name


def trajectory_path(workspace_path):
    return workspace_path / RECORDS_DIRECTORY / IMAGES / "trajectory.json"


class TimestampedTrack:
    """The track at each reference image's own timestamp, by frame index."""

    def __init__(self, fixes, frame_timestamps, source):
        start = min(fix["timestamp"] for fix in fixes)
        self._track = gps.GpsTrack([
            gps.GpsFix((fix["timestamp"] - start) * 1e-9,
                       fix["latitude"], fix["longitude"], fix["altitude"])
            for fix in fixes
        ])
        self._seconds = {
            index: (timestamp - start) * 1e-9 for index, timestamp in frame_timestamps.items()
        }
        self.epsg = self._track.epsg
        self.sources = [source]

    def position_at_frame(self, frame_index):
        return self._track.position_at(self._seconds[frame_index])


def read_track(workspace_path, records):
    """The capture's track, or None without a trajectory.json."""
    path = trajectory_path(workspace_path)
    if not path.exists():
        return None
    return TimestampedTrack(json.loads(path.read_text()), {
        parse_image_name(name)[1]: records.read(name).meta.timestamp
        for name in records.names() if face_of(name) == REFERENCE_FACE
    }, path)
