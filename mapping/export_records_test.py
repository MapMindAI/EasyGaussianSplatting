from pathlib import Path

import pycolmap
import pytest

from mapping import export_records
from mapping.panorama_database import SampledVideo


def test_check_sampling_refuses_another_frame_rate(tmp_path):
    database_path = tmp_path / "database.db"
    with pycolmap.Database.open(database_path) as database:
        for camera_id in (1, 2):
            database.write_camera(
                pycolmap.Camera.create_from_model_name(camera_id, "PINHOLE", 8, 16, 16),
                use_camera_id=True,
            )
        for image_id in range(1, 5):
            database.write_image(
                pycolmap.Image(name=f"{image_id}.jpg", camera_id=1 + image_id % 2, image_id=image_id),
                use_image_id=True,
            )

    export_records.check_sampling(database_path, [SampledVideo(Path("a.mp4"), 0, 2, 0.5)])
    with pytest.raises(SystemExit):
        export_records.check_sampling(database_path, [SampledVideo(Path("a.mp4"), 0, 3, 0.5)])
