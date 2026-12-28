import cv2
import numpy as np
import pycolmap

from common.proto import record_pb2
from mapping.image_records import point_colors


class SolidImages:
    """Records whose every image is one RGB color, losslessly encoded."""

    def __init__(self, colors, width, height):
        self.colors, self.width, self.height = colors, width, height

    def read(self, name):
        bgr = np.full((self.height, self.width, 3), self.colors[name][::-1], dtype=np.uint8)
        return record_pb2.Image(jpeg=cv2.imencode(".png", bgr)[1].tobytes())


def test_point_colors_average_the_images_observing_them():
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_cameras_per_rig = 1
    options.num_frames_per_rig = 4
    options.num_points3D = 30
    reconstruction = pycolmap.synthesize_dataset(options)
    camera = next(iter(reconstruction.cameras.values()))
    colors = {
        image.name: np.array([40 * index, 255 - 40 * index, 7], dtype=np.uint8)
        for index, image in enumerate(reconstruction.images.values())
    }

    point_colors(reconstruction, SolidImages(colors, camera.width, camera.height))

    assert all(point.track.length() > 1 for point in reconstruction.points3D.values())
    for point3D_id, point in reconstruction.points3D.items():
        observing = [reconstruction.image(element.image_id).name for element in point.track.elements]
        expected = np.rint(np.mean([colors[name] for name in observing], axis=0))
        np.testing.assert_array_equal(reconstruction.point3D(point3D_id).color, expected)
