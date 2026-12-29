"""Undistorts a mapped capture into pinhole images and a model to match, for
training, whose loader does not read FULL_OPENCV cameras."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pycolmap
from pycolmap import logging

from common.record.face_records import face_of
from common.record.recorder import RecordWriter

from ..image_records import DEPTHS, SEGMENTATIONS, decode, encode, image_record_path, image_records


def undistorted_camera(camera):
    """The pinhole camera of `camera`'s size seeing the largest upright
    rectangle its image fills, so that the undistorted image has no blank border."""
    width, height = camera.width, camera.height
    x, y = np.arange(width + 1.0), np.arange(height + 1.0)

    def rays(x, y):
        return np.asarray(camera.cam_from_img(np.column_stack(np.broadcast_arrays(x, y))))

    left, right = rays(0.0, y)[:, 0].max(), rays(float(width), y)[:, 0].min()
    top, bottom = rays(x, 0.0)[:, 1].max(), rays(x, float(height))[:, 1].min()
    if not (left < right and top < bottom):
        raise ValueError(f"Camera {camera.camera_id}'s distortion leaves no image to keep")
    focal_x, focal_y = width / (right - left), height / (bottom - top)
    pinhole = pycolmap.Camera.create_from_model_name(
        camera.camera_id, "PINHOLE", focal_x, width, height
    )
    pinhole.params = [focal_x, focal_y, -left * focal_x, -top * focal_y]
    return pinhole


def undistortion_map(camera, pinhole):
    """cv2.remap's maps from `camera`'s image to `pinhole`'s."""
    # COLMAP puts the upper-left pixel's centre at (0.5, 0.5), OpenCV at (0, 0).
    u, v = np.meshgrid(np.arange(pinhole.width) + 0.5, np.arange(pinhole.height) + 0.5)
    rays = np.column_stack([
        (u.ravel() - pinhole.principal_point_x) / pinhole.focal_length_x,
        (v.ravel() - pinhole.principal_point_y) / pinhole.focal_length_y,
        np.ones(u.size),
    ])
    pixels = np.asarray(camera.img_from_cam(rays), dtype=np.float32) - 0.5
    return pixels[:, 0].reshape(u.shape), pixels[:, 1].reshape(u.shape)


def undistort_model(model, pinholes):
    """Gives `model` the cameras `pinholes` and moves its keypoints to match,
    dropping the observations that fall outside the undistorted images."""
    outside = []
    for image in model.images.values():
        camera, pinhole = model.cameras[image.camera_id], pinholes[image.camera_id]
        points = image.points2D
        if not len(points):
            continue
        rays = np.asarray(camera.cam_from_img(np.array([point.xy for point in points])))
        pixels = np.asarray(pinhole.img_from_cam(np.column_stack([rays[:, :2], np.ones(len(rays))])))
        inside = ((pixels >= 0) & (pixels < [pinhole.width, pinhole.height])).all(axis=1)
        for index, (point, pixel) in enumerate(zip(points, pixels)):
            point.xy = pixel
            if point.has_point3D() and not inside[index]:
                outside.append((image.image_id, index))
    for camera_id, pinhole in pinholes.items():
        camera = model.cameras[camera_id]
        camera.model = pinhole.model
        camera.params = pinhole.params
    for image_id, index in outside:
        # Dropping one observation can delete its point, and so the others.
        if model.image(image_id).points2D[index].has_point3D():
            model.delete_observation(image_id, index)
    model.update_point_3d_errors()
    return len(outside)


def undistort_records(model, pinholes, records_path, output_path):
    """Writes the images `model` holds poses for, undistorted from the records
    under `records_path` into one record per camera under `output_path`."""
    from tqdm import tqdm

    names = {}
    for image in model.images.values():
        if image.has_pose:
            names.setdefault(image.camera_id, []).append(image.name)

    with image_records(records_path) as records, \
            tqdm(total=sum(map(len, names.values())), desc="Undistorting images") as progress:
        def undistort_camera(camera_id):
            maps = undistortion_map(model.cameras[camera_id], pinholes[camera_id])
            camera_name = face_of(names[camera_id][0])
            with RecordWriter(image_record_path(output_path, camera_name)) as writer:
                for name in sorted(names[camera_id]):
                    message = records.read(name)
                    undistorted = cv2.remap(
                        decode(message), *maps, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                    )
                    message.jpeg = encode(undistorted)
                    message.focal_length_pixels = pinholes[camera_id].mean_focal_length()
                    writer.write(name, message)
                    progress.update()

        # cv2 and the record syncs release the GIL.
        with ThreadPoolExecutor(len(names)) as pool:
            list(pool.map(undistort_camera, names))


def undistort_capture(model_path, records_path, output_records_path, output_model_path):
    """Undistorts the model at `model_path` and its images under `records_path`."""
    model = pycolmap.Reconstruction(model_path)
    pinholes = {
        camera_id: undistorted_camera(camera) for camera_id, camera in model.cameras.items()
    }
    undistort_records(model, pinholes, records_path, output_records_path)
    for stale in (SEGMENTATIONS, DEPTHS):
        if (output_records_path / stale).exists():
            logging.warning(f"{output_records_path / stale} was made from the previous "
                            "undistortion; delete it to make it again")
    num_outside = undistort_model(model, pinholes)
    output_model_path.mkdir(parents=True, exist_ok=True)
    model.write(output_model_path)
    logging.info(
        f"Wrote {output_records_path} and {output_model_path}: {model.num_reg_images()} pinhole "
        f"images, {num_outside} observations dropped at their borders"
    )
