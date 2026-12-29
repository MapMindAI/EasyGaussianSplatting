"""The report a mapping run writes beside its model: what was mapped, the
cameras it solved, and how closely the map follows the GPS track."""

from collections import Counter
from datetime import datetime

import numpy as np
import pycolmap
from pycolmap import logging

from common.record.face_records import face_of

from .panorama_database import REFERENCE_FACE

REPORT_FILENAME = "mapping_report.md"
# Pixels between the samples of a camera's distortion.
_DISTORTION_GRID_STEP = 16
_GPS_THRESHOLDS_METRES = (1, 2, 5)


def distortion_displacements(camera):
    """Pixels between where `camera` images a grid of rays and where the pinhole
    camera fitting them best would. Fitting takes out what a focal length and
    principal point explain, which trade off against the distortion terms."""
    x, y = np.meshgrid(
        np.arange(0.5, camera.width, _DISTORTION_GRID_STEP),
        np.arange(0.5, camera.height, _DISTORTION_GRID_STEP),
    )
    pixels = np.column_stack([x.ravel(), y.ravel()])
    rays = np.array([ray if ray is not None else (np.nan, np.nan)
                     for ray in map(camera.cam_from_img, pixels)], dtype=float)
    valid = np.isfinite(rays).all(axis=1)
    pixels, rays = pixels[valid], rays[valid]
    errors = [
        np.polyval(np.polyfit(rays[:, axis], pixels[:, axis], 1), rays[:, axis]) - pixels[:, axis]
        for axis in range(2)
    ]
    return np.hypot(*errors)


def _table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(map(str, line)) + " |" for line in lines]


def _summary_lines(model, num_images):
    images = [image for image in model.images.values() if image.has_pose]
    return _table(["Statistic", "Value"], [
        ["Images mapped", f"{len(images)} of {num_images} "
                          f"({len(images) / num_images:.1%})"],
        ["Frames mapped", model.num_reg_frames()],
        ["Points", model.num_points3D()],
        ["Observations", model.compute_num_observations()],
        ["Mean observations per image",
         f"{model.compute_mean_observations_per_reg_image():.1f}"],
        ["Mean track length", f"{model.compute_mean_track_length():.2f}"],
        ["Mean reprojection error", f"{model.compute_mean_reprojection_error():.3f} px"],
    ])


def _mounting_cells(sensor_from_rig):
    """Yaw, pitch, and offset of a camera on the rig."""
    rotation = sensor_from_rig.rotation.matrix()
    # The optical axis in the rig frame: x right, y down, z forward.
    right, down, forward = rotation[2]
    centre = -rotation.T @ sensor_from_rig.translation
    return [
        f"{np.degrees(np.arctan2(right, forward)):.2f}",
        f"{-np.degrees(np.arcsin(np.clip(down, -1, 1))):.2f}",
        ", ".join(f"{value:.3f}" for value in centre),
    ]


def _camera_lines(model, records_per_camera, images_per_camera):
    names, mapped, observations = {}, Counter(), Counter()
    for image in model.images.values():
        if image.has_pose:
            name = face_of(image.name)
            names[image.camera_id] = name
            mapped[name] += 1
            observations[name] += image.num_points3D
    names = dict(sorted(names.items()))
    mounting = {}
    for rig in model.rigs.values():
        for sensor_id, sensor_from_rig in rig.non_ref_sensors.items():
            if sensor_from_rig is not None:
                mounting[sensor_id.id] = sensor_from_rig

    lines = _table(
        ["Camera", "Recorded", "In database", "Mapped", "Observations per image"],
        [[name, records_per_camera[name], images_per_camera[name], mapped[name],
          f"{observations[name] / mapped[name]:.1f}"] for name in names.values()],
    )
    intrinsics, mountings = [], []
    for camera_id, name in names.items():
        camera = model.cameras[camera_id]
        displacements = distortion_displacements(camera)
        intrinsics.append([
            name, camera.model.name, f"{camera.width}x{camera.height}",
            f"{camera.focal_length_x:.1f}, {camera.focal_length_y:.1f}",
            f"{camera.principal_point_x:.1f}, {camera.principal_point_y:.1f}",
            f"{displacements.mean():.2f}", f"{displacements.max():.2f}",
        ])
        if camera_id in mounting:
            mountings.append([name, *_mounting_cells(mounting[camera_id])])
    lines += ["", "Distortion is the distance to the best-fitting pinhole camera, over the image.", ""]
    lines += _table(["Camera", "Model", "Size", "Focal length (px)", "Principal point (px)",
                     "Mean distortion (px)", "Largest distortion (px)"], intrinsics)
    if mountings:
        lines += ["", f"Mounting relative to {REFERENCE_FACE}; offsets are right, down, "
                      "forward, in map units.", ""]
        lines += _table(["Camera", "Yaw right (°)", "Pitch up (°)", "Offset"], mountings)
    return lines


def _gps_lines(residuals, source):
    if residuals is None:
        return ["The map is not aligned to GPS, so its scale is arbitrary."]
    return [
        f"The map is in metres, from {source}.",
        "Residuals are horizontal, over every mapped frame with a fix.", "",
        *_table(["Statistic", "Value"], [
            ["Frames compared", len(residuals)],
            ["Median", f"{np.median(residuals):.2f} m"],
            ["RMS", f"{np.sqrt(np.mean(residuals ** 2)):.2f} m"],
            ["90th percentile", f"{np.percentile(residuals, 90):.2f} m"],
            ["Largest", f"{residuals.max():.2f} m"],
            *([f"Within {limit} m", f"{np.mean(residuals <= limit):.1%}"]
              for limit in _GPS_THRESHOLDS_METRES),
        ]),
    ]


def write_report(workspace_path, model, record_names, residuals, gps_source):
    """Writes mapping_report.md for `model`, mapped from `workspace_path`'s
    database. `residuals` are its frames' distances to the GPS track in metres,
    or None for a map not aligned to one."""
    with pycolmap.Database.open(workspace_path / "database.db") as database:
        database_names = [image.name for image in database.read_all_images()]

    def per_camera(names):
        return Counter(face_of(name) for name in names)

    path = workspace_path / REPORT_FILENAME
    path.write_text("\n".join([
        "# Mapping report", "",
        f"{workspace_path}, {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}", "",
        "## Map", "", *_summary_lines(model, len(database_names)), "",
        "## Cameras", "",
        *_camera_lines(model, per_camera(record_names), per_camera(database_names)), "",
        "## GPS accuracy", "", *_gps_lines(residuals, gps_source), "",
    ]))
    logging.info(f"Wrote {path}")
