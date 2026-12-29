"""Build a COLMAP rig database of cube-map views from a panorama video.

Every sampled equirectangular frame is reprojected into 90-degree-FOV pinhole
cube faces and registered as one COLMAP frame of a single rig: the front face
is the rig's reference sensor, and each remaining face is mounted on it by a
pure rotation, since all faces are rendered about the panorama's optical
centre. Mapping the faces as a rig leaves global SfM one pose to solve per
panorama instead of one per face, and holds the faces' relative orientations
at their exact values.
"""
import contextlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from pycolmap import logging

from common.record.recorder import RecordWriter, index_path

from .image_records import RECORDS_DIRECTORY, encode, image_message, image_record_path
from .triton.extraction import GLOBAL_FEATURES_FILENAME

# forward, up, right, in equirect camera axes (+X left, +Y up, +Z forward).
# That frame is right-handed, like the (x=right, y=down, z=forward) pinhole
# camera frame, so each face's (right, -up, forward) is a proper rotation and
# the faces are not mirrored.
FACE_AXES = {
    "front": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "right": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "back": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "left": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "up": ((0, 1, 0), (0, 0, -1), (-1, 0, 0)),
    "down": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
}

# Every face. The nadir shows whoever is carrying the rig, which person masking
# takes out of training, and the ground it also sees is texture the mapper can
# match on.
DEFAULT_FACES = ("front", "right", "back", "left", "up", "down")

# The rig's reference sensor: every other face's sensor_from_rig is expressed
# relative to this one.
REFERENCE_FACE = "front"

def face_to_equirect_matrix(face):
    """Camera axes (x=right, y=down, z=forward) expressed in equirect-camera
    axes, as columns."""
    forward, up, right = (np.array(v, dtype=np.float64) for v in FACE_AXES[face])
    return np.stack([right, -up, forward], axis=1)


def face_rotation(face):
    """Rotation from equirect-camera axes to this face's camera axes."""
    # The inverse (transpose, since orthonormal) of face_to_equirect_matrix
    # rotates equirect-camera-frame vectors into this face's camera frame.
    return face_to_equirect_matrix(face).T


# Gravity in the rig frame, which is the reference face's camera frame. The
# panorama's own axes put +Y up, so rotating its down axis into that face gives
# the direction an upright capture falls in -- whichever face is the reference.
RIG_DOWN = face_rotation(REFERENCE_FACE) @ np.array([0.0, -1.0, 0.0])


def sensor_from_rig(face):
    """This face's pose in the rig frame, which is the reference face's camera
    frame. The faces share the panorama's optical centre, so the mounting is a
    pure rotation."""
    rotation = face_rotation(face) @ face_rotation(REFERENCE_FACE).T
    return pycolmap.Rigid3d(np.hstack([rotation, np.zeros((3, 1))]))


def build_remap(face, face_size, equirect_width, equirect_height):
    to_equirect = face_to_equirect_matrix(face)
    u, v = np.meshgrid(np.arange(face_size), np.arange(face_size))
    ndc_x = 2.0 * (u + 0.5) / face_size - 1.0
    ndc_y = 2.0 * (v + 0.5) / face_size - 1.0
    ndc = np.stack([ndc_x, ndc_y, np.ones_like(ndc_x)], axis=-1)

    directions = ndc @ to_equirect.T
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)

    # Longitude grows to the viewer's right, along -X.
    theta = np.arctan2(-directions[..., 0], directions[..., 2])
    phi = np.arcsin(np.clip(directions[..., 1], -1.0, 1.0))

    map_x = ((theta / (2 * np.pi) + 0.5) * equirect_width).astype(np.float32)
    map_y = ((0.5 - phi / np.pi) * equirect_height).astype(np.float32)
    # Fixed-point maps: cv2.remap's fast path, and half the memory of the
    # float32 pair (8 MB per face at a 1024 face size).
    return cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)


def face_focal_length(face_size):
    # 90-degree FOV: tan(45 deg) == 1 spans the half-width of the face in NDC.
    return face_size / 2.0


def face_camera(camera_id, face_size):
    camera = pycolmap.Camera.create_from_model_name(
        camera_id, "PINHOLE", face_focal_length(face_size), face_size, face_size
    )
    # The focal length comes from the reprojection rather than a calibration,
    # so it is exact; global SfM warns and falls back to estimating focal
    # lengths from the view graph unless it is told that.
    camera.has_prior_focal_length = True
    return camera


def default_face_size(video_path):
    """A quarter of the panorama's width, which is what a 90-degree face needs
    to hold the equirectangular frame's angular resolution: the full 360 spans
    `width` pixels, so one face's 90 spans a quarter of them."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        sys.exit(f"Could not open {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    capture.release()
    if width <= 0:
        sys.exit(f"Could not read the frame width of {video_path}")
    return width // 4


def image_name(face, frame_index):
    """The database name of one cube face of one sampled panorama."""
    return f"{face}/{frame_index:06d}.jpg"


def parse_image_name(name):
    """The face and panorama index that `image_name` encoded."""
    face, _, index = name.partition("/")
    return face, int(Path(index).stem)


def sampling_step(video_path, frame_rate):
    """Video frames between the samples below, and the video's own frame rate.

    Timing a sampled frame -- which is what pairs it with a GPS fix -- needs
    both, so the sampling is derived here rather than in the loop.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        sys.exit(f"Could not open {video_path}")
    rate = capture.get(cv2.CAP_PROP_FPS) or frame_rate
    capture.release()
    return max(1, round(rate / frame_rate)), rate


def video_stream(video_path):
    """Width, height and pixel format of the video's first stream."""
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,pix_fmt", "-of", "json", str(video_path)],
        capture_output=True, text=True, check=True,
    ).stdout
    stream = json.loads(output)["streams"][0]
    return stream["width"], stream["height"], stream["pix_fmt"]


def decode_command(video_path, step, pixel_format, use_cuda, frame_count=None):
    """FFmpeg writing every `step`-th frame to stdout as raw BGR, stopping after
    `frame_count` of them if given.

    With CUDA, frames stay on the GPU until `select` drops the unsampled ones,
    so only samples are downloaded: downloading every 8K frame costs as much as
    decoding it in software.
    """
    select = f"select=not(mod(n\\,{step}))"
    if use_cuda:
        download_format = "p010le" if "10" in pixel_format else "nv12"
        input_arguments = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        filters = f"{select},hwdownload,format={download_format}"
    else:
        input_arguments, filters = [], select
    return [
        "ffmpeg", "-v", "error", *input_arguments, "-i", str(video_path),
        "-vf", filters, "-fps_mode", "passthrough",
        *(["-frames:v", str(frame_count)] if frame_count else []),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]


def cuda_decodes(video_path, step, pixel_format):
    """Whether NVDEC can decode this video, which needs a GPU run with the
    "video" driver capability and a codec and size the GPU supports."""
    result = subprocess.run(
        decode_command(video_path, step, pixel_format, use_cuda=True, frame_count=1),
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    if result.returncode != 0:
        logging.warning(f"NVDEC cannot decode {video_path}: {result.stderr.strip()[-500:]}")
    return result.returncode == 0


def iter_panorama_frames(video_path, frame_rate):
    """Yields every `frame_rate`-th frame per second of the video."""
    step, _ = sampling_step(video_path, frame_rate)
    width, height, pixel_format = video_stream(video_path)
    use_cuda = cuda_decodes(video_path, step, pixel_format)
    logging.info(f"Decoding {video_path} with {'NVDEC' if use_cuda else 'the CPU'}")
    frame_size = width * height * 3
    with subprocess.Popen(
        decode_command(video_path, step, pixel_format, use_cuda), stdout=subprocess.PIPE,
    ) as process:
        try:
            while len(data := process.stdout.read(frame_size)) == frame_size:
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        finally:
            # A consumer that stops early leaves FFmpeg to exit on the closed pipe.
            process.stdout.close()
    if process.returncode != 0:
        sys.exit(f"FFmpeg failed to decode {video_path}; see its error above")


def render_face(panorama, remap):
    """The face `remap` samples from `panorama`, JPEG-encoded."""
    face = cv2.remap(panorama, *remap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return encode(face)


@dataclass(frozen=True)
class SampledVideo:
    path: Path
    start_frame_index: int
    stop_frame_index: int
    seconds_per_frame: float


def sampled_videos(video_paths, frame_rate):
    """The contiguous frame-index range and timing of each input video."""
    frame_index = 0
    videos = []
    for video_path in video_paths:
        step, rate = sampling_step(video_path, frame_rate)
        capture = cv2.VideoCapture(str(video_path))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        sample_count = (frame_count - 1) // step + 1 if frame_count else 0
        videos.append(SampledVideo(
            Path(video_path), frame_index, frame_index + sample_count, step / rate,
        ))
        frame_index += sample_count
    return videos


def expected_image_count(videos, faces):
    """The number of cube-face images the sampled videos require."""
    panorama_count = sum(
        video.stop_frame_index - video.start_frame_index for video in videos
    )
    return panorama_count * len(faces)


def iter_sampled_panoramas(videos, frame_rate, face_size, faces):
    """Yields (frame index, panorama, remap by face) for every sampled panorama
    of `videos`, so callers render the faces they need."""
    from tqdm import tqdm

    for video in videos:
        remaps = {}
        panoramas = tqdm(
            iter_panorama_frames(video.path, frame_rate),
            desc=f"Cube faces from {video.path.name}",
            total=video.stop_frame_index - video.start_frame_index,
            unit="panorama",
        )
        for local_index, panorama in enumerate(panoramas):
            if not remaps:
                height, width = panorama.shape[:2]
                remaps = {face: build_remap(face, face_size, width, height) for face in faces}
                logging.info(f"Panorama frames are {width}x{height}")
            yield video.start_frame_index + local_index, panorama, remaps


def write_image_records(videos, frame_rate, face_size, names, frame_fixes, records_path):
    """Renders the cube-face images in `names` from `videos` into one record per
    face under `records_path`; returns the names written, in order.
    `frame_fixes` maps frame indices to the GPS fix their faces carry."""
    parsed = [parse_image_name(name) for name in names]
    faces = [face for face in FACE_AXES if face in {face for face, _ in parsed}]
    frame_indices = {frame_index for _, frame_index in parsed}
    # A video holding none of the names is not decoded at all.
    videos = [
        video for video in videos
        if any(video.start_frame_index <= index < video.stop_frame_index for index in frame_indices)
    ]
    focal_length = face_focal_length(face_size)
    written = []
    pending = []

    def write_face(writer, name, panorama, remap, fix):
        writer.write(name, image_message(render_face(panorama, remap), focal_length, fix))

    def wait_pending():
        for name, task in pending:
            task.result()
            written.append(name)
        pending.clear()

    with contextlib.ExitStack() as stack:
        # cv2 and the record syncs release the GIL, so the faces render and write
        # in parallel; one task per face at a time keeps each record in order.
        pool = stack.enter_context(ThreadPoolExecutor(len(faces)))
        writers = {
            face: stack.enter_context(RecordWriter(image_record_path(records_path, face)))
            for face in faces
        }
        for frame_index, panorama, remaps in iter_sampled_panoramas(
            videos, frame_rate, face_size, faces
        ):
            # The previous panorama's faces were written while FFmpeg decoded this one.
            wait_pending()
            fix = frame_fixes.get(frame_index)
            for face in faces:
                name = image_name(face, frame_index)
                if name in names:
                    task = pool.submit(write_face, writers[face], name, panorama, remaps[face], fix)
                    pending.append((name, task))
        wait_pending()
    return written


def write_rig_database(database_path, cameras, frames):
    """Writes a database of one rig holding `cameras`, by face, each mounted on
    the reference face as `sensor_from_rig` puts it. `frames` maps each frame id
    to its image names by face."""
    rig = pycolmap.Rig()
    rig.rig_id = 1
    rig.add_ref_sensor(cameras[REFERENCE_FACE].sensor_id)
    for face, camera in cameras.items():
        if face != REFERENCE_FACE:
            rig.add_sensor(camera.sensor_id, sensor_from_rig(face))

    image_id = 0
    with (
        pycolmap.Database.open(database_path) as database,
        # One commit: per-row commits are a round trip each to a network mount,
        # and an incomplete database is rebuilt anyway.
        pycolmap.DatabaseTransaction(database),
    ):
        for camera in cameras.values():
            database.write_camera(camera, use_camera_id=True)
        database.write_rig(rig, use_rig_id=True)
        for frame_id, names in frames.items():
            frame = pycolmap.Frame()
            frame.frame_id = frame_id
            frame.rig_id = rig.rig_id
            for face, name in names.items():
                image_id += 1
                image = pycolmap.Image(
                    name=name, camera_id=cameras[face].camera_id, image_id=image_id
                )
                database.write_image(image, use_image_id=True)
                frame.add_data_id(image.data_id)
            database.write_frame(frame, use_frame_id=True)


def build_database(video_paths, workspace_path, frame_rate, face_size, faces,
                   frame_fixes):
    """Writes the cube faces into `<workspace_path>/records/images/<face>` and a
    `database.db` holding one camera per face, the rig mounting them, and one
    frame per panorama. A `face_size` of None takes the first video's
    `default_face_size`. `frame_fixes` maps frame indices to the GPS fix their
    faces' records carry.

    Returns without touching a complete database and records: later stages
    write their own output into that same database, so rebuilding it would
    throw their work away.
    """
    video_paths = [Path(video_path) for video_path in video_paths]
    if not video_paths:
        raise ValueError("At least one panorama video is required")
    videos = sampled_videos(video_paths, frame_rate)
    desired_image_count = expected_image_count(videos, faces)
    workspace_path = Path(workspace_path)
    database_path = workspace_path / "database.db"
    records_path = workspace_path / RECORDS_DIRECTORY
    records_complete = all(
        index_path(image_record_path(records_path, face)).exists() for face in faces
    )
    if database_path.exists() and records_complete:
        with pycolmap.Database.open(database_path) as database:
            database_image_count = database.num_images()
            if desired_image_count and database_image_count == desired_image_count:
                logging.info(f"{database_path} already holds images, keeping it")
                return videos
            logging.info(
                f"{database_path} holds {database_image_count} images; rebuilding "
                f"for {desired_image_count} images"
            )

    if face_size is None:
        face_size = default_face_size(video_paths[0])

    database_path.unlink(missing_ok=True)
    (workspace_path / GLOBAL_FEATURES_FILENAME).unlink(missing_ok=True)
    logging.info(
        f"Database settings: frame_rate={frame_rate}, face_size={face_size}, "
        f"faces={','.join(faces)}"
    )
    names = {
        image_name(face, frame_index)
        for video in videos
        for frame_index in range(video.start_frame_index, video.stop_frame_index)
        for face in faces
    }
    # The database lists what was decoded, which a video's frame count only estimates.
    written = set(write_image_records(videos, frame_rate, face_size, names, frame_fixes, records_path))
    if not written:
        sys.exit(f"Extracted no frames from {', '.join(map(str, video_paths))}")

    cameras = {face: face_camera(index, face_size) for index, face in enumerate(faces, start=1)}
    frame_indices = sorted({parse_image_name(name)[1] for name in written})
    write_rig_database(database_path, cameras, {
        frame_index + 1: {
            face: name for face in faces if (name := image_name(face, frame_index)) in written
        }
        for frame_index in frame_indices
    })

    logging.info(
        f"Registered {len(frame_indices)} panorama frames x {len(faces)} faces "
        f"in {database_path}"
    )
    return videos


def parse_faces(value):
    faces = value.split(",")
    unknown = set(faces) - set(FACE_AXES)
    if unknown:
        sys.exit(f"Unknown face(s): {', '.join(sorted(unknown))}")
    if REFERENCE_FACE not in faces:
        sys.exit(f"The face list must include '{REFERENCE_FACE}', the rig's reference sensor")
    return faces
