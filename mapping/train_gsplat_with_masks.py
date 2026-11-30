#!/usr/bin/env python3
"""Run gsplat's simple_trainer with the per-image masks segment_people.py writes.

gsplat's COLMAP dataset only carries one mask per camera (the undistortion
ROI), so per-image masks are attached here instead: its __getitem__ is wrapped
to load "<data_dir>/masks/<image_name>.png" alongside each image. Takes
simple_trainer's own arguments, plus --job_parameters, and --block to train one block
(doc/block_training.md).
"""
import concurrent.futures
import json
import os
import pathlib
import pprint
import runpy
import sys

# Running this file puts mapping/ on sys.path, where mapping/triton/ shadows the
# triton package torch probes for on import.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [path for path in sys.path if os.path.abspath(path or ".") != SCRIPT_DIR]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import tqdm  # noqa: E402
from PIL import Image  # noqa: E402

GSPLAT_ROOT = pathlib.Path(os.environ.get("GSPLAT_DIR", pathlib.Path(__file__).resolve().parents[1] / "third_party" / "gsplat"))
EXAMPLES_DIR = str(GSPLAT_ROOT / "examples")


def listed_files(dataset, folder):
    """Paths, relative to it, of the files under `folder` in the dataset's data_dir.

    Listed once per dataset rather than checked per item: each check is a
    round trip on a network mount, and training loads every item many times.
    """
    cache = dataset.__dict__.setdefault("_listed_files", {})
    if folder not in cache:
        root = pathlib.Path(dataset.parser.data_dir) / folder
        cache[folder] = {path.relative_to(root).as_posix() for path in files_under(root)}
    return cache[folder]


def attach_masks(dataset_class):
    original_getitem = dataset_class.__getitem__

    def __getitem__(self, item):
        data = original_getitem(self, item)
        image_name = self.parser.image_names[self.indices[item]]
        if f"{image_name}.png" not in listed_files(self, "masks"):
            return data
        height, width = data["image"].shape[:2]
        mask = load_training_mask(self.parser.data_dir, image_name, (width, height))
        if mask is not None:
            assert self.patch_size is None, "masks are not cropped along with patches"
            data["mask"] = torch.from_numpy(mask)
        return data

    dataset_class.__getitem__ = __getitem__


def resize_image(source_path, resized_path, factor):
    """Write one image downscaled by `factor` as PNG, as gsplat's Parser expects.

    `draft` lets libjpeg decode straight at 1/2, 1/4, or 1/8 scale, which is
    most of the cost of decoding full size and filtering down.
    """
    with Image.open(source_path) as image:
        size = (round(image.width / factor), round(image.height / factor))
        image.draft("RGB", size)
        image = image.convert("RGB")
        if image.size != size:
            image = image.resize(size, Image.BICUBIC)
        # Renamed into place, so an interrupted write never leaves a truncated
        # PNG that a resumed run would take as done.
        image.save(resized_path + ".partial", format="PNG", compress_level=1)
    os.replace(resized_path + ".partial", resized_path)


def resize_images(image_dir, resized_dir, factor):
    """Resize every image under `image_dir` in parallel, skipping ones already written.

    Output paths mirror gsplat's _resize_image_folder: the same relative path
    with a .png extension, so the Parser pairs them with the COLMAP names.
    """
    jobs = []
    for directory, _, files in os.walk(image_dir):
        output_directory = os.path.join(resized_dir, os.path.relpath(directory, image_dir))
        os.makedirs(output_directory, exist_ok=True)
        for name in files:
            resized_path = os.path.join(output_directory, os.path.splitext(name)[0] + ".png")
            if not os.path.isfile(resized_path):
                jobs.append((os.path.join(directory, name), resized_path))
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        futures = [pool.submit(resize_image, source_path, resized_path, factor)
                   for source_path, resized_path in jobs]
        for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(futures),
                                desc=f"Downscaling images by {factor}x", unit="image"):
            future.result()


def downsample_images(parser_class):
    """Write the images_<factor>/ folder gsplat's Parser requires but never creates.

    Staged under another name because the Parser takes any images_<factor>/ as
    complete; resize_images skips files already written, so an interrupted
    resize resumes rather than training on part of the images.
    """
    original_init = parser_class.__init__

    def __init__(self, data_dir, factor=1, **kwargs):
        resized_dir = os.path.join(data_dir, f"images_{factor}")
        if factor > 1 and not os.path.isdir(resized_dir):
            staging_dir = resized_dir + "_partial"
            resize_images(os.path.join(data_dir, "images"), staging_dir, factor)
            os.replace(staging_dir, resized_dir)
        original_init(self, data_dir=data_dir, factor=factor, **kwargs)

    parser_class.__init__ = __init__


def attach_depths(dataset_class, depth_filter):
    """Supply the depth supervision simple_trainer's --depth_loss consumes.

    Its own source is the sparse COLMAP points, which it looks up in
    parser.point_indices -- a dict with no entry at all for a cube face SfM
    barely covered. That path is switched off and answered here with what
    generate_depth.py wrote, which is denser and covers the textureless surfaces
    SfM never triangulated. The file holds the depth model's full output at its
    own resolution in the COLMAP frame (mapping/depth/depth_maps.py); it is
    filtered by `depth_filter` and the image's training mask, each
    kept map pixel placed at its centre in the image as loaded, and put into
    the parser's normalized world. The scale comes off the parser rather than a module global so it
    survives a dataloader worker that re-imports instead of forking.
    """
    original_getitem = dataset_class.__getitem__

    def __getitem__(self, item):
        self.load_depths = False
        data = original_getitem(self, item)
        image_name = self.parser.image_names[self.indices[item]]
        assert self.patch_size is None, "depths are not cropped along with patches"
        height, width = data["image"].shape[:2]
        rows = np.zeros((0, 3), dtype=np.float32)
        file_name = f"{image_name}{DEPTH_SUFFIX}"
        if file_name in listed_files(self, "depths"):
            depth_map = load_depth_map(pathlib.Path(self.parser.data_dir, "depths", file_name))
            if depth_map is not None:
                mask = data["mask"].numpy() if "mask" in data else None
                depth = supervised_depth(depth_map, mask, depth_filter)
                rows = depth_rows(depth, width, height)
        points, depths = depth_supervision_in_normalized_frame(
            self.parser.transform, rows, width, height
        )
        data["points"] = torch.from_numpy(points).float()
        data["depths"] = torch.from_numpy(depths).float()
        return data

    dataset_class.__getitem__ = __getitem__


# Rendered depth below this fraction of the scene scale means the ray hit
# nothing, not that the surface is that close.
UNRENDERED_DEPTH = 1e-3


def select_seed_points(parser_class, depth_cloud=None, maximum_points=None, image_names=None):
    """Seed the Gaussians from the sparse SfM points plus, optionally, a depth cloud.

    simple_trainer's sfm init reads parser.points and parser.points_rgb.
    `depth_cloud` maps the data directory to a cloud covering what SfM never
    triangulated; it is in the COLMAP frame, so it goes through the
    normalizing transform the parser solved from the sparse points. With
    `image_names`, only the SfM points those images observe are kept. With
    `maximum_points`, the depth points are randomly thinned so the total stays
    within it.
    """
    original_init = parser_class.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        sfm = np.arange(len(self.points))
        if image_names is not None:
            sfm = block_gaussians.observed_points(self.point_indices, image_names)
        points, colours = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        path = None if depth_cloud is None else depth_cloud(self.data_dir)
        if path is not None and os.path.exists(path):
            points, colours = read_point_cloud(path)
        depth = np.arange(len(points))
        if maximum_points is not None:
            depth = block_gaussians.thinned(depth, max(maximum_points - len(sfm), 0))
        self.points = np.concatenate(
            [self.points[sfm], transform_points(self.transform, points[depth])]).astype(np.float32)
        self.points_rgb = np.concatenate([self.points_rgb[sfm], colours[depth]]).astype(np.uint8)
        self.points_err = np.concatenate([self.points_err[sfm], np.zeros(len(depth))]).astype(np.float32)
        print(f"Initializing from {len(sfm)} SfM points and {len(depth)} of "
              f"{len(points)} depth points", flush=True)

    parser_class.__init__ = __init__


def scene_depth_cloud(data_dir):
    return os.path.join(data_dir, POINT_CLOUD_NAME)


def block_depth_cloud(path, image_names, parameters):
    """A depth_cloud for select_seed_points: the block's own cloud at `path`.

    Merged on first use from the depths of the block's images alone, with the
    scene cloud's voxel, filter and masks, and rebuilt when those change.
    """
    def depth_cloud(data_dir):
        data_dir = pathlib.Path(data_dir)
        mask_dir = data_dir / "masks" if masking_enabled(parameters) else None
        depth_filter = DepthFilter(min_confidence=parameters.depth_min_confidence)
        settings = {
            "voxel_factor": parameters.depth_voxel_factor,
            "depth_filter": depth_filter._asdict(),
            "mask_dir": None if mask_dir is None else str(mask_dir),
        }
        settings_path = pathlib.Path(path).with_suffix(".json")
        if not (os.path.exists(path) and settings_path.exists()
                and json.loads(settings_path.read_text()) == settings):
            write_depth_point_cloud(data_dir, data_dir / "depths", pathlib.Path(path),
                                    parameters.depth_voxel_factor, mask_dir, depth_filter, image_names)
            settings_path.write_text(json.dumps(settings, indent=2))
        return path

    return depth_cloud


def guard_depth_loss(losses_module):
    """Supervise depth only where the render has geometry to supervise.

    The term is an L1 on inverse depth, and simple_trainer adds it for every
    sample once --depth_loss is on. A pixel no Gaussian covers yet renders a
    depth near zero, and its disparity buries every other term; an image
    generate_depth.py skipped averages over no points at all, which is NaN.
    Both reach the weights on the next step and stay there.
    """
    original_loss = losses_module.depth_l1_loss

    def depth_l1_loss(pred_depth, gt_depth, scene_scale=1.0, **kwargs):
        rendered = pred_depth > UNRENDERED_DEPTH * scene_scale
        if not rendered.any():
            return pred_depth.new_zeros(())
        return original_loss(
            pred_depth[rendered], gt_depth[rendered], scene_scale=scene_scale, **kwargs
        )

    losses_module.depth_l1_loss = depth_l1_loss


def composite_over_background(rendering, color):
    """Rasterize onto a fixed background colour rather than onto black.

    simple_trainer binds rasterization by name when it is imported, so the
    module has to be patched before runpy loads it.
    """
    channels = (color.red, color.green, color.blue)
    rasterization = rendering.rasterization
    background = None

    def rasterization_over_background(*args, **kwargs):
        # Built once: rebuilding it per call copies host to device, which
        # synchronizes the stream before every forward pass.
        nonlocal background
        viewmats = kwargs["viewmats"]
        if background is None:
            background = torch.tensor(channels, dtype=torch.float32, device=viewmats.device)
        # viewmats is [..., C, 4, 4] and backgrounds [..., C, 3], one colour
        # per camera in the batch. The viewer passes its own.
        kwargs.setdefault("backgrounds", background.expand(viewmats.shape[:-2] + (3,)))
        return rasterization(*args, **kwargs)

    rendering.rasterization = rasterization_over_background


def restrict_to_images(dataset_class, image_names):
    """Keep only a block's images in both splits.

    The split is still taken over the full model's indices, so every block
    holds out the same images.
    """
    original_init = dataset_class.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.indices = np.array([index for index in self.indices
                                 if self.parser.image_names[index] in image_names], dtype=int)

    dataset_class.__init__ = __init__


def save_scene_transform(trainer, result_dir):
    """Save the parser's COLMAP-to-normalized similarity, which the block merge reads."""
    original_create = trainer["create_splats_with_optimizers"]

    def create_splats_with_optimizers(parser, *args, **kwargs):
        np.save(os.path.join(result_dir, "scene_transform.npy"), parser.transform)
        return original_create(parser, *args, **kwargs)

    trainer["create_splats_with_optimizers"] = create_splats_with_optimizers


def take_option(name):
    """Remove `name` and its value from the command line, returning the value."""
    if name not in sys.argv:
        return None
    index = sys.argv.index(name)
    value = sys.argv[index + 1]
    del sys.argv[index:index + 2]
    return value


sys.path.insert(0, EXAMPLES_DIR)
import gsplat  # noqa: E402
import gsplat.distributed  # noqa: E402
import gsplat.losses  # noqa: E402
import gsplat.rendering  # noqa: E402
import gsplat.strategy  # noqa: E402
from datasets.colmap import Dataset, Parser  # noqa: E402
from datasets.normalize import transform_points  # noqa: E402
from gsplat_server.parameters import load_parameters, masking_enabled  # noqa: E402
from mapping import block_gaussians  # noqa: E402
from mapping.depth.depth_maps import (  # noqa: E402
    DEPTH_SUFFIX,
    DepthFilter,
    depth_rows,
    load_depth_map,
    supervised_depth,
)
from mapping.depth.point_cloud import (  # noqa: E402
    POINT_CLOUD_NAME,
    read_point_cloud,
    write_depth_point_cloud,
)
from mapping.depth_loss_schedule import schedule_depth_loss  # noqa: E402
from mapping.file_listing import files_under  # noqa: E402
from mapping.gsplat_per_image_metrics import record_per_image_metrics  # noqa: E402
from mapping.gsplat_regularization import (  # noqa: E402
    regularize_anisotropy,
    stop_regularization_after_refinement,
)
from mapping.gsplat_pruning import (  # noqa: E402
    attach_pruning, load_training_mask, validate_pruning,
)
from gsplat_server.proto import gsplat_pb2  # noqa: E402
from mapping.gsplat_world_frame import (  # noqa: E402
    capture_scene_transform,
    depth_supervision_in_normalized_frame,
    export_in_colmap_frame,
)


def depth_loss_enabled(parameters):
    """Generated depths seed the Gaussians whenever run_depth is set, but only
    supervise them with a positive weight."""
    return parameters.run_depth and parameters.depth_lambda_begin > 0


def number(value):
    """Recover the decimal the parameter file was written with.

    float32 widens to values like 0.000600000028, which would otherwise reach
    the trainer's log and saved config verbatim.
    """
    return f"{value:.7g}"


SUBCOMMANDS = {
    gsplat_pb2.STRATEGY_UNSPECIFIED: "default",
    gsplat_pb2.STRATEGY_DEFAULT: "default",
    gsplat_pb2.STRATEGY_MCMC: "mcmc",
}


def strategy_flags(parameters):
    """simple_trainer flags for the chosen strategy.

    The two strategies expose different flags: DefaultStrategy has no cap_max,
    and MCMC has none of the grow/prune/reset knobs, so passing the wrong set
    makes the trainer exit before it starts.
    """
    flags = [
        "--strategy.refine-start-iter", str(parameters.refine_start_iter),
        "--strategy.refine-stop-iter", str(parameters.refine_stop_iter),
        "--strategy.refine-every", str(parameters.refine_every),
    ]
    if parameters.strategy == gsplat_pb2.STRATEGY_MCMC:
        return flags + [
            "--strategy.cap-max", str(parameters.cap_max),
            "--strategy.min-opacity", number(parameters.min_opacity),
        ]

    flags += [
        "--strategy.grow-grad2d", number(parameters.grow_grad2d),
        "--strategy.prune-opa", number(parameters.prune_opa),
        "--strategy.grow-scale3d", number(parameters.grow_scale3d),
        "--strategy.prune-scale3d", number(parameters.prune_scale3d),
        "--strategy.prune-scale2d", number(parameters.prune_scale2d),
        "--strategy.reset-every", str(parameters.reset_every),
    ]
    if parameters.absgrad:
        flags.append("--strategy.absgrad")
    return flags


def load_job_parameters():
    try:
        parameter_index = sys.argv.index("--job_parameters")
    except ValueError:
        return None
    parameters = load_parameters(sys.argv[parameter_index + 1])
    validate_pruning(parameters)
    flags = [
        "--data_factor", str(parameters.data_factor),
        "--max_steps", str(parameters.iterations),
        "--eval_steps", str(parameters.iterations),
        "--test_every", str(parameters.test_every),
        "--save_steps", str(parameters.iterations),
        "--ply_steps", str(parameters.iterations),
        "--opacity_reg", number(parameters.opacity_reg_weight),
        "--scale_reg", number(parameters.scale_reg_weight),
        "--sh_degree", str(parameters.sh_degree),
        "--ssim_lambda", number(parameters.ssim_lambda),
        "--means_lr", number(parameters.means_lr),
        "--scales_lr", number(parameters.scales_lr),
        "--opacities_lr", number(parameters.opacities_lr),
        "--quats_lr", number(parameters.quats_lr),
        "--sh0_lr", number(parameters.sh0_lr),
        "--shN_lr", number(parameters.shN_lr),
        "--pose_opt" if parameters.pose_opt else "--no-pose_opt",
        "--pose_opt_lr", number(parameters.pose_opt_lr),
    ]
    if depth_loss_enabled(parameters):
        # A decaying weight is applied by schedule_depth_loss instead.
        weight = 1.0 if parameters.depth_lambda_final > 0 else parameters.depth_lambda_begin
        flags += ["--depth_loss", "--depth_lambda", number(weight)]
    if parameters.packed:
        flags.append("--packed")
    flags += strategy_flags(parameters)
    sys.argv = sys.argv[:parameter_index] + sys.argv[parameter_index + 2:]
    # argv[1] is the strategy subcommand, which the parameters decide.
    sys.argv[1] = SUBCOMMANDS[parameters.strategy]
    sys.argv[2:2] = flags
    return parameters


original_cli = gsplat.distributed.cli


block = None


def cli_with_configuration(function, configuration, verbose=False):
    print("Training configuration:", flush=True)
    pprint.pprint(vars(configuration), sort_dicts=False, width=100)
    sys.stdout.flush()
    if parameters is not None and parameters.mcmc_prune_steps:
        attach_pruning(function.__globals__, parameters)
    # simple_trainer's functions and classes are only reachable once
    # runpy has defined them, through the globals of its main.
    record_per_image_metrics(function.__globals__["Runner"])
    if block is not None:
        save_scene_transform(function.__globals__, configuration.result_dir)
    return original_cli(function, configuration, verbose=verbose)


gsplat.distributed.cli = cli_with_configuration
# --block <manifest.json>:<name> trains one block of block_partition.py's manifest.
block_option = take_option("--block")
parameters = load_job_parameters()
if block_option is not None:
    assert parameters is not None and parameters.strategy == gsplat_pb2.STRATEGY_MCMC, \
        "block training needs STRATEGY_MCMC"
    manifest_path, block_name = block_option.rsplit(":", 1)
    block, _, _, _ = block_gaussians.load_block(manifest_path, block_name)
    restrict_to_images(Dataset, set(block["training_images"]))
    block_cloud_path = os.path.join(os.path.dirname(manifest_path), f"{block_name}_{POINT_CLOUD_NAME}")
strategy_classes = [gsplat.strategy.DefaultStrategy, gsplat.strategy.MCMCStrategy]
if parameters is not None and parameters.stop_regularization_after_refinement:
    stop_regularization_after_refinement(gsplat.losses, strategy_classes, parameters.refine_stop_iter)
if parameters is not None and parameters.anisotropy_reg_weight > 0:
    regularize_anisotropy(
        strategy_classes, parameters.anisotropy_reg_weight, parameters.max_scale_ratio)
if parameters is not None and parameters.HasField("background_color"):
    composite_over_background(gsplat.rendering, parameters.background_color)
downsample_images(Parser)
if parameters is None or masking_enabled(parameters):
    attach_masks(Dataset)
# A --ckpt run only evaluates: the checkpoint replaces the seed, and there is no loss.
training = parameters is not None and "--ckpt" not in sys.argv
if training and depth_loss_enabled(parameters):
    attach_depths(Dataset, DepthFilter(min_confidence=parameters.depth_min_confidence))
    guard_depth_loss(gsplat.losses)
    if parameters.depth_lambda_final > 0:
        schedule_depth_loss(
            gsplat.losses, [gsplat.strategy.DefaultStrategy, gsplat.strategy.MCMCStrategy],
            parameters.depth_lambda_begin, parameters.depth_lambda_final, parameters.refine_stop_iter)
if training and (parameters.run_depth or block is not None):
    # MCMC never grows past cap_max, so leave it room to relocate and add.
    maximum_points = (
        int(0.8 * parameters.cap_max) if parameters.strategy == gsplat_pb2.STRATEGY_MCMC else None
    )
    image_names = None if block is None else set(block["training_images"])
    depth_cloud = None
    if parameters.run_depth:
        depth_cloud = (scene_depth_cloud if block is None
                       else block_depth_cloud(block_cloud_path, image_names, parameters))
    select_seed_points(Parser, depth_cloud, maximum_points, image_names)
capture_scene_transform(Parser)
export_in_colmap_frame(gsplat)
runpy.run_path(os.path.join(EXAMPLES_DIR, "simple_trainer.py"), run_name="__main__")
