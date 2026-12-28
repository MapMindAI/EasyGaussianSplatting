#!/usr/bin/env python3
"""Run gsplat's simple_trainer with the per-image masks segment_people.py writes.

gsplat's COLMAP dataset only carries one mask per camera (the undistortion
ROI), so per-image masks are attached here instead: its __getitem__ is wrapped
to load each image's mask from the segmentation records under
"<data_dir>/records" (mapping/image_records.py), as the depths come from its
depth records. Images listed in "<data_dir>/excluded_images.txt"
(mapping/image_selection.py) are left out of both splits. Images come from the
image records under --image_records (default "<data_dir>/records") when it
holds any, else from "<data_dir>/images". Takes simple_trainer's own arguments, plus
--job_parameters, --image_records, --skip_render_images, and --cache_images_gpu.
"""
import concurrent.futures
import functools
import io
import os
import pathlib
import runpy
import sys
import types

# Running this file puts mapping/ on sys.path, where mapping/triton/ shadows the
# triton package torch probes for on import.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [path for path in sys.path if os.path.abspath(path or ".") != SCRIPT_DIR]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import tqdm  # noqa: E402
from PIL import Image  # noqa: E402


def cache_with_images(dataset_class, attribute, load):
    """Under --cache_images, also keep `load(dataset, item)` of every item in
    host memory, filled before the loader's workers fork so they share it."""
    original_preload = dataset_class.preload_images

    def preload_images(self, *args, **kwargs):
        original_preload(self, *args, **kwargs)
        setattr(self, attribute, list(map_with_progress(
            functools.partial(load, self), range(len(self)),
            f"Caching {attribute.replace('_', ' ')}", num_threads=16)))

    setattr(dataset_class, attribute, None)
    dataset_class.preload_images = preload_images


def attach_masks(dataset_class):
    original_getitem = dataset_class.__getitem__

    def training_mask(self, item, height, width):
        image_name = self.parser.image_names[self.indices[item]]
        return load_training_mask(self.parser.segmentations, image_name, (width, height))

    def packed_training_mask(self, item):
        # Bit-packed: a bool per pixel would rival the image cache itself.
        mask = training_mask(self, item, *self.images[item].shape[:2])
        return None if mask is None else np.packbits(mask)

    def __getitem__(self, item):
        data = original_getitem(self, item)
        height, width = data["image"].shape[:2]
        if self.training_masks is None:
            mask = training_mask(self, item, height, width)
        elif self.training_masks[item] is None:
            mask = None
        else:
            bits = np.unpackbits(self.training_masks[item], count=height * width)
            mask = bits.reshape(height, width).view(bool)
        if mask is not None:
            assert self.patch_size is None, "masks are not cropped along with patches"
            data["mask"] = torch.from_numpy(mask)
        return data

    dataset_class.__getitem__ = __getitem__
    cache_with_images(dataset_class, "training_masks", packed_training_mask)


def encoded_image(dataset, item):
    """JPEG bytes of one item's image as a CPU uint8 tensor.

    An undistorted JPEG at full size keeps its file's or record's bytes; any other image is decoded,
    undistorted, and re-encoded.
    """
    import torchvision

    index = dataset.indices[item]
    parser = dataset.parser
    path = parser.image_paths[index]
    distorted = len(parser.params_dict[parser.camera_ids[index]]) > 0
    if not distorted and parser.image_records is not None and parser.factor == 1:
        jpeg = parser.image_records.read(parser.image_names[index]).jpeg
        return torch.frombuffer(bytearray(jpeg), dtype=torch.uint8)
    if not distorted and parser.image_records is None and path.lower().endswith((".jpg", ".jpeg")):
        return torchvision.io.read_file(path)
    image = torch.from_numpy(dataset._load_image(item))
    return torchvision.io.encode_jpeg(image.permute(2, 0, 1).contiguous(), quality=95)


def collate_without_images(batch):
    for data in batch:
        del data["image"]
    return torch.utils.data.default_collate(batch)


class DecodingLoader(torch.utils.data.DataLoader):
    """A DataLoader that, over a dataset with `encoded_images`, decodes each
    batch's images on the GPU instead of collating them in the workers."""

    def __init__(self, dataset, *args, **kwargs):
        self.decodes_images = getattr(dataset, "encoded_images", None) is not None
        if self.decodes_images:
            kwargs["collate_fn"] = collate_without_images
        super().__init__(dataset, *args, **kwargs)

    def __iter__(self):
        batches = super().__iter__()
        return (self.decode(data) for data in batches) if self.decodes_images else batches

    def decode(self, data):
        import torchvision

        items = data["image_id"].tolist()
        images = torchvision.io.decode_jpeg(
            [self.dataset.encoded_images[item] for item in items],
            mode=torchvision.io.ImageReadMode.RGB, device="cuda")
        data["image"] = torch.stack(images).permute(0, 2, 3, 1)
        if self.dataset.depth_maps_on_gpu is not None:
            height, width = data["image"].shape[1:3]
            points, depths = zip(*(self.dataset.depth_supervision_on_gpu(item, width, height)
                                   for item in items))
            data["points"], data["depths"] = torch.stack(points), torch.stack(depths)
        return data


def cache_encoded_images(dataset_class):
    """Under --cache_images_gpu, keep every training image JPEG-encoded in host
    memory and decode each batch with nvJPEG on the GPU.

    `images` holds zero-stride placeholders, so the mask and depth wrappers
    still read each image's size. Applied before them, so their caches see the
    placeholders.
    """
    def preload_images(self, *args, **kwargs):
        assert self.patch_size is None, "images are decoded whole, after the crop would apply"
        self.encoded_images = []
        cached_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(16) as pool, tqdm.tqdm(
                total=len(self), desc="Caching encoded images", unit="image") as progress:
            for data in pool.map(functools.partial(encoded_image, self), range(len(self))):
                self.encoded_images.append(data)
                cached_bytes += data.numel()
                progress.update()
                if len(self.encoded_images) % 200 == 0 or len(self.encoded_images) == len(self):
                    free_bytes, _ = torch.cuda.mem_get_info()
                    progress.set_postfix(cache=f"{cached_bytes / 2**30:.2f} GiB",
                                         gpu_free=f"{free_bytes / 2**30:.1f} GiB")
        sizes = (self.parser.imsize_dict[self.parser.camera_ids[index]] for index in self.indices)
        self.images = [torch.zeros((), dtype=torch.uint8).expand(height, width, 3)
                       for width, height in sizes]

    dataset_class.encoded_images = None
    dataset_class.depth_maps_on_gpu = None
    dataset_class.preload_images = preload_images
    # simple_trainer builds its trainloader here; any loader over an uncached dataset is unchanged.
    torch.utils.data.DataLoader = DecodingLoader


def downscaled(image, factor):
    """`image` as RGB, downscaled by `factor`.

    `draft` lets libjpeg decode straight at 1/2, 1/4, or 1/8 scale, which is
    most of the cost of decoding full size and filtering down.
    """
    size = (round(image.width / factor), round(image.height / factor))
    image.draft("RGB", size)
    image = image.convert("RGB")
    return image if image.size == size else image.resize(size, Image.BICUBIC)


def resize_image(source_path, resized_path, factor):
    """Write one image downscaled by `factor` as PNG, as gsplat's Parser expects."""
    with Image.open(source_path) as image:
        image = downscaled(image, factor)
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


def with_imageio(module_globals, **replacements):
    """Swap a module's `imageio` for a copy with some functions replaced."""
    module_globals["imageio"] = types.SimpleNamespace(**{**vars(module_globals["imageio"]), **replacements})


def read_images_as_rgb(colmap_module):
    """Give gsplat's COLMAP loader every image as three channels.

    It keeps `[..., :3]` of each image it reads, which crops a grayscale
    image's width to 3 pixels instead of selecting channels.
    """
    with_imageio(vars(colmap_module), imread=functools.partial(colmap_module.imageio.imread, pilmode="RGB"))


def read_image_records(colmap_module, data_dir, records, factor):
    """Point gsplat's COLMAP loader at `records` in place of an image folder.

    The Parser checks, lists, and resizes "<data_dir>/images*" folders, then
    reads every image and its EXIF exposure by its path there; each such path is
    answered with the record of the image name it ends in, the image downscaled
    by `factor` as it is read.
    """
    module = vars(colmap_module)
    names = records.names()
    image_folder = os.path.join(data_dir, "images")
    module["_get_rel_paths"] = lambda directory: names
    module["_resize_image_folder"] = lambda image_dir, resized_dir, factor: resized_dir
    module["os"] = types.SimpleNamespace(**{**vars(os), "path": types.SimpleNamespace(**{
        **vars(os.path),
        "exists": lambda path: path.startswith(image_folder) or os.path.exists(path),
    })})

    def jpeg(path):
        # The path's first part under data_dir is the images* folder.
        return records.read("/".join(pathlib.PurePath(os.path.relpath(path, data_dir)).parts[1:])).jpeg

    def imread(path, **kwargs):
        with Image.open(io.BytesIO(jpeg(path))) as image:
            return np.array(downscaled(image, factor))

    with_imageio(module, imread=imread)
    exif_module = module["compute_exposure_from_exif"].__globals__
    piexif = exif_module["piexif"]
    exif_module["piexif"] = types.SimpleNamespace(**{**vars(piexif), "load": lambda path: piexif.load(jpeg(path))})


def open_records(parser_class, colmap_module, records_path):
    """Give the Parser the segmentation and depth records under
    "<data_dir>/records", and read the images from the records at
    `records_path`, else "<data_dir>/records", when it holds any; otherwise
    write the images_<factor>/ folder gsplat's Parser requires but never creates.

    That folder is staged under another name because the Parser takes any
    images_<factor>/ as complete; resize_images skips files already written,
    so an interrupted resize resumes rather than training on part of the images.
    """
    original_init = parser_class.__init__
    parser_class.image_records = None

    def __init__(self, data_dir, factor=1, **kwargs):
        workspace_records = os.path.join(data_dir, RECORDS_DIRECTORY)
        self.segmentations = segmentation_records(workspace_records)
        self.depths = depth_records(workspace_records)
        records_directory = records_path or workspace_records
        resized_dir = os.path.join(data_dir, f"images_{factor}")
        if os.path.isdir(os.path.join(records_directory, IMAGES)):
            print(f"Reading the images from {records_directory}")
            self.image_records = image_records(records_directory)
            read_image_records(colmap_module, data_dir, self.image_records, factor)
        elif factor > 1 and not os.path.isdir(resized_dir):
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
    SfM never triangulated. Each depth holds the depth model's full output at its
    own resolution in the COLMAP frame (mapping/depth/depth_maps.py); it is
    filtered by `depth_filter` and the image's training mask, each
    kept map pixel placed at its centre in the image as loaded, and put into
    the parser's normalized world. The scale comes off the parser rather than a module global so it
    survives a dataloader worker that re-imports instead of forking.
    """
    original_getitem = dataset_class.__getitem__

    def filtered_depth(self, item, data):
        image_name = self.parser.image_names[self.indices[item]]
        if image_name not in self.parser.depths:
            return None
        depth_map = depth_map_from_message(self.parser.depths.read(image_name))
        if depth_map is None:
            return None
        mask = data["mask"].numpy() if "mask" in data else None
        # The records store float16, so this keeps every value exactly.
        return supervised_depth(depth_map, mask, depth_filter).astype(np.float16)

    def __getitem__(self, item):
        self.load_depths = False
        data = original_getitem(self, item)
        if self.depth_maps_on_gpu is not None:
            return data
        assert self.patch_size is None, "depths are not cropped along with patches"
        height, width = data["image"].shape[:2]
        depth = (self.filtered_depths[item] if self.filtered_depths is not None
                 else filtered_depth(self, item, data))
        rows = np.zeros((0, 3), dtype=np.float32) if depth is None else depth_rows(depth, width, height)
        points, depths = depth_supervision_in_normalized_frame(
            self.parser.transform, rows, width, height
        )
        data["points"] = torch.from_numpy(points).float()
        data["depths"] = torch.from_numpy(depths).float()
        return data

    def load_filtered_depth(self, item):
        self.load_depths = False
        return filtered_depth(self, item, original_getitem(self, item))

    def depth_supervision_on_gpu(self, item, width, height):
        """depth_rows and depth_supervision_in_normalized_frame on the GPU."""
        depth = self.depth_maps_on_gpu[item]
        if depth is None:
            return torch.zeros((0, 2), device="cuda"), torch.zeros(0, device="cuda")
        map_height, map_width = depth.shape
        lines, columns = torch.nonzero(depth > 0, as_tuple=True)
        x = ((columns + 0.5) * (width / map_width) - 0.5).clamp(0, width - 1)
        y = ((lines + 0.5) * (height / map_height) - 0.5).clamp(0, height - 1)
        depths = depth[lines, columns].float() * float(similarity_scale(self.parser.transform))
        return torch.stack([x, y], dim=-1), depths

    dataset_class.__getitem__ = __getitem__
    dataset_class.depth_supervision_on_gpu = depth_supervision_on_gpu
    cache_with_images(dataset_class, "filtered_depths", load_filtered_depth)
    original_preload = dataset_class.preload_images

    def preload_images(self, *args, **kwargs):
        original_preload(self, *args, **kwargs)
        # Under --cache_images_gpu, DecodingLoader then builds the supervision.
        if getattr(self, "encoded_images", None) is not None:
            self.depth_maps_on_gpu = [None if depth is None else torch.from_numpy(depth).cuda()
                                      for depth in self.filtered_depths]
            self.filtered_depths = None

    dataset_class.depth_maps_on_gpu = None
    dataset_class.preload_images = preload_images


# Rendered depth below this fraction of the scene scale means the ray hit
# nothing, not that the surface is that close.
UNRENDERED_DEPTH = 1e-3


def initialize_from_depth_points(parser_class, maximum_points=None):
    """Seed the Gaussians from the sparse SfM points plus the merged depth cloud.

    simple_trainer's sfm init reads parser.points and parser.points_rgb.
    depth_points.ply covers what SfM never triangulated; it is in the COLMAP
    frame, so it goes through the normalizing transform the parser solved from
    the sparse points. With `maximum_points` set, the depth points are randomly
    thinned so the total stays within it.
    """
    original_init = parser_class.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        path = os.path.join(self.data_dir, POINT_CLOUD_NAME)
        if not os.path.exists(path):
            return
        points, colours = read_point_cloud(path)
        if maximum_points is not None:
            depth_budget = max(maximum_points - len(self.points), 0)
            if len(points) > depth_budget:
                print(f"Randomly keeping {depth_budget} of {len(points)} depth points")
                kept = np.random.default_rng(0).choice(len(points), depth_budget, replace=False)
                points, colours = points[kept], colours[kept]
        sfm_count = len(self.points)
        self.points = np.concatenate(
            [self.points, transform_points(self.transform, points)]).astype(np.float32)
        self.points_rgb = np.concatenate([self.points_rgb, colours]).astype(np.uint8)
        self.points_err = np.concatenate(
            [self.points_err, np.zeros(len(points))]).astype(np.float32)
        print(f"Initializing from {sfm_count} SfM points and {len(points)} depth points in {path}")

    parser_class.__init__ = __init__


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


def save_scene_transform(trainer, result_dir):
    """Save the parser's COLMAP-to-normalized similarity, which the block merge reads."""
    original_create = trainer["create_splats_with_optimizers"]

    def create_splats_with_optimizers(parser, *args, **kwargs):
        np.save(os.path.join(result_dir, "scene_transform.npy"), parser.transform)
        return original_create(parser, *args, **kwargs)

    trainer["create_splats_with_optimizers"] = create_splats_with_optimizers


from mapping.backend.world_frame import GSPLAT_EXAMPLES_DIR  # noqa: E402

sys.path.insert(0, GSPLAT_EXAMPLES_DIR)
import gsplat  # noqa: E402
import gsplat.distributed  # noqa: E402
import gsplat.losses  # noqa: E402
import gsplat.rendering  # noqa: E402
import gsplat.strategy  # noqa: E402
import datasets.colmap  # noqa: E402
from datasets.colmap import Dataset, Parser  # noqa: E402
from datasets.normalize import transform_points  # noqa: E402
from common.parameters import load_parameters, masking_enabled  # noqa: E402
from mapping.depth.depth_maps import (  # noqa: E402
    DepthFilter,
    depth_map_from_message,
    depth_rows,
    supervised_depth,
)
from mapping.depth.point_cloud import POINT_CLOUD_NAME, read_point_cloud  # noqa: E402
from mapping.backend.depth_loss_schedule import schedule_depth_loss  # noqa: E402
from common.progress import map_with_progress  # noqa: E402
from mapping.image_records import (  # noqa: E402
    IMAGES,
    RECORDS_DIRECTORY,
    depth_records,
    image_records,
    segmentation_records,
)
from mapping.image_selection import EXCLUDED_IMAGES_NAME, exclude_images  # noqa: E402
from mapping.backend.mask_gaussian import enable_mask_gaussian  # noqa: E402
from mapping.backend.per_image_metrics import record_per_image_metrics  # noqa: E402
from mapping.backend.regularization import (  # noqa: E402
    regularize_anisotropy,
    stop_regularization_after_refinement,
)
from mapping.backend.pruning import (  # noqa: E402
    attach_pruning, load_training_mask, pruning_steps, validate_pruning,
)
from mapping.backend.detail_split import validate_detail_split  # noqa: E402
from common.proto import gsplat_pb2  # noqa: E402
from mapping.backend.world_frame import (  # noqa: E402
    capture_scene_transform,
    depth_supervision_in_normalized_frame,
    export_in_colmap_frame,
    similarity_scale,
)


def depth_loss_enabled(parameters):
    """Generated depths seed the Gaussians whenever run_depth is set, but only
    supervise them with a positive weight."""
    return parameters.run_depth and parameters.depth_lambda_begin > 0


def number(value):
    """Recover the decimal the parameter file was written with.

    float32 widens to values like 0.000600000028, which would otherwise reach
    the trainer's saved config verbatim.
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
    validate_detail_split(parameters)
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


def skip_render_images(trainer_globals):
    """Drop eval's side-by-side render PNGs, seconds each at full resolution; the metrics stay."""
    with_imageio(trainer_globals, imwrite=lambda *arguments, **keywords: None)


original_cli = gsplat.distributed.cli


def cli_with_configuration(function, configuration, verbose=False):
    if parameters is not None and pruning_steps(parameters):
        attach_pruning(function.__globals__, parameters)
    if training and parameters.mcmc_detail_split_enabled:
        from mapping.backend.detail_split_strategy import attach_detail_split
        attach_detail_split(function.__globals__, configuration, parameters)
    # simple_trainer's functions and classes are only reachable once
    # runpy has defined them, through the globals of its main.
    record_per_image_metrics(function.__globals__["Runner"])
    # A --ckpt evaluation needs the masks too: it renders only the kept Gaussians.
    if parameters is not None and parameters.mask_gaussians:
        if parameters.strategy == gsplat_pb2.STRATEGY_MCMC:
            print("mask_gaussians is ignored under STRATEGY_MCMC", flush=True)
        else:
            enable_mask_gaussian(function.__globals__, gsplat.strategy.DefaultStrategy, parameters.mask_lambda)
    excluded_images_path = os.path.join(configuration.data_dir, EXCLUDED_IMAGES_NAME)
    if os.path.exists(excluded_images_path):
        exclude_images(Dataset, excluded_images_path)
    save_scene_transform(function.__globals__, configuration.result_dir)
    if render_images_skipped:
        skip_render_images(function.__globals__)
    return original_cli(function, configuration, verbose=verbose)


gsplat.distributed.cli = cli_with_configuration
render_images_skipped = "--skip_render_images" in sys.argv
if render_images_skipped:
    sys.argv.remove("--skip_render_images")
image_records_path = None
if "--image_records" in sys.argv:
    flag_index = sys.argv.index("--image_records")
    image_records_path = sys.argv[flag_index + 1]
    del sys.argv[flag_index:flag_index + 2]
if "--cache_images_gpu" in sys.argv:
    # simple_trainer preloads under --cache_images; cache_encoded_images decides what.
    sys.argv.remove("--cache_images_gpu")
    if "--cache_images" not in sys.argv:
        sys.argv.append("--cache_images")
    cache_encoded_images(Dataset)
parameters = load_job_parameters()
strategy_classes = [gsplat.strategy.DefaultStrategy, gsplat.strategy.MCMCStrategy]
if parameters is not None and parameters.stop_regularization_after_refinement:
    stop_regularization_after_refinement(gsplat.losses, strategy_classes, parameters.refine_stop_iter)
if parameters is not None and parameters.anisotropy_reg_weight > 0:
    regularize_anisotropy(
        strategy_classes, parameters.anisotropy_reg_weight, parameters.max_scale_ratio)
if parameters is not None and parameters.HasField("background_color"):
    composite_over_background(gsplat.rendering, parameters.background_color)
read_images_as_rgb(datasets.colmap)
open_records(Parser, datasets.colmap, image_records_path)
if parameters is None or masking_enabled(parameters):
    attach_masks(Dataset)
# A --ckpt run only evaluates: the checkpoint replaces the seed, and there is no loss.
training = parameters is not None and "--ckpt" not in sys.argv
if training and depth_loss_enabled(parameters):
    # After attach_masks, so caching the depths reads the cached masks.
    attach_depths(Dataset, DepthFilter(min_confidence=parameters.depth_min_confidence))
    guard_depth_loss(gsplat.losses)
    if parameters.depth_lambda_final > 0:
        schedule_depth_loss(
            gsplat.losses, [gsplat.strategy.DefaultStrategy, gsplat.strategy.MCMCStrategy],
            parameters.depth_lambda_begin, parameters.depth_lambda_final, parameters.refine_stop_iter)
if training and parameters.run_depth:
    # MCMC never grows past cap_max, so leave it room to relocate and add.
    maximum_points = (
        int(0.8 * parameters.cap_max) if parameters.strategy == gsplat_pb2.STRATEGY_MCMC else None
    )
    initialize_from_depth_points(Parser, maximum_points)
capture_scene_transform(Parser)
export_in_colmap_frame(gsplat)
runpy.run_path(os.path.join(GSPLAT_EXAMPLES_DIR, "simple_trainer.py"), run_name="__main__")
