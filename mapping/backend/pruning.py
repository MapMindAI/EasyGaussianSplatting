"""Scheduled significance pruning during single-GPU MCMC training."""

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from gsplat_server.parameters import masking_enabled
from gsplat_server.proto import gsplat_pb2

MAXIMUM_REGION_HITS = 1_000_000


def pruning_steps(parameters):
    if parameters.mcmc_prune_every <= 0:
        return range(0)
    return range(parameters.mcmc_prune_start_iter, parameters.mcmc_prune_stop_iter + 1,
                 parameters.mcmc_prune_every)


def validate_pruning(parameters):
    if parameters.mcmc_prune_every < 0:
        raise ValueError("mcmc_prune_every must be nonnegative")
    if not parameters.mcmc_prune_every:
        return
    if parameters.strategy != gsplat_pb2.STRATEGY_MCMC:
        raise ValueError("significance pruning requires STRATEGY_MCMC")
    if not 0 < parameters.mcmc_prune_start_iter <= parameters.mcmc_prune_stop_iter < parameters.iterations:
        raise ValueError("pruning needs 0 < mcmc_prune_start_iter <= mcmc_prune_stop_iter < iterations")
    if not 0 < parameters.mcmc_prune_keep_fraction < 1:
        raise ValueError("mcmc_prune_keep_fraction must be between 0 and 1")
    if parameters.mcmc_prune_scoring_views < 1 or parameters.mcmc_prune_resolution < 1:
        raise ValueError("pruning scoring views and resolution must be positive")


def removal_mask(scores, keep_fraction):
    scores = np.asarray(scores)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("pruning requires finite, nonnegative scores for a nonempty model")
    if not (scores > 0).any():
        raise ValueError("all pruning scores are zero; check scoring cameras and model visibility")
    retained = max(1, round(len(scores) * keep_fraction))
    mask = np.ones(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:retained]] = False
    return mask


def validate_pruning_configuration(configuration, world_size, feature="significance pruning"):
    """What contributors() supports: one GPU, full images, standard pinhole rasterization."""
    if world_size != 1 or configuration.patch_size is not None:
        raise ValueError(f"{feature} requires one GPU and full training images")
    if configuration.with_eval3d or configuration.with_ut or configuration.camera_model != "pinhole":
        raise ValueError(f"{feature} currently requires standard pinhole rasterization")


def load_training_mask(data_directory, image_name, size):
    try:
        image = Image.open(Path(data_directory) / "masks" / f"{image_name}.png")
    except FileNotFoundError:
        return None
    with image:
        mask = np.asarray(image.resize(size, Image.Resampling.NEAREST)) > 127
    # Empty per-image masks would make the training loss NaN.
    return mask if mask.any() else None


def projection_rasterizer(splats, configuration):
    """`rasterize(view_matrix, intrinsics, width, height, colors=None)` -> (image, metadata)
    with training's projection settings; without colors only the metadata is meaningful."""
    import torch
    from gsplat.rendering import rasterization

    # Built on the first call: callers that never subdivide never pay for them.
    inputs = {}

    def rasterize(view_matrix, intrinsics, width, height, colors=None):
        if not inputs:
            with torch.no_grad():
                inputs["opacity"] = splats["opacities"].sigmoid().flatten()
                inputs["scales"] = splats["scales"].exp()
                inputs["zeros"] = torch.zeros(len(inputs["opacity"]), 3, device=inputs["opacity"].device)
        image, _, metadata = rasterization(
            means=splats["means"], quats=splats["quats"], scales=inputs["scales"],
            opacities=inputs["opacity"], colors=inputs["zeros"] if colors is None else colors,
            render_mode="RGB",
            viewmats=view_matrix, Ks=intrinsics,
            width=width, height=height, packed=configuration.packed,
            near_plane=configuration.near_plane, far_plane=configuration.far_plane,
            camera_model=configuration.camera_model,
            rasterize_mode="antialiased" if configuration.antialiased else "classic",
            # Explicit, so composite_over_background leaves diagnostic renders on black.
            backgrounds=None,
        )
        return image, metadata

    return rasterize


def contributors(rasterize, view_matrix, intrinsics, width, height, metadata=None, maximum_hits=None,
                 blend_weights=False):
    """Yield (gaussian_ids, pixel_ids) for every pixel's contributing Gaussians, with each
    hit's alpha-compositing weight T·α appended when `blend_weights`.

    Pixel IDs index the flattened image. A region with more than
    `maximum_hits` hits is re-rasterized as four quadrants, so each yielded
    tuple stays bounded and holds every contributor of the pixels it covers.
    `metadata`, when given, is the image's projection.
    """
    return _region_contributors(rasterize, view_matrix, intrinsics, width, height, metadata,
                                maximum_hits or MAXIMUM_REGION_HITS, 0, 0, width, blend_weights)


def compositing_weights(gaussian_ids, pixel_ids, width, means2d, conics, opacities):
    """T·α of each hit, as gsplat's rasterizer composites it.

    Hits must be grouped by pixel and ordered front to back within each, as
    rasterize_to_indices_in_range returns them; ids index the projection's arrays.
    """
    import torch

    if len(pixel_ids) > 1 and not bool((pixel_ids[1:] >= pixel_ids[:-1]).all()):
        raise ValueError("contributors are not grouped by pixel")
    # gsplat's eval_gaussian_weight at the pixel centre; MAX_ALPHA is 0.99.
    delta_x = means2d[gaussian_ids, 0] - ((pixel_ids % width).float() + 0.5)
    delta_y = means2d[gaussian_ids, 1] - (torch.div(pixel_ids, width, rounding_mode="floor").float() + 0.5)
    conic = conics[gaussian_ids]
    sigma = 0.5 * (conic[:, 0] * delta_x ** 2 + conic[:, 2] * delta_y ** 2) + conic[:, 1] * delta_x * delta_y
    del delta_x, delta_y, conic
    alpha = (opacities[gaussian_ids] * torch.exp(-sigma)).clamp_(max=0.99)
    del sigma
    # Per-pixel exclusive cumulative product of (1 - α), in float64 so long sums stay exact.
    log_transmittance = torch.log1p(-alpha.double())
    before = log_transmittance.cumsum(0).sub_(log_transmittance)
    del log_transmittance
    starts = torch.ones(len(pixel_ids), dtype=torch.bool, device=pixel_ids.device)
    starts[1:] = pixel_ids[1:] != pixel_ids[:-1]
    first = torch.where(starts, torch.arange(len(pixel_ids), device=pixel_ids.device), 0).cummax(0).values
    return before.sub_(before[first]).exp_().float().mul_(alpha)


def _region_contributors(rasterize, view_matrix, intrinsics, width, height, metadata,
                         maximum_hits, left, top, full_width, blend_weights):
    import torch
    from gsplat.cuda._wrapper import (
        rasterize_num_contributing_gaussians,
        rasterize_to_indices_in_range,
    )

    if metadata is None:
        _, metadata = rasterize(view_matrix, intrinsics, width, height)
    counts, alphas = rasterize_num_contributing_gaussians(
        metadata["means2d"], metadata["conics"], metadata["opacities"],
        metadata["isect_offsets"], metadata["flatten_ids"],
        width, height, metadata["tile_size"],
    )
    if counts.sum().item() > maximum_hits:
        if width == 1 and height == 1:
            raise ValueError("too many contributors at one scoring pixel; reduce the Gaussian budget")
        del metadata, counts, alphas
        for region_top, bottom in ((0, height // 2), (height // 2, height)):
            for region_left, right in ((0, width // 2), (width // 2, width)):
                if bottom == region_top or right == region_left:
                    continue
                cropped = intrinsics.clone()
                cropped[:, 0, 2] -= region_left
                cropped[:, 1, 2] -= region_top
                yield from _region_contributors(rasterize, view_matrix, cropped, right - region_left,
                                                bottom - region_top, None, maximum_hits,
                                                left + region_left, top + region_top, full_width,
                                                blend_weights)
        return
    # With one camera, packed projected IDs form a dense one-camera array.
    gaussian_ids, pixel_ids, _ = rasterize_to_indices_in_range(
        0, 2**30, torch.ones_like(alphas),
        metadata["means2d"].reshape(1, -1, 2),
        metadata["conics"].reshape(1, -1, 3),
        metadata["opacities"].reshape(1, -1),
        width, height, metadata["tile_size"],
        metadata["isect_offsets"], metadata["flatten_ids"],
    )
    pixel_ids = pixel_ids.long()
    weights = compositing_weights(
        gaussian_ids.long(), pixel_ids, width, metadata["means2d"].reshape(-1, 2),
        metadata["conics"].reshape(-1, 3), metadata["opacities"].reshape(-1),
    ) if blend_weights else None
    if metadata.get("gaussian_ids") is not None:
        gaussian_ids = metadata["gaussian_ids"][gaussian_ids]
    if (left, top, full_width) != (0, 0, width):
        pixel_ids = (pixel_ids // width + top) * full_width + pixel_ids % width + left
    yield (gaussian_ids.long(), pixel_ids) + ((weights,) if blend_weights else ())


def score_gaussians(runner, parameters):
    import torch

    splats, configuration = runner.splats, runner.cfg
    device = splats["means"].device
    count = len(splats["means"])
    hits = torch.zeros(count, dtype=torch.int64, device=device)
    with torch.no_grad():
        opacity = splats["opacities"].sigmoid().flatten()
    rasterize = projection_rasterizer(splats, configuration)

    dataset = runner.trainset
    use_masks = masking_enabled(parameters)
    parser = dataset.parser
    selected = np.linspace(0, len(dataset) - 1,
                           min(parameters.mcmc_prune_scoring_views, len(dataset)), dtype=int)
    with torch.no_grad():
        for index in selected:
            image_index = dataset.indices[index]
            camera_id = parser.camera_ids[image_index]
            width, height = parser.imsize_dict[camera_id]
            factor = min(1.0, parameters.mcmc_prune_resolution / max(width, height))
            resized_width, resized_height = max(1, round(width * factor)), max(1, round(height * factor))
            intrinsics = torch.tensor(parser.Ks_dict[camera_id], dtype=torch.float32, device=device)[None]
            intrinsics[:, 0] *= resized_width / width
            intrinsics[:, 1] *= resized_height / height
            view = torch.tensor(parser.camtoworlds[image_index], dtype=torch.float32, device=device)[None]
            if configuration.pose_opt:
                view = runner.pose_adjust(view, torch.tensor([int(index)], device=device))
            mask = load_training_mask(parser.data_dir, parser.image_names[image_index],
                                      (resized_width, resized_height)) if use_masks else None
            if mask is not None:
                mask = torch.from_numpy(mask).to(device)
            elif parser.mask_dict[camera_id] is not None:
                mask = torch.nn.functional.interpolate(
                    torch.as_tensor(parser.mask_dict[camera_id], device=device).float()[None, None],
                    size=(resized_height, resized_width), mode="nearest",
                )[0, 0].bool()
            for gaussian_ids, pixel_ids in contributors(rasterize, torch.linalg.inv(view), intrinsics,
                                                        resized_width, resized_height):
                if mask is not None:
                    gaussian_ids = gaussian_ids[mask.reshape(-1)[pixel_ids]]
                hits.add_(torch.bincount(gaussian_ids, minlength=count))
        # The volume reference is common to every score and cannot change ranking.
        log_volume = splats["scales"].sum(dim=-1)
        volume_weight = torch.exp(0.1 * (log_volume - log_volume.max()))
        return (hits * opacity * volume_weight).cpu().numpy()


def attach_pruning(trainer, parameters):
    import torch
    from gsplat.strategy.ops import remove

    runner_class = trainer["Runner"]
    original_init = runner_class.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        configuration = self.cfg
        validate_pruning_configuration(configuration, self.world_size)
        scoring_views = min(parameters.mcmc_prune_scoring_views, len(self.trainset))
        original_step = configuration.strategy.step_post_backward
        steps = pruning_steps(parameters)

        def step_post_backward(params, optimizers, state, step, info, lr, scene=None):
            original_step(params=params, optimizers=optimizers, state=state, step=step,
                          info=info, lr=lr, scene=scene)
            if step + 1 not in steps:
                return
            print(f"Significance pruning at iteration {step + 1}: scoring {len(params['means'])} Gaussians "
                  f"on {scoring_views} views", flush=True)
            start = time.monotonic()
            scores = score_gaussians(self, parameters)
            mask = torch.from_numpy(removal_mask(scores, parameters.mcmc_prune_keep_fraction)).to(self.device)
            # MCMC's state contains a shared binomial table, not per-Gaussian rows.
            remove(params, optimizers, {}, mask, scene=scene)
            after = len(params["means"])
            if not parameters.mcmc_prune_keep_cap_max:
                configuration.strategy.cap_max = min(configuration.strategy.cap_max, after)
            line = json.dumps({"iteration": step + 1, "before": len(scores), "after": after,
                               "cap_max": configuration.strategy.cap_max, "scoring_views": scoring_views,
                               "resolution": parameters.mcmc_prune_resolution,
                               "seconds": round(time.monotonic() - start, 2)})
            with (Path(configuration.result_dir) / "pruning.jsonl").open("a") as stream:
                stream.write(line + "\n")
            print(f"Significance pruning: {line}", flush=True)

        configuration.strategy.step_post_backward = step_post_backward

    runner_class.__init__ = __init__
