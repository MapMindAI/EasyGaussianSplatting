"""Detail-aware splitting for MCMC: signals, scores, and the long-axis split (doc/detail_split_mcmc.md).

Torch is imported inside the functions so the validation runs without it.
"""

import math

import numpy as np

from gsplat_server.proto import gsplat_pb2

LOG_NAME = "detail_split.jsonl"
VIEW_DEPTHS_NAME = "detail_split_views.csv"
# Child opacity as a fraction of the parent's, from the Long-Axis Split paper (arXiv 2508.12313).
CHILD_OPACITY = 0.6
# The close score spans these percentiles of log observation scale.
CLOSE_PERCENTILES = (0.1, 0.9)
# Per-Gaussian signals the split log and report average, for the eligible and the split.
SIGNALS = ("score", "gradient", "radius", "close", "opacity", "largest_scale")
# torch.quantile rejects inputs above 2**24 elements.
MAXIMUM_QUANTILE_SAMPLES = 1_000_000


def validate_detail_split(parameters):
    if not parameters.mcmc_detail_split_enabled:
        return
    if parameters.strategy != gsplat_pb2.STRATEGY_MCMC:
        raise ValueError("detail-aware splitting requires STRATEGY_MCMC")
    if not 0 < parameters.mcmc_detail_split_fraction <= 1:
        raise ValueError("mcmc_detail_split_fraction must be in (0, 1]")
    if not parameters.mcmc_detail_split_min_radius >= 0:
        raise ValueError("mcmc_detail_split_min_radius must be nonnegative")
    maximum = parameters.mcmc_detail_split_max_radius
    if maximum and not maximum > parameters.mcmc_detail_split_min_radius:
        raise ValueError("mcmc_detail_split_max_radius must be 0 or above mcmc_detail_split_min_radius")
    if not parameters.mcmc_detail_split_close_weight >= 0:
        raise ValueError("mcmc_detail_split_close_weight must be nonnegative")
    if not 0 < parameters.mcmc_detail_split_offset < 1:
        raise ValueError("mcmc_detail_split_offset must be in (0, 1)")
    if parameters.mcmc_prune_every:
        raise ValueError("detail-aware splitting cannot be combined with significance pruning")


def validate_detail_split_configuration(configuration, world_size):
    if world_size != 1:
        raise ValueError("detail-aware splitting requires one GPU")
    if configuration.with_eval3d:
        # gsplat computes no absolute gradients there.
        raise ValueError("detail-aware splitting does not support with_eval3d")


def observed_signals(info):
    """(Gaussian ids, contributed, absolute gradient, radius in pixels, sqrt(fx·fy) / depth)
    of one rasterization, each zero where the Gaussian blended into no pixel.

    Unpacked, the ids are None and the rest are [cameras, N]; packed, all are
    per projected pair. The gradient is the norm of means2d's absolute gradient
    in [-1, 1] screen units, scaled by the camera count as DefaultStrategy
    does; it is nonzero exactly for the contributing Gaussians, which leaves
    out occluded ones. Needs info["Ks"] and a rasterization with absgrad.
    """
    import torch

    gradient = info["means2d"].absgrad
    # As DefaultStrategy._update_state normalizes it.
    cameras = info["n_cameras"]
    gradient = torch.hypot(gradient[..., 0] * (info["width"] / 2 * cameras),
                           gradient[..., 1] * (info["height"] / 2 * cameras))
    radius, depth = info["radii"].amax(dim=-1), info["depths"]
    intrinsics = info["Ks"].reshape(-1, 3, 3)
    focal = torch.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1])
    gaussian_ids = info["gaussian_ids"]
    if gaussian_ids is None:
        count = gradient.shape[-1]
        gradient, radius, depth = (value.reshape(-1, count) for value in (gradient, radius, depth))
        focal = focal[:, None]
    else:
        focal = focal[info["camera_ids"]]
    contributed = (gradient > 0) & (depth > 0)
    return (gaussian_ids, contributed.float(), torch.where(contributed, gradient, 0),
            torch.where(contributed, radius, 0).float(), torch.where(contributed, focal / depth, 0))


class SignalSums:
    """Per-Gaussian sums of the observed signals since the last refinement."""

    def __init__(self, count, device):
        import torch

        self.observations = torch.zeros(count, device=device)
        self.gradient = torch.zeros(count, device=device)
        self.radius = torch.zeros(count, device=device)
        # Largest observation scale, sqrt(fx·fy) / depth, over the observations.
        self.closest = torch.zeros(count, device=device)

    def add(self, gaussian_ids, contributed, gradient, radius, scale):
        """Add observed_signals' output: dense [cameras, N] when the ids are None,
        so the training step's hot path never synchronizes."""
        import torch

        if gaussian_ids is None:
            self.observations += contributed.sum(dim=0)
            self.gradient += gradient.sum(dim=0)
            self.radius += radius.sum(dim=0)
            torch.maximum(self.closest, scale.amax(dim=0), out=self.closest)
            return
        self.observations.index_add_(0, gaussian_ids, contributed)
        self.gradient.index_add_(0, gaussian_ids, gradient)
        self.radius.index_add_(0, gaussian_ids, radius)
        self.closest.scatter_reduce_(0, gaussian_ids, scale, reduce="amax")

    def means(self):
        """(mean gradient, mean radius) per Gaussian, 0 for the unobserved."""
        observations = self.observations.clamp(min=1)
        return self.gradient / observations, self.radius / observations


def sampled_quantiles(values, quantiles):
    import torch

    if len(values) > MAXIMUM_QUANTILE_SAMPLES:
        values = values[::-(-len(values) // MAXIMUM_QUANTILE_SAMPLES)]
    return torch.quantile(values, torch.tensor(quantiles, device=values.device)).tolist()


def close_scores(closest):
    """Log observation scale mapped from its 10th-90th percentile over the observed
    Gaussians onto [0, 1]; 0 for the unobserved, and for all when the spread is nil."""
    import torch

    observed = closest > 0
    scores = torch.zeros_like(closest)
    if not observed.any():
        return scores
    logarithm = closest[observed].log()
    low, high = sampled_quantiles(logarithm, CLOSE_PERCENTILES)
    if high - low > 1e-6:
        scores[observed] = ((logarithm - low) / (high - low)).clamp(0, 1)
    return scores


def split_scores(sums, min_radius, max_radius, close_weight):
    """(score, close score): mean gradient · max(0, min(mean radius, max_radius) - min_radius)
    · (1 + close_weight · close); max_radius 0 leaves the radius uncapped."""
    gradient, radius = sums.means()
    if max_radius:
        radius = radius.clamp(max=max_radius)
    close = close_scores(sums.closest)
    return gradient * (radius - min_radius).clamp(min=0) * (1 + close_weight * close), close


def long_axis_children(means, quaternions, log_scales, logit_opacities, offset):
    """(first means, second means, log scales, logit opacities) of the two children of
    each parent, split along its longest axis (arXiv 2508.12313).

    The children sit at mean ∓ offset·σ_max·v, where v is the longest axis and
    σ_max its scale. Each child's longest scale is (1 - offset)·σ_max, so both
    end where the parent did; the other scales shrink by sqrt(1 - offset²), and
    the opacity is CHILD_OPACITY of the parent's.
    """
    import torch
    from gsplat.utils import normalized_quat_to_rotmat

    scales = log_scales.exp()
    longest, axis = scales.max(dim=-1)
    rotations = normalized_quat_to_rotmat(torch.nn.functional.normalize(quaternions, dim=-1))
    direction = rotations.gather(-1, axis[:, None, None].expand(-1, 3, 1))[..., 0]
    shift = (offset * longest)[:, None] * direction
    child_scales = scales * math.sqrt(1 - offset ** 2)
    child_scales.scatter_(-1, axis[:, None], ((1 - offset) * longest)[:, None])
    opacities = torch.sigmoid(logit_opacities) * CHILD_OPACITY
    return means - shift, means + shift, child_scales.log(), torch.logit(opacities)


def long_axis_split(params, optimizers, parents, slots, offset, scene=None):
    """Split each of `parents` in place: one child replaces it and the other takes the
    row in `slots` at the same position, which inherits every other parameter.
    Both rows start with empty optimizer state, as MCMC's relocated rows do."""
    import torch
    from gsplat.strategy.ops import _update_param_with_optimizer

    with torch.no_grad():
        first, second, scales, opacities = long_axis_children(
            params["means"][parents], params["quats"][parents], params["scales"][parents],
            params["opacities"][parents], offset)
        children = {"scales": scales, "opacities": opacities}

        def parameter_function(name, value):
            value[slots] = value[parents]
            if name == "means":
                value[parents], value[slots] = first, second
            elif name in children:
                value[parents] = value[slots] = children[name]
            return torch.nn.Parameter(value, requires_grad=value.requires_grad)

        def optimizer_function(key, value):
            value[parents] = 0
            value[slots] = 0
            return value

        _update_param_with_optimizer(parameter_function, optimizer_function, params, optimizers)
        if scene is not None:
            scene.on_relocate(slots, parents)


def view_depths(parser, world_scale):
    """{image name: median depth of its SfM points, in COLMAP units}, NaN without points."""
    depths = {}
    for index, name in enumerate(parser.image_names):
        world_to_camera = np.linalg.inv(parser.camtoworlds[index])
        point_indices = parser.point_indices.get(name)
        points = parser.points[point_indices] if point_indices is not None else np.zeros((0, 3))
        depth = points @ world_to_camera[2, :3] + world_to_camera[2, 3]
        depth = depth[depth > 0]
        depths[name] = float(np.median(depth)) / world_scale if len(depth) else math.nan
    return depths
