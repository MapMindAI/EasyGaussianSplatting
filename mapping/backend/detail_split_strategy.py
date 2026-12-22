"""MCMC that splits detailed Gaussians into part of its dead rows (doc/local_gsplat_training.md)."""

import math
from dataclasses import dataclass, fields

import torch
from gsplat.strategy import MCMCStrategy
from gsplat.strategy.ops import _update_param_with_optimizer, relocate
from gsplat.utils import normalized_quat_to_rotmat

from mapping.backend.detail_split import validate_detail_split_configuration

# Child opacity as a fraction of the parent's, from the Long-Axis Split paper (arXiv 2508.12313).
CHILD_OPACITY = 0.6
# The close score spans these percentiles of log observation scale.
CLOSE_PERCENTILES = (0.1, 0.9)
# torch.quantile rejects inputs above 2**24 elements.
MAXIMUM_QUANTILE_SAMPLES = 1_000_000

def observed_signals(info):
    """(Gaussian ids, contributed, absolute gradient, radius in pixels, sqrt(fx·fy) / depth)
    of one rasterization, each zero where the Gaussian blended into no pixel.

    Unpacked, the ids are None and the rest are [cameras, N]; packed, all are
    per projected pair. The gradient is the norm of means2d's absolute gradient
    in [-1, 1] screen units, scaled by the camera count as DefaultStrategy
    does; it is nonzero exactly for the contributing Gaussians, which leaves
    out occluded ones. Needs info["Ks"] and a rasterization with absgrad.
    """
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
        self.observations = torch.zeros(count, device=device)
        self.gradient = torch.zeros(count, device=device)
        self.radius = torch.zeros(count, device=device)
        # Largest observation scale, sqrt(fx·fy) / depth, over the observations.
        self.closest = torch.zeros(count, device=device)

    def add(self, gaussian_ids, contributed, gradient, radius, scale):
        """Add observed_signals' output: dense [cameras, N] when the ids are None,
        so the training step's hot path never synchronizes."""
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
    if len(values) > MAXIMUM_QUANTILE_SAMPLES:
        values = values[::-(-len(values) // MAXIMUM_QUANTILE_SAMPLES)]
    return torch.quantile(values, torch.tensor(quantiles, device=values.device)).tolist()


def close_scores(closest):
    """Log observation scale mapped from its 10th-90th percentile over the observed
    Gaussians onto [0, 1]; 0 for the unobserved, and for all when the spread is nil."""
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
    """Mean gradient · max(0, min(mean radius, max_radius) - min_radius) · (1 + close_weight · close
    score); max_radius 0 leaves the radius uncapped."""
    gradient, radius = sums.means()
    if max_radius:
        radius = radius.clamp(max=max_radius)
    return gradient * (radius - min_radius).clamp(min=0) * (1 + close_weight * close_scores(sums.closest))


def long_axis_children(means, quaternions, log_scales, logit_opacities, offset):
    """(first means, second means, log scales, logit opacities) of the two children of
    each parent, split along its longest axis (arXiv 2508.12313).

    The children sit at mean ∓ offset·σ_max·v, where v is the longest axis and
    σ_max its scale. Each child's longest scale is (1 - offset)·σ_max, so both
    end where the parent did; the other scales shrink by sqrt(1 - offset²), and
    the opacity is CHILD_OPACITY of the parent's.
    """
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


@dataclass
class DetailSplitMCMCStrategy(MCMCStrategy):
    """MCMCStrategy whose refinements first split the highest-scoring Gaussians into a
    fraction of the dead rows, then relocate the rest of them as upstream does.

    Signals accumulate from every training step until refine_stop_iter and
    restart after each refinement, as DefaultStrategy's do.
    """

    detail_split_fraction: float = 0.5
    detail_split_min_radius: float = 4.0
    detail_split_max_radius: float = 8.0
    detail_split_close_weight: float = 1.0
    detail_split_offset: float = 0.45

    @classmethod
    def from_strategy(cls, strategy, parameters):
        replacement = cls(**{field.name: getattr(strategy, field.name) for field in fields(strategy)},
                          detail_split_fraction=parameters.mcmc_detail_split_fraction,
                          detail_split_min_radius=parameters.mcmc_detail_split_min_radius,
                          detail_split_max_radius=parameters.mcmc_detail_split_max_radius,
                          detail_split_close_weight=parameters.mcmc_detail_split_close_weight,
                          detail_split_offset=parameters.mcmc_detail_split_offset)
        replacement.sums = None
        # Whether the next step's rasterization needs absolute gradients.
        replacement.collecting = True
        return replacement

    def __getstate__(self):
        # simple_trainer dumps the strategy into cfg.yml: only its fields belong there.
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def step_post_backward(self, params, optimizers, state, step, info, lr, scene=None):
        self.collecting = step + 1 < self.refine_stop_iter
        if step < self.refine_stop_iter:
            with torch.no_grad():
                if self.sums is None:
                    self.sums = SignalSums(len(params["means"]), params["means"].device)
                self.sums.add(*observed_signals(info))
        return super().step_post_backward(params=params, optimizers=optimizers, state=state,
                                          step=step, info=info, lr=lr, scene=scene)

    @torch.no_grad()
    def _relocate_gs(self, params, optimizers, binoms, scene=None):
        opacities = torch.sigmoid(params["opacities"].flatten())
        dead = opacities <= self.min_opacity
        dead_count = int(dead.sum())
        if not dead_count or self.sums is None:
            return super()._relocate_gs(params, optimizers, binoms, scene=scene)
        score = split_scores(self.sums, self.detail_split_min_radius, self.detail_split_max_radius,
                             self.detail_split_close_weight)
        # A child below min_opacity would be dead at once.
        eligible = (score > 0) & (opacities * CHILD_OPACITY > self.min_opacity)
        split_count = min(int(self.detail_split_fraction * dead_count), int(eligible.sum()))
        if split_count:
            parents = torch.topk(score.masked_fill(~eligible, -1), split_count, sorted=False).indices
            slots = dead.nonzero(as_tuple=True)[0][:split_count]
            long_axis_split(params, optimizers, parents, slots, self.detail_split_offset, scene)
            dead[slots] = False
        relocated = dead_count - split_count
        if relocated:
            relocate(params=params, optimizers=optimizers, state={}, mask=dead, binoms=binoms,
                     min_opacity=self.min_opacity, scene=scene)
        if self.verbose:
            print(f"Detail-aware split: split {split_count}, relocated {relocated} of {dead_count} dead.")
        return relocated

    def _add_new_gs(self, params, optimizers, binoms, scene=None):
        added = super()._add_new_gs(params, optimizers, binoms, scene=scene)
        # The refinement's last mutation: the next interval starts its own sums.
        self.sums = None
        return added


def attach_detail_split(trainer, configuration, parameters):
    """Swap in the splitting strategy before the Runner is built, and rasterize with
    absolute gradients, which simple_trainer only requests for DefaultStrategy."""
    strategy = DetailSplitMCMCStrategy.from_strategy(configuration.strategy, parameters)
    configuration.strategy = strategy
    runner_class = trainer["Runner"]
    original_init = runner_class.__init__
    rasterize_splats = runner_class.rasterize_splats

    def rasterize_with_intrinsics(self, camtoworlds, Ks, *args, **kwargs):
        colors, alphas, info = rasterize_splats(self, camtoworlds, Ks, *args, **kwargs)
        info["Ks"] = Ks
        return colors, alphas, info

    # On the class: the Runner's Stage keeps the bound method it is built with.
    runner_class.rasterize_splats = rasterize_with_intrinsics
    rasterization = trainer["rasterization"]
    trainer["rasterization"] = lambda *args, **kwargs: rasterization(
        *args, **{**kwargs, "absgrad": kwargs.get("absgrad", False) or strategy.collecting})

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        validate_detail_split_configuration(self.cfg, self.world_size)

    runner_class.__init__ = __init__
