"""Error-aware MCMC: relocation and addition targets drawn partly by rendering error.

See doc/error_aware_mcmc.md. After every training step, the step's per-pixel
error (RGB, plus an optional image-gradient term) is spread over the Gaussians
that rendered it by alpha-compositing weight, into per-Gaussian sums that decay
across refinements. At each refinement the resulting score, shrunk toward the
scene's mean where coverage is thin, is mixed into MCMC's opacity distribution.
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from gsplat_server.proto import gsplat_pb2
from mapping.backend.pruning import contributors, projection_rasterizer, validate_pruning_configuration

EPSILON = 1e-8
# Each region's index lists stay near 100 MB; denser regions are subdivided.
MAXIMUM_REGION_HITS = 4_000_000
LUMINANCE = (0.299, 0.587, 0.114)
# torch.quantile rejects inputs above 2**24 elements.
MAXIMUM_QUANTILE_SAMPLES = 1_000_000
DIAGNOSTIC_INTERVAL = 10_000
OBSERVATION_GROUPS_NAME = "observation_groups.txt"
DEPTH_GROUPS = ("close", "medium", "far")
UNOBSERVED_GROUP = "unobserved"
MAXIMUM_GROUPS = 8
SUMMARY_KEYS = ("step", "gaussians", "relocated", "added", "attributed_views", "observed_fraction",
                "fallback", "scoring_seconds", "mutation_seconds", "peak_after_event_gib")


def error_aware_mcmc_active(parameters):
    return parameters.mcmc_error_enabled and parameters.mcmc_error_mix > 0


def validate_error_aware_mcmc(parameters):
    if not parameters.mcmc_error_enabled:
        return
    if parameters.strategy != gsplat_pb2.STRATEGY_MCMC:
        raise ValueError("error-aware MCMC requires STRATEGY_MCMC")
    if not 0 <= parameters.mcmc_error_mix <= 1:
        raise ValueError("mcmc_error_mix must be between 0 and 1")
    if not parameters.mcmc_error_coverage_tau > 0:
        raise ValueError("mcmc_error_coverage_tau must be positive")
    if not 0 <= parameters.mcmc_error_decay <= 1:
        raise ValueError("mcmc_error_decay must be between 0 and 1")
    if not (parameters.mcmc_error_relocate or parameters.mcmc_error_add):
        raise ValueError("error-aware MCMC needs mcmc_error_relocate or mcmc_error_add")
    if parameters.mcmc_error_warmup_iter < 0:
        raise ValueError("mcmc_error_warmup_iter must be nonnegative")
    if not parameters.mcmc_error_detail_weight >= 0:
        raise ValueError("mcmc_error_detail_weight must be nonnegative")
    if parameters.mcmc_prune_every:
        raise ValueError("error-aware MCMC cannot be combined with significance pruning yet")


def validate_error_aware_configuration(configuration, world_size):
    validate_pruning_configuration(configuration, world_size, "error-aware MCMC")
    if configuration.random_bkgd or configuration.post_processing is not None:
        raise ValueError("error-aware MCMC supports neither random_bkgd nor post_processing")
    if configuration.batch_size != 1:
        raise ValueError("error-aware MCMC requires batch_size 1")


def depth_groups(median_depths):
    """close/medium/far by tertile of each image's median SfM-point depth;
    images without points are unobserved."""
    median_depths = np.asarray(median_depths, dtype=np.float64)
    observed = np.isfinite(median_depths)
    labels = np.full(len(median_depths), UNOBSERVED_GROUP, dtype=object)
    if observed.any():
        lower, upper = np.quantile(median_depths[observed], [1 / 3, 2 / 3])
        labels[observed] = np.where(median_depths[observed] <= lower, DEPTH_GROUPS[0],
                                    np.where(median_depths[observed] <= upper, DEPTH_GROUPS[1],
                                             DEPTH_GROUPS[2]))
    return labels


def read_group_manifest(path):
    """{image name: group} from lines of "<image name> <group>"."""
    groups = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            name, group = line.rsplit(maxsplit=1)
            groups[name.strip()] = group
    return groups


def observation_groups(parser):
    """A group label per parser image: from <data_dir>/observation_groups.txt
    when present, otherwise by depth_groups."""
    manifest = Path(parser.data_dir) / OBSERVATION_GROUPS_NAME
    if manifest.exists():
        groups = read_group_manifest(manifest)
        return np.array([groups.get(name, "unlisted") for name in parser.image_names], dtype=object)
    median_depths = np.full(len(parser.image_names), np.nan)
    for index, name in enumerate(parser.image_names):
        point_indices = parser.point_indices.get(name)
        if point_indices is None or not len(point_indices):
            continue
        world_to_camera = np.linalg.inv(parser.camtoworlds[index])
        depths = parser.points[point_indices] @ world_to_camera[2, :3] + world_to_camera[2, 3]
        depths = depths[depths > 0]
        if len(depths):
            median_depths[index] = np.median(depths)
    return depth_groups(median_depths)


def error_map(render, truth, valid, detail_weight):
    """(per-pixel error, RGB error, detail error or None) of one view, each [H, W].

    RGB error is mean_c |render - truth|. Detail error is the Sobel gradient
    difference |Gx Δ| + |Gy Δ| of the luminance difference Δ, the gradient-vector
    difference by linearity, kept only where the whole 3×3 neighbourhood is
    valid and rescaled to the view's mean RGB error before `detail_weight`
    weighs it in.
    """
    import torch
    import torch.nn.functional as functional

    difference = render - truth
    rgb_error = difference.abs().mean(dim=-1)
    if not detail_weight:
        return rgb_error, rgb_error, None
    luminance = difference @ torch.tensor(LUMINANCE, device=render.device, dtype=render.dtype)
    sobel_x = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=render.device, dtype=render.dtype)
    gradients = functional.conv2d(luminance[None, None], torch.stack([sobel_x, sobel_x.T])[:, None],
                                  padding=1)[0]
    # Erosion with the border invalid: a gradient needs all nine of its samples.
    detail_valid = -functional.max_pool2d(-functional.pad(valid.float()[None, None], (1, 1, 1, 1)), 3,
                                          stride=1)[0, 0] > 0
    detail_error = gradients.abs().sum(dim=0) * detail_valid
    scale = ((rgb_error * valid).sum() / valid.sum().clamp(min=1)) / (
        detail_error.sum() / detail_valid.sum().clamp(min=1)).clamp(min=EPSILON)
    detail_error = detail_error * scale
    return rgb_error + detail_weight * detail_error, rgb_error, detail_error


def attribute_errors(info, pixel_error, pixel_valid, error_sum, coverage_sum):
    """Add each Gaussian's T·α-weighted error and T·α over one view's valid pixels to the sums.

    Back-propagates the error map, zero where invalid, through a render of ones
    from the view's own projection (`info`, from training's rasterization
    with one camera): d(Σ_p g_p·C_p)/dc_i = Σ_p g_p·w_ip, with w_ip the
    compositing weight. Returns a boolean mask of the Gaussians with weight.
    """
    import torch
    from gsplat.cuda._wrapper import rasterize_to_pixels

    means2d = info["means2d"].detach()
    # Three channels, as the image's gsplat build compiles only 3 and 4; the third is unused.
    channels = torch.ones(*means2d.shape[:-1], 3, device=means2d.device, requires_grad=True)
    packed = info.get("gaussian_ids") is not None
    with torch.enable_grad():
        render, _ = rasterize_to_pixels(
            means2d, info["conics"].detach(), channels, info["opacities"].detach(),
            info["width"], info["height"], info["tile_size"], info["isect_offsets"], info["flatten_ids"],
            packed=packed,
        )
        gradient = torch.stack([torch.where(pixel_valid, pixel_error, 0), pixel_valid.float(),
                                torch.zeros_like(pixel_error)], dim=-1)
        (weights,) = torch.autograd.grad(render, channels, grad_outputs=gradient.expand_as(render))
    if packed:
        error_sum.index_add_(0, info["gaussian_ids"], weights[:, 0])
        coverage_sum.index_add_(0, info["gaussian_ids"], weights[:, 1])
        seen = torch.zeros(len(error_sum), dtype=torch.bool, device=error_sum.device)
        seen[info["gaussian_ids"][weights[:, 1] > 0]] = True
        return seen
    error_sum.add_(weights[0, :, 0])
    coverage_sum.add_(weights[0, :, 1])
    return weights[0, :, 1] > 0


def sampled_quantiles(values, quantiles):
    import torch

    if len(values) > MAXIMUM_QUANTILE_SAMPLES:
        values = values[::-(-len(values) // MAXIMUM_QUANTILE_SAMPLES)]
    return torch.quantile(values, torch.tensor(quantiles, device=values.device)).tolist()


def error_scores(error_sum, coverage_sum, tau):
    """(score per Gaussian in [0, 1], statistics); leaves both accumulators unchanged.

    With normalized = clamp(mean_error / P95, 0, 1), reliability
    r = coverage / (coverage + tau), and the prior the mean normalized error of
    Gaussians with coverage ≥ tau (also P95's population):
    score = r × normalized + (1 - r) × prior. An unseen Gaussian scores the
    prior, so the error distribution moves capacity only by relative error.
    The score is None when no Gaussian is covered that well or every error is zero.
    """
    mean_error = error_sum / (coverage_sum + EPSILON)
    observed = coverage_sum > 0
    observed_errors = mean_error[observed]
    statistics = {"observed": len(observed_errors), "observed_fraction": len(observed_errors) / len(mean_error)}
    if len(observed_errors):
        statistics["error_mean"], statistics["error_median"], statistics["error_p95"] = (
            float(observed_errors.mean()), *sampled_quantiles(observed_errors, [0.5, 0.95]))
    del observed_errors, observed
    supported_mask = coverage_sum >= tau
    supported = mean_error[supported_mask]
    statistics["supported_fraction"] = len(supported) / len(mean_error)
    if not len(supported):
        return None, {**statistics, "fallback": "no Gaussian reached the coverage tau"}
    p95 = sampled_quantiles(supported, [0.95])[0]
    del supported
    if not p95 > EPSILON:
        return None, {**statistics, "fallback": "sufficiently observed errors are zero"}
    score = mean_error.div_(p95).clamp_(0, 1)
    prior = float(score[supported_mask].mean())
    del supported_mask
    statistics["prior_score"] = prior
    if not prior > 0:
        return None, {**statistics, "fallback": "all error scores are zero"}
    reliability = coverage_sum / (coverage_sum + tau)
    return score.sub_(prior).mul_(reliability).add_(prior), statistics


def target_weights(opacity, error_score, mix):
    """(1 - mix) · opacity / Σ opacity + mix · opacity·score / Σ opacity·score over the
    given candidates, or the opacity alone when no candidate has a score."""
    error_weight = opacity * error_score
    total = float(error_weight.sum())
    if not total > 0:
        return opacity
    return error_weight.mul_(mix / total).add_(opacity, alpha=(1 - mix) / float(opacity.sum()))


def corrected_parents(params, sampled_indices, binoms, min_opacity):
    """MCMC's (logit opacity, log scale) for parents each split over its copies."""
    import torch
    from gsplat.relocation import compute_relocation

    _, inverse, counts = torch.unique(sampled_indices, return_inverse=True, return_counts=True)
    opacities, scales = compute_relocation(
        opacities=torch.sigmoid(params["opacities"][sampled_indices]),
        scales=torch.exp(params["scales"][sampled_indices]),
        ratios=counts[inverse] + 1,
        binoms=binoms,
        min_opacity=min_opacity,
    )
    return {"opacities": torch.logit(opacities), "scales": torch.log(scales)}


def relocate(params, optimizers, dead_mask, binoms, min_opacity, weights, scene=None):
    """gsplat.strategy.ops.relocate drawing from `weights` over the alive rows.

    Returns (dead row indices, sampled parent indices).
    """
    import torch
    from gsplat.strategy.ops import _multinomial_sample, _update_param_with_optimizer

    dead_indices = dead_mask.nonzero(as_tuple=True)[0]
    alive_indices = (~dead_mask).nonzero(as_tuple=True)[0]
    sampled_indices = alive_indices[_multinomial_sample(weights, len(dead_indices), replacement=True)]
    corrected = corrected_parents(params, sampled_indices, binoms, min_opacity)

    def parameter_function(name, value):
        if name in corrected:
            value[sampled_indices] = corrected[name]
        value[dead_indices] = value[sampled_indices]
        return torch.nn.Parameter(value, requires_grad=value.requires_grad)

    def optimizer_function(key, value):
        value[sampled_indices] = 0
        return value

    _update_param_with_optimizer(parameter_function, optimizer_function, params, optimizers)
    if scene is not None:
        scene.on_relocate(dead_indices, sampled_indices)
    return dead_indices, sampled_indices


def sample_add(params, optimizers, count, binoms, min_opacity, weights, scene=None):
    """gsplat.strategy.ops.sample_add drawing parents from `weights`; returns them."""
    import torch
    from gsplat.strategy.ops import _multinomial_sample, _update_param_with_optimizer

    sampled_indices = _multinomial_sample(weights, count, replacement=True)
    corrected = corrected_parents(params, sampled_indices, binoms, min_opacity)

    def parameter_function(name, value):
        if name in corrected:
            value[sampled_indices] = corrected[name]
        return torch.nn.Parameter(torch.cat([value, value[sampled_indices]]),
                                  requires_grad=value.requires_grad)

    def optimizer_function(key, value):
        return torch.cat([value, torch.zeros((len(sampled_indices), *value.shape[1:]), device=value.device)])

    _update_param_with_optimizer(parameter_function, optimizer_function, params, optimizers)
    if scene is not None:
        scene.on_sample_add(sampled_indices)
    return sampled_indices


def added_count(strategy, count):
    """MCMCStrategy._add_new_gs's growth: 5 % per refinement, up to cap_max."""
    return max(0, min(strategy.cap_max, int(1.05 * count)) - count)


def expected_scores(opacity, weights, error_score):
    """A parent's exact expected error score when drawn by opacity, as upstream MCMC does,
    and when drawn by `weights`."""
    def expected(draw):
        return float((draw * error_score).sum() / draw.sum())

    return {"mcmc_expected_error_score": expected(opacity), "expected_error_score": expected(weights)}


def target_statistics(sampled_indices, error_score, opacity, group_bits, group_names):
    import torch

    if not len(sampled_indices):
        return {"count": 0}
    unique, repeats = torch.unique(sampled_indices, return_counts=True)
    bits = group_bits[sampled_indices]
    return {
        "count": len(sampled_indices),
        **({"mean_error_score": float(error_score[sampled_indices].mean())} if error_score is not None else {}),
        "mean_opacity": float(opacity[sampled_indices].mean()),
        "unique": len(unique),
        "maximum_repeats": int(repeats.max()),
        # Targets some scoring view of the group saw; a target can count in several.
        "seen_by_group": dict(zip(group_names, torch.stack(
            [(bits >> index) & 1 for index in range(len(group_names))]).sum(dim=1).tolist())),
    }


def save_heatmap(path, values, maximum=None):
    values = values.float()
    maximum = maximum or max(float(values.max()), EPSILON)
    Image.fromarray((values / maximum).clamp(0, 1).mul(255).byte().cpu().numpy()).save(path)


def save_rgb(path, image):
    Image.fromarray(image.clamp(0, 1).mul(255).byte().cpu().numpy()).save(path)


class ErrorAwareRefinement:
    """Accumulates each training step's error per Gaussian, and takes over MCMCStrategy's
    _relocate_gs and _add_new_gs on one runner."""

    def __init__(self, runner, parameters, training_view):
        self.runner, self.parameters = runner, parameters
        self.strategy = runner.cfg.strategy
        dataset = runner.trainset
        all_groups = observation_groups(dataset.parser)
        self.groups = all_groups[dataset.indices]
        self.group_names = sorted(set(self.groups))
        if len(self.group_names) > MAXIMUM_GROUPS:
            raise ValueError(f"error-aware MCMC supports at most {MAXIMUM_GROUPS} observation groups")
        # The current step's render, ground truth, mask, camera, and projection, from the trainer hooks.
        self.training_view = training_view
        self.output_dir = Path(runner.cfg.result_dir) / "error_aware_mcmc"
        self.next_diagnostic_step = parameters.mcmc_error_warmup_iter
        self.step = None
        self.event = None
        self.view = None
        # Per-Gaussian error and coverage sums, and the observation groups that saw each,
        # decayed at each scored event and kept aligned with the rows through relocation
        # and addition.
        self.error_sum = self.coverage_sum = self.group_bits = None
        self.attributed = defaultdict(int)
        print("Error-aware MCMC observation groups: " + ", ".join(
            f"{name} {int((self.groups == name).sum())}" for name in self.group_names), flush=True)

    def image_name(self, item):
        dataset = self.runner.trainset
        return dataset.parser.image_names[dataset.indices[item]]

    def attach(self):
        # A subclass rather than instance attributes: simple_trainer yaml-dumps the strategy's
        # fields into cfg.yml, and bound methods there fail; the same name keeps cfg.yml's tag.
        strategy = self.strategy
        base = type(strategy)
        self.original_relocate = strategy._relocate_gs
        self.original_add = strategy._add_new_gs
        refinement = self

        def step_post_backward(strategy, params, optimizers, state, step, info, lr, scene=None):
            refinement.step = step
            try:
                if refinement.attributing(step):
                    refinement.attribute(params, info)
                base.step_post_backward(strategy, params=params, optimizers=optimizers, state=state,
                                        step=step, info=info, lr=lr, scene=scene)
            finally:
                refinement.event = refinement.view = None
                refinement.training_view.clear()

        strategy.__class__ = type(base.__name__, (base,), {
            "__module__": base.__module__, "__qualname__": base.__qualname__,
            "step_post_backward": step_post_backward,
            "_relocate_gs": lambda strategy, *args, **kwargs: refinement.relocate_gs(*args, **kwargs),
            "_add_new_gs": lambda strategy, *args, **kwargs: refinement.add_new_gs(*args, **kwargs),
        })

    def attributing(self, step):
        # Plain MCMC's mutations before the warm-up clear the sums, so only the last interval counts.
        return (self.parameters.mcmc_error_warmup_iter - self.strategy.refine_every
                <= step < self.strategy.refine_stop_iter)

    def attribute(self, params, info):
        import torch

        view = self.training_view
        if view.get("info") is not info or "render" not in view:
            raise RuntimeError("error-aware MCMC did not capture this training step's render")
        count = len(params["means"])
        device = params["means"].device
        if self.error_sum is None:
            self.error_sum = torch.zeros(count, device=device)
            self.coverage_sum = torch.zeros(count, device=device)
            self.group_bits = torch.zeros(count, dtype=torch.uint8, device=device)
        if len(self.error_sum) != count:
            raise RuntimeError("error-aware MCMC sums no longer match the Gaussians")
        with torch.no_grad():
            render, truth = view["render"], view["truth"]
            valid = (view["masks"][0] if view["masks"] is not None
                     else torch.ones(render.shape[:2], dtype=torch.bool, device=device))
            error, rgb_error, detail_error = error_map(render, truth, valid,
                                                       self.parameters.mcmc_error_detail_weight)
            valid = valid & torch.isfinite(error)
            seen = attribute_errors(info, error, valid, self.error_sum, self.coverage_sum)
            item = int(view["image_ids"][0])
            group = self.groups[item]
            self.group_bits.bitwise_or_(seen.to(torch.uint8) << self.group_names.index(group))
        self.attributed[group] += 1
        self.view = dict(item=item, truth=truth, render=render, valid=valid, error=error, rgb_error=rgb_error,
                         detail_error=detail_error, camera_to_world=view["camtoworlds"], intrinsics=view["Ks"])

    def reset(self):
        self.error_sum = self.coverage_sum = self.group_bits = None
        self.attributed.clear()

    def score(self, params):
        if self.error_sum is None:
            return None, {"observed": 0, "observed_fraction": 0.0, "fallback": "no attributed training views"}, None
        if len(self.error_sum) != len(params["means"]):
            raise RuntimeError("error-aware MCMC sums no longer match the Gaussians")
        score, statistics = error_scores(self.error_sum, self.coverage_sum, self.parameters.mcmc_error_coverage_tau)
        self.error_sum.mul_(self.parameters.mcmc_error_decay)
        self.coverage_sum.mul_(self.parameters.mcmc_error_decay)
        statistics.update(attributed_views=sum(self.attributed.values()),
                          attributed_by_group=dict(sorted(self.attributed.items())))
        self.attributed.clear()
        diagnostic = None
        if self.view is not None and self.step >= self.next_diagnostic_step:
            self.next_diagnostic_step = self.step + DIAGNOSTIC_INTERVAL
            diagnostic = self.save_scoring_diagnostic(params, score)
        return score, statistics, diagnostic

    def contributor_counts(self, params, view_matrix, intrinsics, width, height):
        import torch

        counts = torch.zeros(height * width, dtype=torch.int64, device=params["means"].device)
        rasterize = projection_rasterizer(params, self.runner.cfg)
        for _, pixel_ids in contributors(rasterize, view_matrix, intrinsics, width, height,
                                         maximum_hits=MAXIMUM_REGION_HITS):
            counts.add_(torch.bincount(pixel_ids, minlength=height * width))
        return counts.reshape(height, width)

    def save_scoring_diagnostic(self, params, score):
        """The step's view, its error maps, and its scores; returns what the density diagnostic needs."""
        import torch

        view = self.view
        self.output_dir.mkdir(parents=True, exist_ok=True)
        prefix = self.output_dir / f"step{self.step:06d}"
        height, width = view["error"].shape
        view_matrix = torch.linalg.inv(view["camera_to_world"])
        save_rgb(f"{prefix}_ground_truth.png", view["truth"])
        save_rgb(f"{prefix}_render.png", view["render"])
        maps = {"rgb_error": view["rgb_error"]}
        if view["detail_error"] is not None:
            maps.update(detail_error=view["detail_error"], error=view["error"])
        for name, values in maps.items():
            values = values * view["valid"]
            save_heatmap(f"{prefix}_{name}.png", values, torch.quantile(values.reshape(-1)[::7], 0.99).item())
        if score is not None:
            image, _ = projection_rasterizer(params, self.runner.cfg)(
                view_matrix, view["intrinsics"], width, height, colors=score[:, None].expand(-1, 3).contiguous())
            save_heatmap(f"{prefix}_error_score.png", image[0, ..., 0], 1.0)
        return dict(name=self.image_name(view["item"]), view_matrix=view_matrix, intrinsics=view["intrinsics"],
                    counts=self.contributor_counts(params, view_matrix, view["intrinsics"], width, height))

    def save_density_diagnostic(self, diagnostic, params):
        height, width = diagnostic["counts"].shape
        counts = self.contributor_counts(params, diagnostic["view_matrix"], diagnostic["intrinsics"], width, height)
        maximum = float(max(counts.max(), diagnostic["counts"].max()))
        prefix = self.output_dir / f"step{self.step:06d}"
        save_heatmap(f"{prefix}_contributors_before.png", diagnostic["counts"], maximum)
        save_heatmap(f"{prefix}_contributors_after.png", counts, maximum)
        return {"diagnostic_view": diagnostic["name"],
                "diagnostic_contributors_before": int(diagnostic["counts"].sum()),
                "diagnostic_contributors_after": int(counts.sum()),
                "diagnostic_contributor_scale": maximum}

    def forget(self, rows, count=None):
        """Clear the sums of `rows`, then pad them with zeros to `count` rows."""
        import torch

        if self.error_sum is None:
            return
        for name in ("error_sum", "coverage_sum", "group_bits"):
            values = getattr(self, name)
            values[rows] = 0
            if count is not None and count > len(values):
                setattr(self, name, torch.cat([values, values.new_zeros(count - len(values))]))

    def relocate_gs(self, params, optimizers, binoms, scene=None):
        # After the warm-up every mutation goes through the ports, which match upstream with
        # opacity weights, so the persistent sums can follow the rows.
        import torch

        if self.step < self.parameters.mcmc_error_warmup_iter:
            self.reset()
            return self.original_relocate(params, optimizers, binoms, scene=scene)
        with torch.no_grad():
            opacity = torch.sigmoid(params["opacities"].flatten())
            dead_mask = opacity <= self.strategy.min_opacity
            dead_count = int(dead_mask.sum())
            count = len(params["means"])
            score = record = diagnostic = None
            if ((self.parameters.mcmc_error_relocate and dead_count)
                    or (self.parameters.mcmc_error_add and added_count(self.strategy, count))):
                memory_before = torch.cuda.memory_allocated() / 2**30
                peak_before = torch.cuda.max_memory_allocated() / 2**30
                start = time.monotonic()
                score, statistics, diagnostic = self.score(params)
                torch.cuda.synchronize()
                record = {
                    "step": self.step, "gaussians": count, "relocated": 0, **statistics,
                    "scoring_seconds": round(time.monotonic() - start, 3),
                    "allocated_before_gib": round(memory_before, 3),
                    "peak_before_gib": round(peak_before, 3),
                    "peak_after_scoring_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 3),
                }
                if score is None:
                    print(f"Error-aware MCMC at step {self.step}: {record['fallback']}; plain MCMC", flush=True)
            self.event = {"score": score, "record": record, "diagnostic": diagnostic, "start": time.monotonic()}
            if not dead_count or dead_count == count:
                return 0
            alive = ~dead_mask
            alive_opacity = opacity[alive]
            alive_score = score[alive] if score is not None else None
            weights = (target_weights(alive_opacity, alive_score, self.parameters.mcmc_error_mix)
                       if alive_score is not None and self.parameters.mcmc_error_relocate else alive_opacity)
            dead_indices, sampled_indices = relocate(params, optimizers, dead_mask, binoms,
                                                     self.strategy.min_opacity, weights, scene=scene)
            if record is not None:
                record["relocated"] = dead_count
                record["relocation_targets"] = self.target_statistics(sampled_indices, score, opacity)
                if alive_score is not None:
                    record["relocation_targets"].update(expected_scores(alive_opacity, weights, alive_score))
            self.forget(torch.cat([dead_indices, sampled_indices]))
            if score is not None:
                # The moved rows and their changed parents are unknown again for the addition.
                score[dead_indices] = record["prior_score"]
                score[sampled_indices] = record["prior_score"]
            return dead_count

    def add_new_gs(self, params, optimizers, binoms, scene=None):
        import torch

        if self.step < self.parameters.mcmc_error_warmup_iter:
            self.reset()
            return self.original_add(params, optimizers, binoms, scene=scene)
        with torch.no_grad():
            event = self.event
            score, record = event["score"], event["record"]
            add_count = added_count(self.strategy, len(params["means"]))
            if add_count:
                opacity = torch.sigmoid(params["opacities"].flatten())
                weights = (target_weights(opacity, score, self.parameters.mcmc_error_mix)
                           if score is not None and self.parameters.mcmc_error_add else opacity)
                sampled_indices = sample_add(params, optimizers, add_count, binoms,
                                             self.strategy.min_opacity, weights, scene=scene)
                if record is not None:
                    record["addition_targets"] = self.target_statistics(sampled_indices, score, opacity)
                    if score is not None:
                        record["addition_targets"].update(expected_scores(opacity, weights, score))
                self.forget(sampled_indices, len(params["means"]))
            if record is None:
                return add_count
            record["added"] = add_count
            torch.cuda.synchronize()
            record["mutation_seconds"] = round(time.monotonic() - event["start"], 3)
            record["peak_after_event_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if event["diagnostic"] is not None:
                del event["score"], score
                record.update(self.save_density_diagnostic(event["diagnostic"], params))
            self.write(record)
            return add_count

    def target_statistics(self, sampled_indices, score, opacity):
        import torch

        group_bits = (self.group_bits if self.group_bits is not None
                      else torch.zeros(len(opacity), dtype=torch.uint8, device=opacity.device))
        return target_statistics(sampled_indices, score, opacity, group_bits, self.group_names)

    def write(self, record):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record)
        with (self.output_dir / "events.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(f"Error-aware MCMC: {json.dumps({key: record[key] for key in record if key in SUMMARY_KEYS})}",
              flush=True)


def attach_error_aware_mcmc(trainer, parameters):
    """Hooks simple_trainer's module: the training render and its ground truth are captured
    from Runner.rasterize_splats and ssim_loss, the only loss that sees both whole."""
    runner_class = trainer["Runner"]
    original_init = runner_class.__init__
    original_rasterize = runner_class.rasterize_splats
    original_ssim_loss = trainer["ssim_loss"]
    training_view = {}

    def rasterize_splats(self, *args, **kwargs):
        result = original_rasterize(self, *args, **kwargs)
        training_view.clear()
        training_view.update(info=result[2], masks=kwargs.get("masks"), camtoworlds=kwargs.get("camtoworlds"),
                             Ks=kwargs.get("Ks"), image_ids=kwargs.get("image_ids"))
        return result

    def ssim_loss(render, truth, *args, **kwargs):
        # [1, 3, H, W], masked pixels zeroed in both.
        training_view.update(render=render.detach()[0].permute(1, 2, 0), truth=truth.detach()[0].permute(1, 2, 0))
        return original_ssim_loss(render, truth, *args, **kwargs)

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        validate_error_aware_configuration(self.cfg, self.world_size)
        ErrorAwareRefinement(self, parameters, training_view).attach()

    runner_class.__init__ = __init__
    runner_class.rasterize_splats = rasterize_splats
    trainer["ssim_loss"] = ssim_loss
