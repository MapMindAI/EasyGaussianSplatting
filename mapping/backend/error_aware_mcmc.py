"""Error-aware MCMC: relocation and addition targets drawn partly by rendering error.

See doc/error_aware_mcmc.md. Each refinement after the warm-up renders a few
training views and spreads each valid pixel's RGB error over its contributors
by alpha-compositing weight, into per-Gaussian sums that decay across events.
The resulting score, shrunk toward the scene's mean where coverage is thin, is
mixed into MCMC's opacity distribution.
"""

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from gsplat_server.proto import gsplat_pb2
from mapping.backend.pruning import contributors, projection_rasterizer, validate_pruning_configuration

EPSILON = 1e-8
# Each region's index lists and compositing weights stay near 250 MB; denser regions are subdivided.
MAXIMUM_REGION_HITS = 4_000_000
# torch.quantile rejects inputs above 2**24 elements.
MAXIMUM_QUANTILE_SAMPLES = 1_000_000
DIAGNOSTIC_INTERVAL = 10_000
OBSERVATION_GROUPS_NAME = "observation_groups.txt"
DEPTH_GROUPS = ("close", "medium", "far")
UNOBSERVED_GROUP = "unobserved"
MAXIMUM_GROUPS = 8
SUMMARY_KEYS = ("step", "gaussians", "relocated", "added", "observed_fraction", "fallback",
                "scoring_seconds", "mutation_seconds", "peak_after_event_gib")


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
    if parameters.mcmc_error_scoring_views < 1 or parameters.mcmc_error_scoring_resolution < 1:
        raise ValueError("error-aware scoring views and resolution must be positive")
    if parameters.mcmc_prune_every:
        raise ValueError("error-aware MCMC cannot be combined with significance pruning yet")


def validate_error_aware_configuration(configuration, world_size):
    validate_pruning_configuration(configuration, world_size, "error-aware MCMC")
    if configuration.random_bkgd or configuration.post_processing is not None:
        raise ValueError("error-aware MCMC supports neither random_bkgd nor post_processing")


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


class ScoringViews:
    """Seeded, rotating draws of training items: uniform, or round-robin over groups."""

    def __init__(self, groups, count, balanced, seed):
        self.random = np.random.default_rng(seed)
        self.count = min(count, len(groups))
        if balanced:
            self.pools = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
        else:
            self.pools = [np.arange(len(groups))]
        self.orders = [self.random.permutation(pool) for pool in self.pools]
        self.positions = [0] * len(self.pools)
        self.next_pool = 0

    def draw(self, pool):
        if self.positions[pool] == len(self.orders[pool]):
            self.orders[pool] = self.random.permutation(self.pools[pool])
            self.positions[pool] = 0
        self.positions[pool] += 1
        return int(self.orders[pool][self.positions[pool] - 1])

    def next(self):
        items = []
        while len(items) < self.count:
            pool = self.next_pool
            self.next_pool = (self.next_pool + 1) % len(self.pools)
            item = self.draw(pool)
            # A pool smaller than the request wraps; its repeats are skipped.
            if item not in items:
                items.append(item)
        return items


def accumulate_errors(error_sum, coverage_sum, gaussian_ids, pixel_ids, weights, pixel_error, pixel_valid):
    """Spread each valid pixel's error over its contributors by their compositing weights,
    normalized to sum to 1 per pixel.

    `pixel_ids` must hold every contributor of the pixels it names, so each
    pixel's total is complete. Returns the contributors of valid pixels.
    """
    import torch

    keep = pixel_valid[pixel_ids] & (weights > 0)
    gaussian_ids, pixel_ids, weights = gaussian_ids[keep], pixel_ids[keep], weights[keep]
    if len(pixel_ids):
        totals = torch.zeros(pixel_valid.numel(), device=weights.device).index_add_(0, pixel_ids, weights)
        weights = weights / totals[pixel_ids]
        error_sum.index_add_(0, gaussian_ids, weights * pixel_error[pixel_ids])
        coverage_sum.index_add_(0, gaussian_ids, weights)
    return gaussian_ids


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
    """Takes over MCMCStrategy's _relocate_gs and _add_new_gs on one runner."""

    def __init__(self, runner, parameters):
        self.runner, self.parameters = runner, parameters
        self.strategy = runner.cfg.strategy
        dataset = runner.trainset
        all_groups = observation_groups(dataset.parser)
        self.groups = all_groups[dataset.indices]
        self.group_names = sorted(set(self.groups))
        if len(self.group_names) > MAXIMUM_GROUPS:
            raise ValueError(f"error-aware MCMC supports at most {MAXIMUM_GROUPS} observation groups")
        self.views = ScoringViews(self.groups, parameters.mcmc_error_scoring_views,
                                  parameters.mcmc_error_balanced_views, parameters.random_seed)
        self.output_dir = Path(runner.cfg.result_dir) / "error_aware_mcmc"
        self.next_diagnostic_step = parameters.mcmc_error_warmup_iter
        self.step = None
        self.event = None
        # Per-Gaussian error and coverage sums, decayed at each scored event and kept
        # aligned with the rows through relocation and addition.
        self.error_sum = self.coverage_sum = None
        print("Error-aware MCMC scoring-view groups: " + ", ".join(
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
                base.step_post_backward(strategy, params=params, optimizers=optimizers, state=state,
                                        step=step, info=info, lr=lr, scene=scene)
            finally:
                refinement.event = None

        strategy.__class__ = type(base.__name__, (base,), {
            "__module__": base.__module__, "__qualname__": base.__qualname__,
            "step_post_backward": step_post_backward,
            "_relocate_gs": lambda strategy, *args, **kwargs: refinement.relocate_gs(*args, **kwargs),
            "_add_new_gs": lambda strategy, *args, **kwargs: refinement.add_new_gs(*args, **kwargs),
        })

    def scoring_input(self, item):
        """(ground truth [H, W, 3] in [0, 1], camera-to-world [1, 4, 4], intrinsics [1, 3, 3],
        valid pixels [H, W]) at the scoring resolution."""
        import torch
        import torch.nn.functional as functional

        runner, device = self.runner, self.runner.device
        dataset = runner.trainset
        data = dataset[item]
        if getattr(dataset, "encoded_images", None) is not None:
            import torchvision
            image = torchvision.io.decode_jpeg(dataset.encoded_images[item],
                                               mode=torchvision.io.ImageReadMode.RGB, device=device)
            image = image.permute(1, 2, 0)
        else:
            image = data["image"]
        truth = image.to(device).float() / 255.0
        height, width = truth.shape[:2]
        valid = data["mask"].to(device) if "mask" in data else torch.ones(height, width, dtype=torch.bool,
                                                                         device=device)
        intrinsics = data["K"].to(device)[None]
        camera_to_world = data["camtoworld"].to(device)[None]
        if runner.cfg.pose_opt:
            camera_to_world = runner.pose_adjust(camera_to_world, torch.tensor([item], device=device))
        factor = min(1.0, self.parameters.mcmc_error_scoring_resolution / max(width, height))
        if factor < 1:
            size = (max(1, round(height * factor)), max(1, round(width * factor)))
            truth = functional.interpolate(truth.permute(2, 0, 1)[None], size=size,
                                           mode="area")[0].permute(1, 2, 0)
            # Only pixels whose whole footprint is valid stay valid.
            valid = functional.interpolate(valid.float()[None, None], size=size, mode="area")[0, 0] >= 1
            intrinsics = intrinsics.clone()
            intrinsics[:, 0] *= size[1] / width
            intrinsics[:, 1] *= size[0] / height
        return truth, camera_to_world, intrinsics, valid

    def score(self, params):
        import torch

        runner, configuration = self.runner, self.runner.cfg
        device = params["means"].device
        count = len(params["means"])
        if self.error_sum is None:
            self.error_sum = torch.zeros(count, device=device)
            self.coverage_sum = torch.zeros(count, device=device)
        if len(self.error_sum) != count:
            raise RuntimeError("error-aware MCMC sums no longer match the Gaussians")
        self.error_sum.mul_(self.parameters.mcmc_error_decay)
        self.coverage_sum.mul_(self.parameters.mcmc_error_decay)
        group_bits = torch.zeros(count, dtype=torch.uint8, device=device)
        sh_degree = min(self.step // configuration.sh_degree_interval, configuration.sh_degree)
        rasterize = projection_rasterizer(params, configuration)
        items = self.views.next()
        diagnostic = None
        for item in items:
            truth, camera_to_world, intrinsics, valid = self.scoring_input(item)
            height, width = truth.shape[:2]
            render, _, metadata = runner.rasterize_splats(
                camtoworlds=camera_to_world, Ks=intrinsics, width=width, height=height,
                sh_degree=sh_degree, near_plane=configuration.near_plane,
                far_plane=configuration.far_plane, image_ids=torch.tensor([item], device=device),
                render_mode="RGB",
            )
            render = render[0, ..., :3]
            pixel_error = (render - truth).abs().mean(dim=-1).reshape(-1)
            pixel_valid = valid.reshape(-1) & torch.isfinite(pixel_error)
            bit = 1 << self.group_names.index(self.groups[item])
            diagnosing = diagnostic is None and self.step >= self.next_diagnostic_step
            contributor_counts = torch.zeros(height * width, dtype=torch.int64, device=device) \
                if diagnosing else None
            view_matrix = torch.linalg.inv(camera_to_world)
            regions = contributors(rasterize, view_matrix, intrinsics, width, height, metadata=metadata,
                                   maximum_hits=MAXIMUM_REGION_HITS, blend_weights=True)
            # The generator alone holds the view's projection, so subdividing can free it.
            del metadata
            for gaussian_ids, pixel_ids, weights in regions:
                seen = accumulate_errors(self.error_sum, self.coverage_sum, gaussian_ids, pixel_ids, weights,
                                         pixel_error, pixel_valid)
                group_bits[seen] |= bit
                if diagnosing:
                    contributor_counts.add_(torch.bincount(pixel_ids, minlength=height * width))
            if diagnosing:
                diagnostic = dict(name=self.image_name(item), truth=truth, render=render,
                                  error=(pixel_error * pixel_valid).reshape(height, width),
                                  counts=contributor_counts.reshape(height, width),
                                  view_matrix=view_matrix, intrinsics=intrinsics)
        score, statistics = error_scores(self.error_sum, self.coverage_sum, self.parameters.mcmc_error_coverage_tau)
        statistics.update(event_observed_fraction=float((group_bits > 0).float().mean()),
                          scoring_views=[self.image_name(item) for item in items],
                          scoring_groups=[self.groups[item] for item in items])
        if diagnostic is not None:
            self.next_diagnostic_step = self.step + DIAGNOSTIC_INTERVAL
            self.save_scoring_diagnostic(diagnostic, score, rasterize)
        return score, group_bits, statistics, diagnostic

    def save_scoring_diagnostic(self, diagnostic, score, rasterize):
        import torch

        self.output_dir.mkdir(parents=True, exist_ok=True)
        prefix = self.output_dir / f"step{self.step:06d}"
        save_rgb(f"{prefix}_ground_truth.png", diagnostic["truth"])
        save_rgb(f"{prefix}_render.png", diagnostic["render"])
        save_heatmap(f"{prefix}_rgb_residual.png", diagnostic["error"],
                     torch.quantile(diagnostic["error"].reshape(-1)[::7], 0.99).item())
        if score is not None:
            height, width = diagnostic["error"].shape
            image, _ = rasterize(diagnostic["view_matrix"], diagnostic["intrinsics"], width, height,
                                 colors=score[:, None].expand(-1, 3).contiguous())
            save_heatmap(f"{prefix}_error_score.png", image[0, ..., 0], 1.0)

    def save_density_diagnostic(self, diagnostic, params):
        import torch

        height, width = diagnostic["counts"].shape
        counts = torch.zeros(height * width, dtype=torch.int64, device=params["means"].device)
        rasterize = projection_rasterizer(params, self.runner.cfg)
        for _, pixel_ids in contributors(rasterize, diagnostic["view_matrix"], diagnostic["intrinsics"],
                                         width, height, maximum_hits=MAXIMUM_REGION_HITS):
            counts.add_(torch.bincount(pixel_ids, minlength=height * width))
        counts = counts.reshape(height, width)
        maximum = float(torch.maximum(counts.max(), diagnostic["counts"].max()))
        prefix = self.output_dir / f"step{self.step:06d}"
        save_heatmap(f"{prefix}_contributors_before.png", diagnostic["counts"], maximum)
        save_heatmap(f"{prefix}_contributors_after.png", counts, maximum)
        return {"diagnostic_view": diagnostic["name"],
                "diagnostic_contributors_before": int(diagnostic["counts"].sum()),
                "diagnostic_contributors_after": int(counts.sum()),
                "diagnostic_contributor_scale": maximum}

    def forget(self, rows, count=None):
        """Drop the sums of rows whose Gaussians changed, and extend them to `count` rows."""
        import torch

        if self.error_sum is None:
            return
        self.error_sum[rows] = 0
        self.coverage_sum[rows] = 0
        if count is not None and count > len(self.error_sum):
            padding = torch.zeros(count - len(self.error_sum), device=self.error_sum.device)
            self.error_sum = torch.cat([self.error_sum, padding])
            self.coverage_sum = torch.cat([self.coverage_sum, padding])

    def relocate_gs(self, params, optimizers, binoms, scene=None):
        # After the warm-up every mutation goes through the ports, which match upstream with
        # opacity weights, so the persistent sums can follow the rows.
        import torch

        if self.step < self.parameters.mcmc_error_warmup_iter:
            return self.original_relocate(params, optimizers, binoms, scene=scene)
        with torch.no_grad():
            opacity = torch.sigmoid(params["opacities"].flatten())
            dead_mask = opacity <= self.strategy.min_opacity
            dead_count = int(dead_mask.sum())
            count = len(params["means"])
            score = group_bits = record = diagnostic = None
            if ((self.parameters.mcmc_error_relocate and dead_count)
                    or (self.parameters.mcmc_error_add and added_count(self.strategy, count))):
                memory_before = torch.cuda.memory_allocated() / 2**30
                peak_before = torch.cuda.max_memory_allocated() / 2**30
                start = time.monotonic()
                score, group_bits, statistics, diagnostic = self.score(params)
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
            self.event = {"score": score, "group_bits": group_bits, "record": record,
                          "diagnostic": diagnostic, "start": time.monotonic()}
            if not dead_count or dead_count == count:
                return 0
            alive = ~dead_mask
            alive_opacity = opacity[alive]
            alive_score = score[alive] if score is not None else None
            weights = (target_weights(alive_opacity, alive_score, self.parameters.mcmc_error_mix)
                       if alive_score is not None and self.parameters.mcmc_error_relocate else alive_opacity)
            dead_indices, sampled_indices = relocate(params, optimizers, dead_mask, binoms,
                                                     self.strategy.min_opacity, weights, scene=scene)
            self.forget(torch.cat([dead_indices, sampled_indices]))
            if record is not None:
                record["relocated"] = dead_count
                record["relocation_targets"] = target_statistics(sampled_indices, score, opacity, group_bits,
                                                                  self.group_names)
                if alive_score is not None:
                    record["relocation_candidates_mean_error_score"] = float(alive_score.mean())
            if score is not None:
                # The moved rows and their changed parents are unknown again for the addition.
                score[dead_indices] = record["prior_score"]
                score[sampled_indices] = record["prior_score"]
                group_bits[dead_indices] = 0
            return dead_count

    def add_new_gs(self, params, optimizers, binoms, scene=None):
        import torch

        if self.step < self.parameters.mcmc_error_warmup_iter:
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
                self.forget(sampled_indices, len(params["means"]))
                if record is not None:
                    record["addition_targets"] = target_statistics(sampled_indices, score, opacity,
                                                                   event["group_bits"], self.group_names)
                    if score is not None:
                        record["addition_candidates_mean_error_score"] = float(score.mean())
            if record is None:
                return add_count
            record["added"] = add_count
            torch.cuda.synchronize()
            record["mutation_seconds"] = round(time.monotonic() - event["start"], 3)
            record["peak_after_event_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if event["diagnostic"] is not None:
                del event["score"], event["group_bits"], score
                record.update(self.save_density_diagnostic(event["diagnostic"], params))
            self.write(record)
            return add_count

    def write(self, record):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record)
        with (self.output_dir / "events.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(f"Error-aware MCMC: {json.dumps({key: record[key] for key in record if key in SUMMARY_KEYS})}",
              flush=True)


def attach_error_aware_mcmc(trainer, parameters):
    runner_class = trainer["Runner"]
    original_init = runner_class.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        validate_error_aware_configuration(self.cfg, self.world_size)
        ErrorAwareRefinement(self, parameters).attach()

    runner_class.__init__ = __init__
