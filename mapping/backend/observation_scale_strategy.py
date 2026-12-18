"""MCMC whose relocation favours Gaussians seen from close (doc/observation_scale_mcmc.md).

The close score lives in the GaussianScene's per-Gaussian signal, which
gsplat's own relocate and sample_add callbacks copy from parent to child.
"""

import csv
import json
import math
import resource
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from gsplat.relocation import compute_relocation
from gsplat.strategy import MCMCStrategy
from gsplat.strategy.ops import _multinomial_sample, _update_param_with_optimizer

from mapping.backend.observation_scale_mcmc import (
    DIAGNOSTICS_NAME,
    REFRESH_LOG_NAME,
    RELOCATION_LOG_NAME,
    VIEW_DEPTHS_NAME,
    observation_scale_prior,
    relocation_weights,
    validate_observation_scale_configuration,
    view_depths,
)
from mapping.backend.world_frame import similarity_scale

CLOSE_SCORE = "observation_close_score"
# Largest sqrt(fx * fy) / depth among the training views a Gaussian contributed to since the last refresh.
WINDOW_SCALE = "observation_window_scale"
HISTOGRAM_BINS = 10


@torch.no_grad()
def weighted_relocate(params, optimizers, mask, binoms, opacities, weights, min_opacity, scene):
    """gsplat.strategy.ops.relocate with the parents drawn by `weights` instead of
    `opacities`, the sigmoid of params["opacities"]. Returns the parents."""
    dead_indices = mask.nonzero(as_tuple=True)[0]
    alive_indices = (~mask).nonzero(as_tuple=True)[0]
    sampled_idxs = alive_indices[
        _multinomial_sample(weights[alive_indices], len(dead_indices), replacement=True)]
    new_opacities, new_scales = compute_relocation(
        opacities=opacities[sampled_idxs],
        scales=torch.exp(params["scales"][sampled_idxs]),
        ratios=torch.bincount(sampled_idxs)[sampled_idxs] + 1,
        binoms=binoms,
        min_opacity=min_opacity,
    )

    def param_fn(name, p):
        if name == "opacities":
            p[sampled_idxs] = torch.logit(new_opacities)
        elif name == "scales":
            p[sampled_idxs] = torch.log(new_scales)
        p[dead_indices] = p[sampled_idxs]
        return torch.nn.Parameter(p, requires_grad=p.requires_grad)

    def optimizer_fn(key, v):
        v[sampled_idxs] = 0
        return v

    _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)
    scene.on_relocate(dead_indices, sampled_idxs)
    return sampled_idxs


def histogram(scores):
    return torch.histc(scores.float(), bins=HISTOGRAM_BINS, min=0, max=1)


@torch.no_grad()
def contributed_scales(info, count):
    """Each Gaussian's largest sqrt(fx * fy) / depth over the rendered cameras it
    contributed a pixel to, 0 for none: the projected means' gradient is nonzero
    exactly for the Gaussians that blended into some pixel, which leaves out the
    occluded ones. Needs info["Ks"] and the means2d gradient retained."""
    gradient = info["means2d"].grad
    if gradient is None:
        return torch.zeros(count, device=info["depths"].device)
    intrinsics = info["Ks"].reshape(-1, 3, 3)
    focal = torch.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1])
    contributed = (gradient != 0).any(dim=-1) & (info["depths"] > 0)
    if info["gaussian_ids"] is None:
        depths = info["depths"].reshape(-1, count)
        observed = torch.where(contributed.reshape(-1, count), focal[:, None] / depths, 0.0)
        return observed.amax(dim=0)
    ids = info["gaussian_ids"][contributed]
    observed = focal[info["camera_ids"][contributed]] / info["depths"][contributed]
    return torch.zeros(count, device=observed.device).scatter_reduce_(0, ids, observed, reduce="amax")


@dataclass
class ObservationScaleMCMCStrategy(MCMCStrategy):
    """MCMCStrategy drawing relocation parents by opacity * (1 + strength * close score).

    Addition, the dead criterion, the relocation corrections, and noise are MCMC's own.
    """

    observation_scale_strength: float = 0.5
    # Steps between rescoring from the training views each Gaussian contributed to; 0 never.
    observation_scale_refresh_every: int = 0

    @classmethod
    def from_strategy(cls, strategy, strength, log_path, refresh_every=0, log_scale_bounds=None):
        """`log_scale_bounds`, the prior's (low, high) log scale, maps refreshed scales onto
        the prior's score range; needed when `refresh_every` is set."""
        replacement = cls(**{field.name: getattr(strategy, field.name) for field in fields(strategy)},
                          observation_scale_strength=strength,
                          observation_scale_refresh_every=refresh_every)
        replacement.log_path = Path(log_path)
        replacement.log_scale_bounds = log_scale_bounds
        replacement.current_step = None
        return replacement

    def __getstate__(self):
        # simple_trainer dumps the strategy into cfg.yml: only its fields belong there.
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def step_pre_backward(self, params, optimizers, state, step, info):
        if self.observation_scale_refresh_every and info["means2d"].requires_grad:
            info["means2d"].retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info, lr, scene=None):
        self.current_step = step
        # Before super(): its additions grow the Gaussians past what info covers.
        if self.observation_scale_refresh_every:
            observed = contributed_scales(info, len(params["means"]))
            scene.signal[WINDOW_SCALE] = torch.maximum(scene.signal[WINDOW_SCALE], observed)
            # The data loader shuffles each epoch, so a refresh every epoch's steps has seen every view.
            if (step + 1) % self.observation_scale_refresh_every == 0:
                self._refresh_scores(scene)
        return super().step_post_backward(params=params, optimizers=optimizers, state=state,
                                          step=step, info=info, lr=lr, scene=scene)

    @torch.no_grad()
    def _refresh_scores(self, scene):
        """Rescore the Gaussians seen since the last refresh; unseen ones keep their score."""
        window = scene.signal[WINDOW_SCALE]
        scores = scene.signal[CLOSE_SCORE]
        seen = window > 0
        low, high = self.log_scale_bounds
        refreshed = ((window[seen].log() - low) / (high - low)).clamp(0, 1)
        previous = scores[seen]
        statistics = torch.cat([
            torch.stack([seen.float().mean(), previous.mean(), refreshed.mean(),
                         (refreshed - previous).abs().mean()]).nan_to_num(),
            histogram(refreshed),
        ]).tolist()
        scores[seen] = refreshed
        scene.signal[WINDOW_SCALE] = torch.zeros_like(window)
        record = {
            "step": self.current_step,
            "gaussians": len(scores),
            "seen_fraction": statistics[0],
            "seen_close_score_mean_before": statistics[1],
            "seen_close_score_mean_after": statistics[2],
            "seen_close_score_absolute_change": statistics[3],
            "seen_close_score_histogram": [int(value) for value in statistics[4:]],
        }
        with self.log_path.with_name(REFRESH_LOG_NAME).open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"Observation-scale refresh: {json.dumps(record)}", flush=True)

    @torch.no_grad()
    def _relocate_gs(self, params, optimizers, binoms, scene=None):
        opacities = torch.sigmoid(params["opacities"].flatten())
        dead_mask = opacities <= self.min_opacity
        count = dead_mask.sum().item()
        if count == 0:
            return 0
        scores = scene.signal[CLOSE_SCORE]
        if len(scores) != len(opacities):
            raise RuntimeError(f"{len(scores)} close scores for {len(opacities)} Gaussians")
        weights = relocation_weights(opacities, scores, self.observation_scale_strength)
        eligible = ~dead_mask
        eligible_count = len(opacities) - count
        top = (scores >= 1).float()
        # Exact expectations of a parent's score: upstream draws by opacity, this strategy by weight.
        opacity_draw = opacities * eligible
        weight_draw = weights * eligible
        eligible_statistics = torch.stack([
            (scores * eligible).sum() / eligible_count,
            scores[eligible].median(),
            (top * eligible).sum() / eligible_count,
            scores.masked_fill(dead_mask, 0).max(),
            (opacity_draw * scores).sum() / opacity_draw.sum(),
            (opacity_draw * top).sum() / opacity_draw.sum(),
            (weight_draw * scores).sum() / weight_draw.sum(),
            (weight_draw * top).sum() / weight_draw.sum(),
        ])
        synchronize = torch.cuda.synchronize if opacities.is_cuda else (lambda: None)
        synchronize()
        start = time.monotonic()
        parents = weighted_relocate(params, optimizers, dead_mask, binoms, opacities, weights,
                                    self.min_opacity, scene)
        synchronize()
        seconds = time.monotonic() - start
        sampled = scores[parents]
        statistics = torch.cat([
            eligible_statistics,
            torch.stack([sampled.mean(), (sampled >= 1).float().mean(), opacities[parents].mean()]),
            histogram(sampled), histogram(scores),
        ]).tolist()
        (eligible_mean, eligible_median, eligible_top, eligible_max, opacity_mean, opacity_top,
         weight_mean, weight_top, sampled_mean, sampled_top, sampled_opacity) = statistics[:11]
        record = {
            "step": self.current_step,
            "relocated": count,
            "gaussians": len(opacities),
            "eligible_close_score_mean": eligible_mean,
            "eligible_close_score_median": eligible_median,
            "eligible_top_decile_fraction": eligible_top,
            "opacity_drawn_close_score_mean": opacity_mean,
            "opacity_drawn_top_decile_fraction": opacity_top,
            "weight_drawn_close_score_mean": weight_mean,
            "weight_drawn_top_decile_fraction": weight_top,
            "sampled_close_score_mean": sampled_mean,
            "sampled_top_decile_fraction": sampled_top,
            "sampled_opacity_mean": sampled_opacity,
            "maximum_weight_multiplier": 1 + self.observation_scale_strength * eligible_max,
            "unique_parents": torch.unique(parents).numel(),
            "sampled_close_score_histogram": [int(value) for value in statistics[11:11 + HISTOGRAM_BINS]],
            "population_close_score_histogram": [int(value) for value in statistics[11 + HISTOGRAM_BINS:]],
            "seconds": round(seconds, 4),
        }
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"Observation-scale relocation: {json.dumps(record)}", flush=True)
        return count


def peak_memory_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def with_intrinsics(rasterize_splats):
    """Runner.rasterize_splats that also returns its Ks in info, for the refresh's focal lengths."""
    def rasterize(self, camtoworlds, Ks, *args, **kwargs):
        colors, alphas, info = rasterize_splats(self, camtoworlds, Ks, *args, **kwargs)
        info["Ks"] = Ks
        return colors, alphas, info

    return rasterize


def attach_observation_scale(trainer, parameters, diagnostics_only=False):
    """Score the initial Gaussians once the Runner builds them and swap in the weighted
    strategy; with `diagnostics_only`, exit after writing the diagnostics."""
    runner_class = trainer["Runner"]
    original_init = runner_class.__init__
    # On the class: the Runner's Stage keeps the bound method it is built with.
    runner_class.rasterize_splats = with_intrinsics(runner_class.rasterize_splats)

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        configuration = self.cfg
        validate_observation_scale_configuration(configuration, self.world_size)
        means = self.splats["means"].detach().cpu().numpy()
        if not np.array_equal(means, np.asarray(self.parser.points, dtype=np.float32)):
            raise RuntimeError("the initial Gaussians are not parser.points in order")
        world_scale = similarity_scale(self.parser.transform)
        peak_before = peak_memory_bytes()
        scores, diagnostics = observation_scale_prior(
            self.parser, self.trainset.indices, means,
            parameters.mcmc_observation_scale_candidate_groups, world_scale,
            configuration.near_plane, configuration.far_plane)
        diagnostics["peak_cpu_memory_increase_bytes"] = peak_memory_bytes() - peak_before
        diagnostics["strength"] = parameters.mcmc_observation_scale_strength
        refresh_every = (math.ceil(len(self.trainset) / configuration.batch_size)
                         if parameters.mcmc_observation_scale_refresh else 0)
        diagnostics["refresh_every"] = refresh_every
        result_dir = Path(configuration.result_dir)
        with (result_dir / VIEW_DEPTHS_NAME).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "median_depth"])
            for name, depth in view_depths(self.parser, world_scale).items():
                writer.writerow([name, f"{depth:.6g}"])
        if scores is not None:
            self.scene.signal[CLOSE_SCORE] = torch.from_numpy(scores).to(self.device)
            diagnostics["gpu_memory_bytes"] = scores.nbytes
        (result_dir / DIAGNOSTICS_NAME).write_text(json.dumps(diagnostics, indent=2) + "\n")
        print(f"Observation-scale prior: {json.dumps(diagnostics)}", flush=True)
        if diagnostics_only:
            raise SystemExit(0)
        if scores is None:
            print("Observation-scale prior: too little spread in observation scale; "
                  "training with unweighted MCMC", flush=True)
            return
        # The strategy appends: a rerun in the same directory starts its logs afresh.
        for name in (RELOCATION_LOG_NAME, REFRESH_LOG_NAME):
            (result_dir / name).unlink(missing_ok=True)
        configuration.strategy = ObservationScaleMCMCStrategy.from_strategy(
            configuration.strategy, parameters.mcmc_observation_scale_strength,
            result_dir / RELOCATION_LOG_NAME, refresh_every, diagnostics["log_scale_bounds"])
        if refresh_every:
            self.scene.signal[WINDOW_SCALE] = torch.zeros(len(scores), device=self.device)

    runner_class.__init__ = __init__
