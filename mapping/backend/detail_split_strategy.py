"""MCMC that splits detailed Gaussians into part of its dead rows (doc/detail_split_mcmc.md)."""

import csv
import json
import time
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from gsplat.strategy import MCMCStrategy
from gsplat.strategy.ops import relocate

from mapping.backend.detail_split import (
    CHILD_OPACITY,
    LOG_NAME,
    SIGNALS,
    VIEW_DEPTHS_NAME,
    SignalSums,
    long_axis_split,
    observed_signals,
    split_scores,
    validate_detail_split_configuration,
    view_depths,
)
from mapping.backend.world_frame import similarity_scale


@dataclass
class DetailSplitMCMCStrategy(MCMCStrategy):
    """MCMCStrategy whose refinements first split the highest-scoring Gaussians into a
    fraction of the dead rows, then relocate the rest of them as upstream does.

    Signals accumulate from every training step until refine_stop_iter and
    restart after each refinement, as DefaultStrategy's do.
    """

    detail_split_fraction: float = 0.5
    detail_split_min_radius: float = 4.0
    detail_split_max_radius: float = 0.0
    detail_split_close_weight: float = 1.0
    detail_split_offset: float = 0.45

    @classmethod
    def from_strategy(cls, strategy, parameters, log_path):
        replacement = cls(**{field.name: getattr(strategy, field.name) for field in fields(strategy)},
                          detail_split_fraction=parameters.mcmc_detail_split_fraction,
                          detail_split_min_radius=parameters.mcmc_detail_split_min_radius,
                          detail_split_max_radius=parameters.mcmc_detail_split_max_radius,
                          detail_split_close_weight=parameters.mcmc_detail_split_close_weight,
                          detail_split_offset=parameters.mcmc_detail_split_offset)
        replacement.log_path = Path(log_path)
        replacement.sums = None
        replacement.current_step = None
        return replacement

    def __getstate__(self):
        # simple_trainer dumps the strategy into cfg.yml: only its fields belong there.
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def step_post_backward(self, params, optimizers, state, step, info, lr, scene=None):
        self.current_step = step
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
        start = time.monotonic()
        score, close = split_scores(self.sums, self.detail_split_min_radius, self.detail_split_max_radius,
                                    self.detail_split_close_weight)
        # A child below min_opacity would be dead at once.
        eligible = (score > 0) & (opacities * CHILD_OPACITY > self.min_opacity)
        eligible_count = int(eligible.sum())
        split_count = min(int(self.detail_split_fraction * dead_count), eligible_count)
        record = {"step": self.current_step, "gaussians": len(opacities), "dead": dead_count,
                  "observed": int((self.sums.observations > 0).sum()), "eligible": eligible_count,
                  "split": split_count}
        if split_count:
            parents = torch.topk(score.masked_fill(~eligible, -1), split_count, sorted=False).indices
            slots = dead.nonzero(as_tuple=True)[0][:split_count]
            record.update(self.selection_statistics(params, opacities, score, close, eligible, parents))
            long_axis_split(params, optimizers, parents, slots, self.detail_split_offset, scene)
            dead[slots] = False
        relocated = dead_count - split_count
        if relocated:
            relocate(params=params, optimizers=optimizers, state={}, mask=dead, binoms=binoms,
                     min_opacity=self.min_opacity, scene=scene)
        if opacities.is_cuda:
            torch.cuda.synchronize()
        record.update(relocated=relocated, seconds=round(time.monotonic() - start, 4))
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"Detail-aware split: {json.dumps(record)}", flush=True)
        return relocated

    def selection_statistics(self, params, opacities, score, close, eligible, parents):
        """Mean signals of the eligible Gaussians and of the split parents, in one readback."""
        gradient, radius = self.sums.means()
        largest_scale = params["scales"].amax(dim=-1).exp()
        values = (score, gradient, radius, close, opacities, largest_scale)
        means = torch.stack([value[eligible].mean() for value in values]
                            + [value[parents].mean() for value in values]).tolist()
        return {**{f"eligible_{name}": mean for name, mean in zip(SIGNALS, means)},
                **{f"split_{name}": mean for name, mean in zip(SIGNALS, means[len(SIGNALS):])}}

    def _add_new_gs(self, params, optimizers, binoms, scene=None):
        added = super()._add_new_gs(params, optimizers, binoms, scene=scene)
        # The refinement's last mutation: the next interval starts its own sums.
        self.sums = None
        return added


def with_intrinsics(rasterize_splats):
    """Runner.rasterize_splats that also returns its Ks in info, for the observation scale."""
    def rasterize(self, camtoworlds, Ks, *args, **kwargs):
        colors, alphas, info = rasterize_splats(self, camtoworlds, Ks, *args, **kwargs)
        info["Ks"] = Ks
        return colors, alphas, info

    return rasterize


def attach_detail_split(trainer, configuration, parameters):
    """Swap in the splitting strategy before the Runner is built, and rasterize with
    absolute gradients, which simple_trainer only requests for DefaultStrategy."""
    log_path = Path(configuration.result_dir) / LOG_NAME
    # The strategy appends: a rerun in the same directory starts its log afresh.
    log_path.unlink(missing_ok=True)
    configuration.strategy = DetailSplitMCMCStrategy.from_strategy(configuration.strategy, parameters, log_path)
    runner_class = trainer["Runner"]
    original_init = runner_class.__init__
    # On the class: the Runner's Stage keeps the bound method it is built with.
    runner_class.rasterize_splats = with_intrinsics(runner_class.rasterize_splats)
    rasterization = trainer["rasterization"]
    trainer["rasterization"] = lambda *args, **kwargs: rasterization(*args, **{**kwargs, "absgrad": True})

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        validate_detail_split_configuration(self.cfg, self.world_size)
        with (Path(self.cfg.result_dir) / VIEW_DEPTHS_NAME).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "median_depth"])
            for name, depth in view_depths(self.parser, similarity_scale(self.parser.transform)).items():
                writer.writerow([name, f"{depth:.6g}"])

    runner_class.__init__ = __init__
