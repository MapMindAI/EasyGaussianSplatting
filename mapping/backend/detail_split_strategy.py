"""MCMC that splits detailed Gaussians into part of its dead rows (doc/local_gsplat_training.md)."""

from dataclasses import dataclass, fields

import torch
from gsplat.strategy import MCMCStrategy
from gsplat.strategy.ops import relocate

from mapping.backend.detail_split import (
    CHILD_OPACITY,
    SignalSums,
    long_axis_split,
    observed_signals,
    split_scores,
    validate_detail_split_configuration,
)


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
        return replacement

    def __getstate__(self):
        # simple_trainer dumps the strategy into cfg.yml: only its fields belong there.
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def step_post_backward(self, params, optimizers, state, step, info, lr, scene=None):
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
        score, _ = split_scores(self.sums, self.detail_split_min_radius, self.detail_split_max_radius,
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
    configuration.strategy = DetailSplitMCMCStrategy.from_strategy(configuration.strategy, parameters)
    runner_class = trainer["Runner"]
    original_init = runner_class.__init__
    # On the class: the Runner's Stage keeps the bound method it is built with.
    runner_class.rasterize_splats = with_intrinsics(runner_class.rasterize_splats)
    rasterization = trainer["rasterization"]
    trainer["rasterization"] = lambda *args, **kwargs: rasterization(*args, **{**kwargs, "absgrad": True})

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        validate_detail_split_configuration(self.cfg, self.world_size)

    runner_class.__init__ = __init__
