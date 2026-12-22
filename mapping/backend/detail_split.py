"""Detail-aware splitting settings, checked without torch (doc/local_gsplat_training.md)."""

from common.proto import gsplat_pb2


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
