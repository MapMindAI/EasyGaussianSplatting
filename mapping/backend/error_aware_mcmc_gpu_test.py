"""Run in the gsplat GPU image; the slim CI image skips this module."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA gsplat")

from gsplat_server.parameters import load_default_parameters
from mapping.backend import error_aware_mcmc
from mapping.backend.error_aware_mcmc import (
    ErrorAwareRefinement,
    attach_error_aware_mcmc,
    relocate,
    sample_add,
    target_weights,
)

SIZE = 64
SH_C0 = 0.28209479177387814
# Camera 0 sees the grid from 4 units away, camera 1 from 8.
CAMERA_DEPTHS = (4.0, 8.0)
# Rows each camera masks from; the grid's last two rows fall entirely inside.
MASKED_FROM_ROW = (48, 40)


def grid():
    coordinates = torch.arange(16, device="cuda") * 0.25 - 1.875
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    return x.reshape(-1), y.reshape(-1)


def make_splats(colors):
    x, y = grid()
    count = len(x)
    # Four Gaussians hidden behind the grid's centre.
    means = torch.cat([torch.stack([x, y, torch.zeros_like(x)], -1),
                       torch.tensor([[0.0, 0.0, 2.0]] * 4, device="cuda")])
    colors = torch.cat([colors, torch.full((4,), 0.5, device="cuda")])
    quaternions = torch.zeros(count + 4, 4, device="cuda")
    quaternions[:, 0] = 1
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means),
        "scales": torch.nn.Parameter(torch.full((count + 4, 3), float(np.log(0.12)), device="cuda")),
        "quats": torch.nn.Parameter(quaternions),
        "opacities": torch.nn.Parameter(torch.full((count + 4,), 2.0, device="cuda")),
        "sh0": torch.nn.Parameter(((colors - 0.5) / SH_C0)[:, None, None].expand(-1, 1, 3).contiguous()),
        "shN": torch.nn.Parameter(torch.zeros(count + 4, 3, 3, device="cuda")),
    })


def true_colors():
    """Flat grey on the left, a checkerboard the model lacks on the right."""
    x, y = grid()
    index = torch.arange(len(x), device="cuda")
    checker = torch.where((index + index // 16) % 2 == 0, 0.1, 0.9)
    return torch.where(x > 0, checker, torch.full_like(x, 0.5))


def camera(depth):
    camera_to_world = torch.eye(4, device="cuda")
    camera_to_world[2, 3] = -depth
    intrinsics = torch.tensor([[64.0, 0, 32], [0, 64.0, 32], [0, 0, 1]], device="cuda")
    return camera_to_world, intrinsics


def render(splats, camera_to_world, intrinsics, packed, sh_degree=0, **_):
    from gsplat.rendering import rasterization

    return rasterization(
        means=splats["means"], quats=splats["quats"], scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(), colors=torch.cat([splats["sh0"], splats["shN"]], 1),
        viewmats=torch.linalg.inv(camera_to_world), Ks=intrinsics, width=SIZE, height=SIZE,
        sh_degree=sh_degree, packed=packed, near_plane=0.01, far_plane=100,
    )


class Dataset:
    def __init__(self, tmp_path):
        x, y = grid()
        truth = make_splats(true_colors())
        self.parser = SimpleNamespace(
            data_dir=str(tmp_path), image_names=["near.jpg", "far.jpg"],
            camtoworlds=np.stack([camera(depth)[0].cpu().numpy() for depth in CAMERA_DEPTHS]),
            points=truth["means"].detach().cpu().numpy(),
            point_indices={"near.jpg": np.arange(len(x)), "far.jpg": np.arange(len(x))},
        )
        self.indices = np.array([0, 1])
        self.items = []
        with torch.no_grad():
            for depth, masked_from in zip(CAMERA_DEPTHS, MASKED_FROM_ROW):
                camera_to_world, intrinsics = camera(depth)
                image = render(truth, camera_to_world[None], intrinsics[None], packed=False)[0][0]
                mask = torch.ones(SIZE, SIZE, dtype=torch.bool)
                mask[masked_from:] = False
                self.items.append({"image": (image.clamp(0, 1) * 255).round().byte().cpu(),
                                   "K": intrinsics.cpu(), "camtoworld": camera_to_world.cpu(),
                                   "mask": mask})

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        return dict(self.items[item])


def make_runner_class(tmp_path, packed, strategy=None):
    class Runner:
        def __init__(self):
            self.splats = make_splats(torch.full((256,), 0.5, device="cuda"))
            self.optimizers = {name: torch.optim.Adam([value], lr=0.01) for name, value in self.splats.items()}
            self.trainset = Dataset(tmp_path)
            self.device, self.world_size = "cuda", 1
            self.cfg = SimpleNamespace(
                strategy=strategy, packed=packed, near_plane=0.01, far_plane=100,
                camera_model="pinhole", antialiased=False, pose_opt=False, sh_degree=0,
                sh_degree_interval=1000, result_dir=str(tmp_path), patch_size=None,
                with_ut=False, with_eval3d=False, random_bkgd=False, post_processing=None,
            )

        def rasterize_splats(self, camtoworlds, Ks, width, height, **kwargs):
            return render(self.splats, camtoworlds, Ks, self.cfg.packed, kwargs["sh_degree"])

    return Runner


def scoring_parameters():
    parameters = load_default_parameters()
    parameters.mcmc_error_enabled = True
    parameters.mcmc_error_warmup_iter = 2
    parameters.mcmc_error_scoring_views = 2
    parameters.mcmc_error_scoring_resolution = SIZE
    parameters.mcmc_error_coverage_tau = 1
    return parameters


def score(tmp_path, packed):
    refinement = ErrorAwareRefinement(make_runner_class(tmp_path, packed)(), scoring_parameters())
    refinement.step = 100
    with torch.no_grad():
        return refinement.score(refinement.runner.splats), refinement.runner


def test_error_scores_favour_the_under_reconstructed_region(tmp_path, monkeypatch):
    (unpacked, _, statistics, _), runner = score(tmp_path, packed=False)
    (packed, _, _, _), _ = score(tmp_path, packed=True)
    torch.testing.assert_close(packed, unpacked)
    monkeypatch.setattr(error_aware_mcmc, "MAXIMUM_REGION_HITS", 4000)
    (subdivided, _, _, _), _ = score(tmp_path, packed=False)
    torch.testing.assert_close(subdivided, unpacked)

    x, y = grid()
    masked = torch.cat([y > 1.5, torch.zeros(4, dtype=torch.bool, device="cuda")])
    right = torch.cat([x > 0.3, torch.zeros(4, dtype=torch.bool, device="cuda")]) & ~masked
    left = torch.cat([x < -0.3, torch.zeros(4, dtype=torch.bool, device="cuda")]) & ~masked
    assert sorted(statistics["scoring_groups"]) == ["close", "far"]
    # Unseen Gaussians score the prior.
    torch.testing.assert_close(unpacked[masked], torch.full_like(unpacked[masked], statistics["prior_score"]))
    assert unpacked[right].mean() > 3 * unpacked[left].mean()
    opacity = runner.splats["opacities"].sigmoid()
    weights = target_weights(opacity, unpacked, 0.5)
    assert weights[right].sum() > (opacity / opacity.sum())[right].sum() + 0.1


@pytest.mark.parametrize("packed", [False, True])
def test_compositing_weights_sum_to_the_rendered_alpha(packed):
    from mapping.backend.pruning import contributors, projection_rasterizer

    splats = make_splats(true_colors())
    camera_to_world, intrinsics = camera(CAMERA_DEPTHS[0])
    with torch.no_grad():
        _, alpha, _ = render(splats, camera_to_world[None], intrinsics[None], packed=packed)
        rasterize = projection_rasterizer(splats, SimpleNamespace(
            packed=packed, near_plane=0.01, far_plane=100, camera_model="pinhole", antialiased=False))
        total = torch.zeros(SIZE * SIZE, device="cuda")
        for _, pixel_ids, weights in contributors(rasterize, torch.linalg.inv(camera_to_world)[None],
                                                  intrinsics[None], SIZE, SIZE, blend_weights=True):
            total.index_add_(0, pixel_ids, weights)
    torch.testing.assert_close(total, alpha.reshape(-1), atol=1e-3, rtol=0)


def optimized_copy(splats):
    copy = torch.nn.ParameterDict({name: torch.nn.Parameter(value.detach().clone())
                                   for name, value in splats.items()})
    optimizers = {name: torch.optim.Adam([value], lr=0.01) for name, value in copy.items()}
    sum(value.sum() for value in copy.values()).backward()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return copy, optimizers


def test_opacity_weights_reproduce_upstream_relocation_and_addition():
    from gsplat.strategy import MCMCStrategy
    from gsplat.strategy import ops

    splats = make_splats(true_colors())
    with torch.no_grad():
        splats["opacities"][::3] = -10
    binomials = MCMCStrategy().initialize_state()["binoms"].cuda()
    upstream, upstream_optimizers = optimized_copy(splats)
    adapted, adapted_optimizers = optimized_copy(splats)
    dead = upstream["opacities"].sigmoid() <= 0.005

    torch.manual_seed(0)
    ops.relocate(upstream, upstream_optimizers, {}, dead, binomials, 0.005)
    ops.sample_add(upstream, upstream_optimizers, {}, 30, binomials, 0.005)
    torch.manual_seed(0)
    with torch.no_grad():
        dead_indices, parents = relocate(adapted, adapted_optimizers, dead, binomials, 0.005,
                                         adapted["opacities"].sigmoid()[~dead])
        sample_add(adapted, adapted_optimizers, 30, binomials, 0.005, adapted["opacities"].sigmoid())

    assert (~dead[parents]).all() and torch.equal(dead_indices, dead.nonzero()[:, 0])
    for name in splats:
        torch.testing.assert_close(adapted[name], upstream[name])
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(adapted_optimizers[name].state[adapted[name]][key],
                                       upstream_optimizers[name].state[upstream[name]][key])


def test_training_with_error_aware_refinement_stays_finite_and_within_cap(tmp_path):
    from gsplat.strategy import MCMCStrategy

    strategy = MCMCStrategy(cap_max=300, refine_start_iter=0, refine_every=2, refine_stop_iter=100)
    Runner = make_runner_class(tmp_path, packed=False, strategy=strategy)
    parameters = scoring_parameters()
    attach_error_aware_mcmc({"Runner": Runner}, parameters)
    runner = Runner()
    with torch.no_grad():
        runner.splats["opacities"][::5] = -10
    state = strategy.initialize_state()
    for step in range(13):
        item = step % 2
        data = runner.trainset[item]
        image, _, info = runner.rasterize_splats(data["camtoworld"].cuda()[None], data["K"].cuda()[None],
                                                 SIZE, SIZE, sh_degree=0)
        truth = data["image"].cuda().float() / 255
        loss = (image[0] - truth).abs().mean() + 0.01 * runner.splats["opacities"].sigmoid().mean()
        loss.backward()
        for optimizer in runner.optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        assert torch.isfinite(loss)
        strategy.step_post_backward(runner.splats, runner.optimizers, state, step, info, lr=1e-4)

    records = [json.loads(line) for line in
               (tmp_path / "error_aware_mcmc" / "events.jsonl").read_text().splitlines()]
    # Once at cap_max with nothing to relocate, an event needs no scoring and logs nothing.
    assert [record["step"] for record in records][:3] == [2, 4, 6]
    assert not any("fallback" in record for record in records)
    assert records[0]["relocated"] > 0 and records[0]["relocation_targets"]["count"] == records[0]["relocated"]
    assert sum(record["added"] for record in records) == 300 - 260
    assert len(runner.splats["means"]) == strategy.cap_max
    assert (tmp_path / "error_aware_mcmc" / "step000002_error_score.png").exists()
    for name, value in runner.splats.items():
        assert torch.isfinite(value).all()
        state = runner.optimizers[name].state[value]
        assert runner.optimizers[name].param_groups[0]["params"][0] is value
        assert state["exp_avg"].shape == state["exp_avg_sq"].shape == value.shape
