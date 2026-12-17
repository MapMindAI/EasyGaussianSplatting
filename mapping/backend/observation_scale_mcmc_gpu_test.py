"""Run in the gsplat GPU image; the slim CI image skips this module."""

import json
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA gsplat")

from gsplat_server.parameters import load_default_parameters  # noqa: E402
from mapping.backend.observation_scale_mcmc import (  # noqa: E402
    capture_groups,
    close_scores,
    closest_observations,
)
from mapping.backend.observation_scale_mcmc_test import cube_poses, make_cameras, make_parser  # noqa: E402

POSITIONS = [(0, 0, 0), (30, 0, 0), (0, 30, 0), (30, 30, 0)]


def synthetic_scene():
    """Close and far Gaussians around four cube-face capture positions, a band of
    Gaussians seen only obliquely, and some nobody sees within one lookup."""
    rng = np.random.default_rng(0)
    cameras = make_cameras(cube_poses(POSITIONS))
    labels = capture_groups(cameras.centres, 1e-4)
    directions = rng.normal(size=(4000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    close = np.array(POSITIONS)[rng.integers(0, 4, 2000)] + 3 * directions[:2000]
    far = np.array(POSITIONS)[rng.integers(0, 4, 2000)] + 60 * directions[2000:]
    oblique = np.column_stack([rng.uniform(-5, 35, 500), rng.uniform(-5, 35, 500), np.full(500, 8.0)])
    points = np.concatenate([close, far, oblique]).astype(np.float32)
    scale, _, _ = closest_observations(points, cameras, labels, 8)
    scores, _, _ = close_scores(scale)
    return cameras, points, scores, np.r_[np.ones(2000), np.zeros(2500)].astype(bool)


def make_splats(points, opacity=0.5):
    count = len(points)
    quaternions = torch.zeros(count, 4, device="cuda")
    quaternions[:, 0] = 1
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(points).cuda()),
        "scales": torch.nn.Parameter(torch.full((count, 3), -1.0, device="cuda")),
        "quats": torch.nn.Parameter(quaternions),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((count,), opacity, device="cuda"))),
        "sh0": torch.nn.Parameter(torch.rand(count, 1, 3, device="cuda")),
        "shN": torch.nn.Parameter(torch.zeros(count, 3, 3, device="cuda")),
    })


def make_model(points, scores, opacity=0.5):
    from gsplat.scene import GaussianScene

    from mapping.backend.observation_scale_strategy import CLOSE_SCORE

    scene = GaussianScene.from_splats(make_splats(points, opacity), id="scene")
    scene.signal[CLOSE_SCORE] = torch.from_numpy(scores).cuda()
    optimizers = {name: torch.optim.Adam([value], lr=0.01) for name, value in scene.splats.items()}
    return scene, optimizers


def take_adam_step(splats, optimizers):
    loss = sum(value.square().sum() for value in splats.values())
    loss.backward()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad()


def test_synthetic_scene_scores_close_gaussians_higher():
    _, _, scores, close = synthetic_scene()
    assert scores[close].mean() > scores[~close].mean() + 0.3


def test_zero_strength_relocation_matches_upstream_draw_for_draw():
    from gsplat.strategy import MCMCStrategy
    from gsplat.strategy.ops import relocate

    from mapping.backend.observation_scale_strategy import CLOSE_SCORE, weighted_relocate

    _, points, scores, _ = synthetic_scene()
    binoms = MCMCStrategy().initialize_state()["binoms"].cuda()
    models = []
    for relocate_with_prior in (False, True):
        torch.manual_seed(1)
        scene, optimizers = make_model(points, scores)
        take_adam_step(scene.splats, optimizers)
        with torch.no_grad():
            scene.splats["opacities"][::7] = -10
        torch.manual_seed(5)
        opacities = torch.sigmoid(scene.splats["opacities"])
        mask = opacities <= 0.005
        if relocate_with_prior:
            weights = opacities * (1 + 0.0 * scene.signal[CLOSE_SCORE])
            weighted_relocate(scene.splats, optimizers, mask, binoms, opacities, weights, 0.005, scene)
        else:
            relocate(scene.splats, optimizers, {}, mask, binoms, 0.005, scene=scene)
        models.append((scene, optimizers))
    (upstream, upstream_optimizers), (ours, our_optimizers) = models
    for name in upstream.splats:
        torch.testing.assert_close(ours.splats[name], upstream.splats[name], rtol=0, atol=0)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(our_optimizers[name].state[ours.splats[name]][key],
                                       upstream_optimizers[name].state[upstream.splats[name]][key],
                                       rtol=0, atol=0)


def sampled_close_fraction(strength):
    from gsplat.strategy import MCMCStrategy

    from mapping.backend.observation_scale_strategy import CLOSE_SCORE, weighted_relocate

    _, points, scores, _ = synthetic_scene()
    scene, optimizers = make_model(points, scores)
    mask = torch.zeros(len(points), dtype=torch.bool, device="cuda")
    mask[::5] = True
    torch.manual_seed(0)
    opacities = torch.sigmoid(scene.splats["opacities"])
    scores = scene.signal[CLOSE_SCORE].clone()
    binoms = MCMCStrategy().initialize_state()["binoms"].cuda()
    parents = weighted_relocate(scene.splats, optimizers, mask, binoms, opacities,
                                opacities * (1 + strength * scores), 0.005, scene)
    return (scores[parents] >= 0.5).float().mean().item()


def test_the_prior_draws_more_close_parents():
    baseline, half, full = (sampled_close_fraction(strength) for strength in (0.0, 0.5, 1.0))
    assert baseline < half < full


def test_relocated_and_added_gaussians_inherit_parent_scores():
    from gsplat.strategy import MCMCStrategy

    from mapping.backend.observation_scale_strategy import CLOSE_SCORE, ObservationScaleMCMCStrategy

    _, points, scores, _ = synthetic_scene()
    scene, optimizers = make_model(points, scores)
    # Distinct scores identify each Gaussian's parent after the copies.
    identities = torch.arange(len(points), device="cuda", dtype=torch.float32)
    scene.signal["identity"] = identities.clone()
    strategy = ObservationScaleMCMCStrategy.from_strategy(
        MCMCStrategy(cap_max=len(points) + 400, refine_start_iter=0, refine_every=1, noise_lr=0),
        1.0, "/dev/null")
    state = strategy.initialize_state()
    dead = torch.zeros(len(points), dtype=torch.bool, device="cuda")
    dead[::9] = True
    with torch.no_grad():
        scene.splats["opacities"][dead] = -10
    torch.manual_seed(0)
    take_adam_step(scene.splats, optimizers)
    strategy.step_post_backward(scene.splats, optimizers, state, step=1, info={}, lr=0.0, scene=scene)

    count = len(scene.splats["means"])
    assert count == len(points) + 225
    parent = scene.signal["identity"].long()
    original = torch.from_numpy(scores).cuda()
    torch.testing.assert_close(scene.signal[CLOSE_SCORE], original[parent])
    torch.testing.assert_close(scene.splats["sh0"], scene.splats["sh0"][parent])
    assert not dead[parent].any(), "a relocated or added Gaussian kept a dead parent"
    assert (parent[:len(points)][dead] != identities[dead].long()).all()
    for name, value in scene.splats.items():
        assert len(value) == count
        assert optimizers[name].state[value]["exp_avg"].shape == value.shape
    assert all(len(value) == count for value in scene.signal.values())
    assert len(scene.component_index) == count


def test_repeated_refinement_keeps_state_aligned_and_logs_each_relocation(tmp_path):
    from gsplat.strategy import MCMCStrategy

    from mapping.backend.observation_scale_strategy import CLOSE_SCORE, ObservationScaleMCMCStrategy

    _, points, scores, _ = synthetic_scene()
    scene, optimizers = make_model(points, scores)
    log_path = tmp_path / "relocation.jsonl"
    strategy = ObservationScaleMCMCStrategy.from_strategy(
        MCMCStrategy(cap_max=6000, refine_start_iter=0, refine_every=2, refine_stop_iter=40), 0.5, log_path)
    state = strategy.initialize_state()
    for step in range(1, 41):
        with torch.no_grad():
            scene.splats["opacities"][torch.randperm(len(scene.splats["opacities"]), device="cuda")[:50]] = -10
        take_adam_step(scene.splats, optimizers)
        strategy.step_post_backward(scene.splats, optimizers, state, step=step, info={}, lr=1e-4, scene=scene)
        count = len(scene.splats["means"])
        assert len(scene.signal[CLOSE_SCORE]) == count
        assert all(optimizers[name].state[value]["exp_avg"].shape == value.shape
                   for name, value in scene.splats.items())
    assert len(scene.splats["means"]) == 6000
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [record["step"] for record in records] == list(range(2, 40, 2))
    for record in records:
        assert record["relocated"] >= 50 and record["unique_parents"] > 0
        assert 1 <= record["maximum_weight_multiplier"] <= 1.5
        # The weight rises with the score, so drawing by it can only raise the expected score.
        assert record["weight_drawn_close_score_mean"] >= record["opacity_drawn_close_score_mean"] - 1e-6
        assert sum(record["population_close_score_histogram"]) == record["gaussians"]
    assert all(torch.isfinite(value).all() for value in scene.splats.values())


def test_strategy_serializes_only_its_fields(tmp_path):
    import yaml
    from gsplat.strategy import MCMCStrategy

    from mapping.backend.observation_scale_strategy import ObservationScaleMCMCStrategy

    upstream = MCMCStrategy(cap_max=123, refine_every=7)
    strategy = ObservationScaleMCMCStrategy.from_strategy(upstream, 0.25, tmp_path / "log")
    assert isinstance(strategy, MCMCStrategy)
    assert all(getattr(strategy, field.name) == getattr(upstream, field.name) for field in fields(upstream))
    text = yaml.dump({"strategy": strategy})
    assert "observation_scale_strength: 0.25" in text and "log_path" not in text
    loaded = yaml.unsafe_load(text)["strategy"]
    assert loaded.cap_max == 123 and loaded.observation_scale_strength == 0.25


def test_runner_hook_scores_the_initial_gaussians_and_swaps_the_strategy(tmp_path):
    from gsplat.scene import GaussianScene
    from gsplat.strategy import MCMCStrategy

    from mapping.backend.observation_scale_strategy import (
        CLOSE_SCORE, DIAGNOSTICS_NAME, ObservationScaleMCMCStrategy, VIEW_DEPTHS_NAME,
        attach_observation_scale,
    )

    _, points, scores, _ = synthetic_scene()
    poses = cube_poses(POSITIONS)
    parser = make_parser(poses, points, {poses[0][0]: np.arange(10)})
    parser.transform = np.diag([2.0, 2.0, 2.0, 1.0])

    class Runner:
        def __init__(self):
            self.parser = parser
            self.trainset = SimpleNamespace(indices=np.arange(0, len(poses)))
            self.scene = GaussianScene.from_splats(make_splats(points), id="scene")
            self.splats = self.scene.splats
            self.world_size, self.device = 1, "cuda"
            self.cfg = SimpleNamespace(
                strategy=MCMCStrategy(), patch_size=None, init_type="sfm", data_type="colmap",
                with_eval3d=False, with_ut=False, camera_model="pinhole", pose_opt=False,
                near_plane=0.01, far_plane=1e10, result_dir=str(tmp_path))

    parameters = load_default_parameters()
    parameters.mcmc_observation_scale_enabled = True
    parameters.mcmc_observation_scale_strength = 1.0
    attach_observation_scale({"Runner": Runner}, parameters)
    runner = Runner()
    assert isinstance(runner.cfg.strategy, ObservationScaleMCMCStrategy)
    assert runner.cfg.strategy.observation_scale_strength == 1.0
    np.testing.assert_array_equal(runner.scene.signal[CLOSE_SCORE].cpu().numpy(), scores)
    diagnostics = json.loads((tmp_path / DIAGNOSTICS_NAME).read_text())
    assert diagnostics["capture_groups"] == 4 and diagnostics["gaussians"] == len(points)
    assert diagnostics["closest_depth"]["p50"] > 0
    assert len((tmp_path / VIEW_DEPTHS_NAME).read_text().splitlines()) == len(poses) + 1

    with pytest.raises(SystemExit):
        attach_observation_scale({"Runner": Runner}, parameters, diagnostics_only=True)
        Runner()


def test_short_training_stays_finite():
    """Fit renders of the synthetic scene while the weighted strategy relocates and adds."""
    from gsplat.rendering import rasterization
    from gsplat.strategy import MCMCStrategy

    from mapping.backend.observation_scale_strategy import CLOSE_SCORE, ObservationScaleMCMCStrategy

    cameras, points, scores, _ = synthetic_scene()
    scene, optimizers = make_model(points, scores, opacity=0.1)
    strategy = ObservationScaleMCMCStrategy.from_strategy(
        MCMCStrategy(cap_max=6000, refine_start_iter=10, refine_every=10, refine_stop_iter=150,
                     min_opacity=0.01), 1.0, "/dev/null")
    state = strategy.initialize_state()
    view_matrices = torch.from_numpy(cameras.world_to_camera).float().cuda()
    intrinsics = torch.from_numpy(cameras.intrinsics).float().cuda()
    targets = torch.rand(len(view_matrices), 100, 100, 3, device="cuda")
    for step in range(200):
        view = step % len(view_matrices)
        splats = scene.splats
        colors, _, info = rasterization(
            means=splats["means"], quats=splats["quats"], scales=splats["scales"].exp(),
            opacities=splats["opacities"].sigmoid(),
            colors=torch.cat([splats["sh0"], splats["shN"]], 1), sh_degree=1,
            viewmats=view_matrices[view:view + 1], Ks=intrinsics[view:view + 1], width=100, height=100)
        strategy.step_pre_backward(splats, optimizers, state, step, info)
        loss = (colors[0] - targets[view]).abs().mean() + 0.01 * splats["opacities"].sigmoid().mean()
        assert torch.isfinite(loss)
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        strategy.step_post_backward(splats, optimizers, state, step, info, lr=1e-4, scene=scene)
    count = len(scene.splats["means"])
    assert count == 6000 and len(scene.signal[CLOSE_SCORE]) == count
    assert all(torch.isfinite(value).all() for value in scene.splats.values())
    assert torch.isfinite(scene.signal[CLOSE_SCORE]).all()
