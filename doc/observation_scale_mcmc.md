# Closest-observation-scale MCMC

An experiment that asks one question: under a fixed Gaussian budget, does
sending MCMC relocations toward Gaussians seen from close range improve
close-range detail? It is off in every shipped config.

MCMC moves each dead Gaussian (opacity ≤ `min_opacity`) onto a live parent
drawn in proportion to opacity. With the prior on, the parent is drawn in
proportion to

```text
opacity × (1 + strength × close_score),   close_score ∈ [0, 1]
```

Nothing else changes: the dead criterion, the number relocated, the opacity and
scale corrections, addition (still opacity-weighted, 5% growth up to `cap_max`),
noise, the refinement schedule, and the learning rates.

## Parameters

```text
strategy: STRATEGY_MCMC
mcmc_observation_scale_enabled: true
mcmc_observation_scale_strength: 0.5
mcmc_observation_scale_candidate_groups: 8
mcmc_observation_scale_refresh: false
```

The prior needs one GPU, COLMAP data, `sfm` initialization, full training
images, pinhole rasterization without `with_ut` or `with_eval3d`, `pose_opt`
off, and no significance pruning; anything else is rejected before training.
Disabled, the trainer uses gsplat's `MCMCStrategy` untouched.

## Close score

For each initial Gaussian (the SfM points, then the depth points, in
`parser.points` order, checked against the Gaussians' means), in the parser's
normalized frame, which the cameras share:

1. **Capture positions.** Training cameras whose centres lie within 10⁻⁴ of the
   scene scale are one position. The six cube faces of a panorama share a
   centre, so Wuxi should give one position per panorama.
2. **Closest observation.** A `cKDTree` over the positions gives each Gaussian
   its `candidate_groups` nearest. Every camera of those positions that sees the
   Gaussian's centre (`near_plane < z < far_plane`, inside the image as loaded)
   gives `sqrt(fx × fy) / z`, pixels per world unit; the largest wins. The
   nearest position need not: a farther camera can hold the Gaussian at a
   smaller depth along its axis. If none sees it, the Gaussian is unobserved.
   Points go through in chunks of 100,000.
3. **Normalization.** `log(scale)` is mapped from its 10th to its 90th percentile
   over observed Gaussians onto [0, 1], clamped. Unobserved Gaussians score 0
   and keep their plain opacity weight. If the percentiles are less than 10⁻³
   apart, the prior is dropped and training uses plain MCMC.

Limitations:

- **Frustum, not visibility.** A camera that has the centre in its image counts
  even when other geometry occludes it.
- **Nearest positions only.** Positions beyond the `candidate_groups` nearest
  are not searched, even when one would see the Gaussian at a finer scale.
- **Initial positions only.** Without the refresh, the score is computed once
  and inherited: a relocated Gaussian takes its parent's score, an added one is
  appended with its parent's. It goes stale as Gaussians move.

## Refresh

`mcmc_observation_scale_refresh` rescores the Gaussians from training itself,
which removes all three limitations for the Gaussians it sees. At each step, a
Gaussian whose projected centre gets a nonzero gradient contributed to some
pixel of the rendered view; occluded ones, past the transmittance cutoff, and
ones only in masked pixels get none. Each contributing Gaussian keeps the
largest `sqrt(fx × fy) / depth` of those views. Every epoch (training images ÷
batch size steps, so every view once), each Gaussian seen since the last refresh
gets that scale's score on the prior's fixed log-scale bounds; unseen ones keep
theirs. The running maximum is a second signal, so children inherit it too.

It keeps the projected centres' gradient (8 bytes a Gaussian a view) and wraps
`Runner.rasterize_splats` to return the views' intrinsics.

The score is stored in the `GaussianScene`'s per-Gaussian `signal`, so gsplat's
own `on_relocate` and `on_sample_add` callbacks copy it from parent to child.
It is not a parameter and has no optimizer. `ObservationScaleMCMCStrategy`
(`mapping/backend/observation_scale_strategy.py`) replaces only `_relocate_gs`,
following the pinned gsplat's `relocate`; at strength 0 it draws exactly the
parents upstream does. `cfg.yml` records the strategy's fields, strength
included.

## Outputs

In the result directory:

| File | Contents |
| --- | --- |
| `observation_scale.json` | Gaussian, camera, and capture-position counts; group sizes and tolerance; filename grouping (`<face>/<frame>.jpg` without the face) against position grouping; observed fraction; which candidate position gave each Gaussian's scale; the refresh interval; closest-depth and scale percentiles in COLMAP units; close-score histogram; seconds; added peak RSS and GPU bytes; and `track_check` |
| `observation_scale_refresh.jsonl` | Per refresh: step, Gaussian count, fraction seen, their mean close score before and after, mean absolute change, histogram |
| `observation_scale_views.csv` | Each image's median SfM-point depth, which the report splits views by |
| `observation_scale_relocation.jsonl` | Per relocation: step, relocated count, close scores and top-decile fractions of the eligible Gaussians, of a parent drawn by opacity (upstream MCMC) and by the prior's weight (both exact expectations), and of the parents drawn (score 1: the closest 10% of initial Gaussians), sampled opacity, largest weight multiplier, unique parents, close-score histograms of the parents and the population, seconds |

`track_check` projects every SfM point into the training images its COLMAP
track lists. `track_observations_in_frustum` near 1 confirms the projection
conventions; `frustum_over_track_scale` compares the frustum scale with the best
track scale (at least 1 when the frustum search finds the track's closest
camera or a closer one). Depth points keep no track, so they get only the
frustum test.

`--observation_scale_only` writes these and exits before training. The
`random_seed` parameter (default 42) seeds the trainer.

## Benchmark

`mapping/benchmark/observation_scale_mcmc_sweep.sh`, shaped like
[PR #93](https://github.com/MapMindAI/EasyGaussianSplatting/pull/93)'s
`error_aware_mcmc_sweep.sh`, trains every run from the large config with the
best cell of the [Wuxi Chongansi Complete Grid Sweep](https://github.com/MapMindAI/EasyGaussianSplatting/wiki/Benchmark---Wuxi-Chongansi-Complete-Grid-Sweep)
(`means_lr: 0.0001`, `scales_lr: 0.005`, `opacities_lr: 0.002`, sh 0, 30M,
80,000 iterations), evaluates every run at every 8th image, and writes
`report.md` into the sweep. Run the tests, then the phases in order, in the dev
container on the GPU host:

| Run | Prior | Strength |
| --- | --- | ---: |
| D0 | off | — |
| D1 | relocation | 0.25 |
| D2 | relocation | 0.5 |
| D3 | relocation | 1.0 |

```bash
bash gsplat_server/proto/build.sh
PYTHONPATH=$PWD python3 -m pytest -q mapping/backend/observation_scale_mcmc_test.py \
  mapping/backend/observation_scale_mcmc_gpu_test.py mapping/benchmark/summarize_observation_scale_mcmc_test.py

S=mapping/benchmark/observation_scale_mcmc_sweep.sh
W=/path/to/wuxi_chongansi_complete
$S $W metadata                   # diagnostics only: observation_scale_mcmc_metadata/prior/
$S $W smoke  --cache_images_gpu  # D0 and D2, 6,000 iterations: observation_scale_mcmc_smoke/
$S $W seeds  --cache_images_gpu  # D0 and D2 at random_seed 42, 43, 44: observation_scale_mcmc/
$S $W matrix --cache_images_gpu  # adds D1 and D3; finished runs are skipped by name
$S $W strong cap_max=10000000 --cache_images_gpu  # D4 (2.0) and D5 (4.0) at 3 seeds, D6 (4.0, refreshed)
$S $W renders                    # held-out renders with images, for the close and far views
```

`smoke` checks integration and cost only; relocation's effect builds over the
whole run. `seeds` checks that D2's change exceeds seed noise before the
matrix. `field=value` arguments change every run and train into their own
sweep directory, such as `observation_scale_mcmc_cap_max_10000000`. Regenerate
a report alone with `python3 -m mapping.benchmark.summarize_observation_scale_mcmc
<sweep> --view-depths <metadata views csv>`. The report (`summarize_observation_scale_mcmc.py`) gives PSNR, SSIM,
and LPIPS on the 108 held-out views and on every 8th view, split into
close, medium, and far terciles by median SfM depth, cube faces (`down` is the
downward view), and flights, each run compared view by view with the D0 run of
its seed and each configuration's change averaged over seeds; the relocation
statistics, measured against opacity-drawn MCMC rather than the unweighted
eligible mean; each refreshed run's first and last refresh; Gaussian count, wall and training hours, peak GPU
memory, prior seconds, render time per view, and median Gaussian radius; the
spread over seeds; and links to the closest and farthest held-out renders. The
flight ranges assume Wuxi's videos are numbered in name order.

Targets: close-view PSNR +0.3 dB, far-view PSNR no worse than −0.2 dB, the same
Gaussian count, training overhead under 5% after the one-time prior, and a gain
that holds across seeds. Differences under about 0.05 dB are run-to-run noise on
this scene. If close views do not improve, check the relocation log before
raising the strength: the prior may be adding Gaussians where close views are
already dense.
