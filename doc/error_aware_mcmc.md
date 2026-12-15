# Error-aware MCMC densification

MCMC relocates dead Gaussians and adds new ones by sampling parents in
proportion to opacity. Error-aware MCMC (EA-MCMC) mixes in a distribution
weighted by each Gaussian's rendering error, to move capacity toward
under-reconstructed detail at the same `cap_max`. It is off in every shipped
config.

This is V1: RGB error only. On the Wuxi capture it scored 0.45 dB below plain
MCMC (see [Results](#results)), so the detail (gradient) and observation-scale
terms are on hold.

## Settings

```text
strategy: STRATEGY_MCMC
mcmc_error_enabled: true
mcmc_error_relocate: true          # error-aware relocation targets
mcmc_error_add: true               # error-aware addition parents
mcmc_error_warmup_iter: 1000       # plain MCMC before this
mcmc_error_scoring_views: 4
mcmc_error_scoring_resolution: 768 # longest side, pixels
mcmc_error_mix: 0.5                # rho
mcmc_error_coverage_tau: 8
mcmc_error_balanced_views: false
```

A model initialized near `cap_max`, as from depth points, reaches the cap
within a few refinements; the 6,000-iteration smoke run reached it at step
1,400. The warmup must end before then for additions to be error-aware.

With `mcmc_error_enabled: false` or `mcmc_error_mix: 0` nothing is attached
and MCMC runs as upstream, random draws included. `random_seed` (default 42,
simple_trainer's own) seeds the trainer and the scoring-view order.

EA-MCMC requires one GPU, full images, standard pinhole rasterization, and
neither `random_bkgd` nor `post_processing`; other modes are rejected at
start-up. It cannot be combined with significance pruning yet. A `--ckpt`
evaluation never scores.

## Algorithm

At each MCMC refinement from `mcmc_error_warmup_iter` to `refine_stop_iter`,
when either switched-on step has work (a dead Gaussian to relocate, or room
under `cap_max` to add), before relocation:

1. Draw `mcmc_error_scoring_views` training views. The order is a seeded
   permutation, reshuffled when exhausted. Balanced selection draws
   round-robin over observation groups.
2. Render each view with training's own `rasterize_splats`: background,
   appearance module, pose adjustment, current SH degree, and rasterize mode.
   Views larger than the scoring resolution are scored downscaled, with the
   ground truth area-averaged and the intrinsics scaled. Only pixels whose
   whole footprint is unmasked count.
3. Per-pixel error: `mean_c |render − truth|`.
4. Enumerate each pixel's contributors (`rasterize_to_indices_in_range`, as
   significance pruning does). Each of a pixel's `K` contributors receives
   weight `1/K`, which adds `error·w` to `error_sum` and `w` to `coverage_sum`.
5. `mean_error = error_sum / coverage_sum` keeps a large footprint from
   scoring high by itself. `reliability = coverage / (coverage + tau)`.
   `score = reliability · clamp(mean_error / P95, 0, 1)`, where P95 is taken
   over Gaussians with coverage ≥ tau, from at most 1M strided samples.
   Unseen Gaussians score 0.
6. Targets are drawn from
   `(1 − mix)·opacity/Σopacity + mix·opacity·score/Σ(opacity·score)`.
   Relocation draws over alive Gaussians and addition over all of them, as
   upstream. Opacity and scale corrections, parameter and optimizer-state
   copies, `cap_max`, the 1.05 growth, the 2²⁴ sampling fallback, and noise
   injection are unchanged.
7. After relocation, the moved rows and their parents score 0 for the
   addition that follows. All scores are discarded after the event.

If no Gaussian reaches coverage `tau`, or every score is zero, that event falls
back to plain MCMC and logs the reason. The relocation and addition adapters
are line-for-line ports of `gsplat.strategy.ops.relocate`/`sample_add` with the
weights as an argument. With opacity weights they reproduce upstream exactly
(`error_aware_mcmc_gpu_test.py`).

### Limitations

* Equal-contributor attribution is an approximation. A pixel's error is not
  split by each Gaussian's alpha-compositing weight `T·α`, so a faint
  Gaussian in front gets the same share as the opaque surface behind it.
  Exact attribution waits until V1's runtime is measured.
* Contributors are enumerated until transmittance falls below gsplat's
  cut-off, so `K` matches what the rasterizer composites.
* Scoring at 768 px can blur away the finest residuals; V2 compares 1024 px
  and crops.

## Observation groups

Scoring views are labelled `close`, `medium`, or `far` by tertile of each
image's median SfM-point depth. That is the camera-to-surface distance, not
the altitude. Images without SfM points are labelled `unobserved`.
`<workspace>/observation_groups.txt`, with lines `<image name> <group>` such as
flight labels, replaces those labels (at most 8 groups). The report generator
uses the same labels.

## Logs and diagnostics

Every scored event appends a line to `<result_dir>/error_aware_mcmc/events.jsonl`:

* step and Gaussian count; how many were relocated and added;
* observed count and fraction; mean, median, and P95 error;
* the scoring views and their groups;
* per target set: count, mean error score, mean opacity, unique parents,
  maximum repeats, and how many targets each group's views saw;
* the candidates' mean score, for comparison with the targets';
* scoring and mutation seconds;
* GPU memory: allocated before, global peak before and after scoring, after
  the event, and reserved.

The peak is global and never reset, so the training statistics stay
comparable with the baseline. Scoring raised the peak when
`peak_after_scoring_gib` exceeds `peak_before_gib`.

At the first scored event, and then every 10,000 iterations, the first
scoring view is saved as `step<N>_*.png`:

* ground truth;
* render;
* RGB residual, scaled to its P99;
* the per-Gaussian error score rendered;
* contributors per pixel before and after the refinement, on one scale.

## Cost

Scoring holds two FP32 accumulators and a group byte per Gaussian: 270 MB at
30M Gaussians. Then come the score temporaries and each region's contributor
lists, bounded near 200 MB by re-rasterizing quadrants of any region with
more than 8M hits. No N × H × W tensor or autograd graph is kept. Engineering
targets: under 15 % training time and under 1 GB extra peak at 30M. Check
both in the report before trusting a quality result. If either is missed,
first lower the scoring resolution or the view count.

## Benchmark

`mapping/benchmark/error_aware_mcmc_sweep.sh` trains the experiments on the
large config with the Wuxi grid sweep's best learning rates (`means_lr
0.0001`, `opacities_lr 0.002`). It evaluates every run at every 8th image and
writes `report.md`. Run the phases in order on the GPU host:

```bash
W=/path/to/wuxi_chongansi_complete
mapping/benchmark/error_aware_mcmc_sweep.sh $W smoke  --cache_images_gpu
mapping/benchmark/error_aware_mcmc_sweep.sh $W seeds  --cache_images_gpu
mapping/benchmark/error_aware_mcmc_sweep.sh $W matrix --cache_images_gpu
```

| Run | Relocation | Addition | Mix |
| --- | --- | --- | --- |
| `E0_baseline` | original | original | 0 |
| `E1_relocate_mix_0.5` | error-aware | original | 0.5 |
| `E2_add_mix_0.5` | original | error-aware | 0.5 |
| `E3_both_mix_0.25` | error-aware | error-aware | 0.25 |
| `E4_both_mix_0.5` | error-aware | error-aware | 0.5 |
| `E5_both_mix_0.75` | error-aware | error-aware | 0.75 |

`smoke` runs E0 and E4 for 6,000 iterations at full scale, to catch failures
and measure scoring cost before the 80k-iteration runs (1.8 h for E0, 2.4 h for E4). `seeds` runs E0 and E4 at
seeds 42, 43, and 44, to check that E4's gain exceeds seed noise before the
matrix; the matrix then skips its finished E0 and E4. Add `field=value` arguments to change every run, such as
`cap_max=10000000` for a smaller cap, or `mcmc_error_balanced_views=true` for
the balanced ablation. Each set trains into its own sweep directory, named
after the overrides, such as `error_aware_mcmc_cap_max_10000000`. Regenerate the report alone with
`python3 -m mapping.benchmark.summarize_error_aware_mcmc <sweep> <workspace>`.

The report's primary comparison uses held-out views only. These are views at
multiples of the run's training `test_every` (64) in sorted order; the
test-every-8 views include trained ones. The report breaks them down by
observation distance, face (`down` is downward-facing), and flight, against
`E0_baseline`. It also covers seed spread, wall time, peak memory, and the
event table: fallbacks, scoring cost, and the target lift (targets' mean
error score over candidates').

The report does not cover:

* a panorama-level holdout, where sibling faces of a held-out view are also
  left out of training;
* comparison at equal training time;
* high-detail crops.

## Results

Wuxi capture, 30M Gaussians, 108 held-out views. Discussion in
[PR #93](https://github.com/MapMindAI/EasyGaussianSplatting/pull/93).

**Smoke run (6,000 iterations, seed 42).** E4 scored 20.09 dB held-out PSNR
against E0's 19.69 (+0.40), ahead on every distance group and face. The cap was
reached at step 1,400 and relocation moved at most 2.6k Gaussians per event, so
this measured the three error-aware addition events only.

**80,000 iterations, seeds 42, 43, 44.**

| Run | PSNR | SSIM | LPIPS | Training time | Render time |
| --- | --- | --- | --- | --- | --- |
| `E0_baseline` | 23.88 ± 0.05 | 0.836 | 0.214 | 5,873 s | 21.4 ms |
| `E4_both_mix_0.5` | 23.44 ± 0.10 | 0.834 | 0.215 | 7,888 s | 24.3 ms |

* E4 lost at every seed (−0.53, −0.36, −0.30 dB). Far views lost most
  (−0.52 to −0.85 dB), then medium (−0.29 to −0.50) and close (−0.03 to −0.24).
* It also lost about 0.48 dB on all 874 test-every-8 views, and its training L1
  loss was higher from step 20k on. The Gaussians went to the wrong places;
  E4 did not overfit.
* Scoring took 2.5 s per event, about 15 min over 345 events, with no
  fallbacks and 0.08–0.15 GiB added to peak memory. Training took 34 % longer,
  over the 15 % target; E4 also renders 14 % slower.

The likely cause is unproven by these runs:

* Relocation dominates long runs. It peaks at 175k–260k Gaussians per event
  near step 25k; E0 relocated 34.7M in total and E4 27.3M.
* With mix 0.5, half of those draws follow a score from only 4 views, which
  cover 14–49 % of the Gaussians. Each event therefore sends half its
  relocations into the area those 4 views happen to show.

Next: E1 (relocation only) and E2 (additions only) would test that cause; the
mix variants E3 and E5 are not worth running. If additions alone help,
averaging scores over many events, so they cover the whole scene, is the next
V1 change.
