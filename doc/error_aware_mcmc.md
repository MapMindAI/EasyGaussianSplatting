# Error-aware MCMC densification

MCMC relocates dead Gaussians and adds new ones by sampling parents in
proportion to opacity. Error-aware MCMC (EA-MCMC) mixes in a distribution
weighted by each Gaussian's rendering error, to move capacity toward
under-reconstructed detail at the same `cap_max`. It is off in every shipped
config.

This is V2. It attributes error from every training step at the training
resolution, and adds an image-gradient (detail) error term. V1 and V1.1 scored
4 views at 768 px per refinement instead (see [Results](#results)). Because
each pixel's compositing weights sum to at most 1, and the sums decay by 0.9
per refinement, those 4 views bounded the average coverage per Gaussian at
4 · 768² / (0.1 · 30M) ≈ 0.79: far below `tau`, so almost every score stayed
at the prior. Downscaling 1920 px images to 768 px also removed the fine
detail the scores were meant to find. Training renders give about 200 full
views per refinement interval.

V2 removed those limits but did not help either (see [Results](#results)):
the scores stay near the prior, so the draw barely differs from MCMC's. The
detail term and the observation-scale term (V3) were not benchmarked.

## Settings

```text
strategy: STRATEGY_MCMC
mcmc_error_enabled: true
mcmc_error_relocate: true          # error-aware relocation targets
mcmc_error_add: true               # error-aware addition parents
mcmc_error_warmup_iter: 1000       # plain MCMC before this
mcmc_error_mix: 0.5                # rho
mcmc_error_coverage_tau: 8
mcmc_error_decay: 0.9              # sums kept per refinement; 0 forgets
mcmc_error_detail_weight: 0        # lambda_detail; 0 is RGB error alone
```

A model initialized near `cap_max`, as from depth points, reaches the cap
within a few refinements; the 6,000-iteration smoke run reached it at step
1,400. The warmup must end before then for additions to be error-aware.

With `mcmc_error_enabled: false` or `mcmc_error_mix: 0` nothing is attached
and MCMC runs as upstream, random draws included. `random_seed` (default 42,
simple_trainer's own) seeds the trainer.

EA-MCMC requires one GPU, batch size 1, full images, standard pinhole
rasterization, and neither `random_bkgd` nor `post_processing`; other modes
are rejected at start-up. It cannot be combined with significance pruning yet.
A `--ckpt` evaluation never scores.

## Algorithm

From one refinement interval before `mcmc_error_warmup_iter` until
`refine_stop_iter`, after each training step's optimizer step and before
MCMC's own refinement:

1. Take the step's render and ground truth as `ssim_loss` received them, and
   its mask and projection (`info`) from `rasterize_splats`. Training's
   background, appearance module, pose adjustment, SH degree, and resolution
   all apply.
2. Per-pixel error: `rgb = mean_c |render − truth|`. With a detail weight λ,
   add `λ · s · (|Gx Δ| + |Gy Δ|)`. Here Δ is the luminance difference, Gx and
   Gy are Sobel filters (so this is the difference of gradient vectors), and s
   rescales the term to the view's mean RGB error. A gradient counts only where
   its whole 3×3 neighbourhood is unmasked and inside the image.
3. Attribute it to the view's Gaussians by compositing weight
   `w = T·α`: render ones from the step's projection and
   back-propagate `(error, 1)` on valid pixels. Each Gaussian's channel
   gradients are `Σ_p w·error` and `Σ_p w`, added to its `error_sum` and
   `coverage_sum`. One extra forward and backward rasterization per step; no
   contributor lists.
4. At each refinement after the warm-up, `mean_error = error_sum /
   coverage_sum`, which keeps a large footprint from scoring high by itself.
   With `normalized = clamp(mean_error / P95, 0, 1)`, P95 over Gaussians with
   coverage ≥ tau (from at most 1M strided samples), the prior the mean
   `normalized` over those same Gaussians, and `reliability = coverage /
   (coverage + tau)`: `score = reliability · normalized + (1 − reliability) ·
   prior`. An unseen Gaussian scores the prior. Both sums are then multiplied
   by `mcmc_error_decay`.
5. Targets are drawn from
   `(1 − mix)·opacity/Σopacity + mix·opacity·score/Σ(opacity·score)`.
   Relocation draws over alive Gaussians and addition over all of them, as
   upstream. Opacity and scale corrections, parameter and optimizer-state
   copies, `cap_max`, the 1.05 growth, the 2²⁴ sampling fallback, and noise
   injection are unchanged.
6. Relocation and addition clear the sums of the rows they change: moved rows,
   parents, and new rows. Those score the prior until seen again. Plain MCMC's
   refinements before the warm-up clear all sums, so only the last interval
   before it counts.

If no Gaussian reaches coverage `tau`, or every score is zero, that event falls
back to opacity weights and logs the reason. The relocation and addition
adapters are line-for-line ports of `gsplat.strategy.ops.relocate`/`sample_add`
with the weights as an argument; after the warmup they carry every refinement,
so the sums stay aligned with the rows. With opacity weights they reproduce
upstream exactly (`error_aware_mcmc_gpu_test.py`).

### Limitations

* Errors come from the render before that step's optimizer update.
* Lighting differences, moving objects, and misalignment still add error that
  more Gaussians cannot fix; the detail term only shifts the balance toward
  structure.
* The sums are not checkpointed; a resumed run starts them empty.

## Observation groups

Training views are labelled `close`, `medium`, or `far` by tertile of each
image's median SfM-point depth. That is the camera-to-surface distance, not
the altitude. Images without SfM points are labelled `unobserved`.
`<workspace>/observation_groups.txt`, with lines `<image name> <group>` such as
flight labels, replaces those labels (at most 8 groups). The event log counts
attributed views and targets by these labels, and the report generator uses
them too.

## Logs and diagnostics

Every scored event appends a line to `<result_dir>/error_aware_mcmc/events.jsonl`:

* step and Gaussian count; how many were relocated and added;
* training views attributed since the last scored event, in total and by
  observation group;
* observed count and fraction, over the persistent sums; the fraction at
  coverage ≥ tau; the prior score; mean, median, and P95 error;
* per target set: count, mean error score, mean opacity, unique parents,
  maximum repeats, and how many targets each group's views saw since their
  sums were last cleared;
* per target set, a parent's exact expected error score under the error-aware
  draw and under upstream MCMC's opacity draw, the reference for the shift;
* scoring and mutation seconds;
* GPU memory: allocated before, global peak before and after scoring, after
  the event, and reserved.

The peak is global and never reset, so the training statistics stay
comparable with the baseline.

At the first scored event, and then every 10,000 iterations, that step's
training view is saved as `step<N>_*.png`:

* ground truth and render;
* RGB error, and with a detail weight the detail error and the combined error,
  each scaled to its P99;
* the per-Gaussian error score rendered;
* contributors per pixel before and after the refinement, on one scale.

## Cost

Three per-Gaussian sums stay resident through refinement: 270 MB at 30M
Gaussians. Each attributed step adds a three-channel forward and backward
rasterization (the image's gsplat build compiles only 3 and 4 channels), whose
backward allocates gradients for the projected means,
conics, and opacities (about 1 GB at 30M, freed at once). At 30M this cost
about 43 % training time and 0.7–0.8 GB extra peak memory, over the 15 % target.

## Benchmark

`mapping/benchmark/error_aware_mcmc_sweep.sh` trains the experiments on the
large config with the Wuxi grid sweep's best learning rates (`means_lr
0.0001`, `opacities_lr 0.002`). It evaluates every run at every 8th image and
writes `report.md`. Run the phases in order on the GPU host:

```bash
W=/path/to/wuxi_chongansi_complete
mapping/benchmark/error_aware_mcmc_sweep.sh $W smoke  --cache_images_gpu
mapping/benchmark/error_aware_mcmc_sweep.sh $W seeds  --cache_images_gpu
mapping/benchmark/error_aware_mcmc_sweep.sh $W detail --cache_images_gpu
mapping/benchmark/error_aware_mcmc_sweep.sh $W matrix --cache_images_gpu
```

| Run | Relocation | Addition | Mix | Detail weight |
| --- | --- | --- | --- | --- |
| `E0_baseline` | original | original | 0 | — |
| `E1_relocate_mix_0.5` | error-aware | original | 0.5 | 0 |
| `E2_add_mix_0.5` | original | error-aware | 0.5 | 0 |
| `E3_both_mix_0.25` | error-aware | error-aware | 0.25 | 0 |
| `E4_both_mix_0.5` | error-aware | error-aware | 0.5 | 0 |
| `E5_both_mix_0.75` | error-aware | error-aware | 0.75 | 0 |
| `E6_detail_<λ>` | error-aware | error-aware | 0.5 | 0.25, 0.5, 1 |

`smoke` runs E0, E4, and E6 at λ 0.5 for 6,000 iterations at full scale, to
catch failures and measure the attribution cost. `seeds` runs E0 and E4 at
seeds 42 and 43, and `detail` runs E6 at each λ and both seeds. The matrix then
skips its finished E0 and E4. V2 trains into `error_aware_mcmc_v2` and
`error_aware_mcmc_v2_smoke`. E0 is plain MCMC, so link finished E0 runs from an
earlier sweep there instead of retraining them. Add `field=value` arguments to
change every run, such as `cap_max=10000000` for a smaller cap. Each set trains
into its own sweep directory, named after the overrides, such as
`error_aware_mcmc_v2_cap_max_10000000`. Regenerate the report alone with
`python3 -m mapping.benchmark.summarize_error_aware_mcmc <sweep> <workspace>`.

The report's primary comparison uses held-out views only. These are views at
multiples of the run's training `test_every` (64) in sorted order; the
test-every-8 views include trained ones. The report breaks them down by
observation distance, face (`down` is downward-facing), and flight, against
the `E0_baseline` run of the same seed. It also covers each configuration's
mean change over seeds, seed spread, wall time, peak memory, and the event
table: fallbacks, scoring cost, and the target lift (the expected error score
under the error-aware draw over that under the opacity draw).

The report does not cover:

* a panorama-level holdout, where sibling faces of a held-out view are also
  left out of training;
* comparison at equal training time.

## Results

**V2** (RGB error from every training step, detail weight 0). Wuxi capture,
30M Gaussians, 80,000 iterations, `E4_both_mix_0.5` against the same-seed E0,
evaluated on the test-every-8 re-render:

| Seed | Held-out (108) ΔPSNR | All (874) ΔPSNR | ΔLPIPS | Training time |
| --- | --- | --- | --- | --- |
| 42 | +0.030 | +0.016 | 0.000 | 2.55 h vs 1.76 h |
| 43 | −0.006 | −0.009 | 0.000 | 2.51 h vs 1.79 h |

* Negative result: a mean +0.012 dB held-out, below the 0.04 dB between the two
  E0 seeds and with opposite signs per seed. Distance and face groups flip
  sign between seeds too.
* The attribution worked: 200 views per event, spread over the distance
  groups; 99 % of Gaussians observed; 25–70 % at coverage ≥ `tau`; no
  fallbacks.
* The scores did not separate. The mean target score sat within 0.01–0.03 of
  the prior, giving a lift of 1.03 for relocation and 1.01 for addition: the
  targets' expected error was 1–3 % above that of MCMC's opacity draw.
  Per-Gaussian error, averaged by compositing weight over many views, is too
  uniform to steer the draw.
* Scoring took 0.7 min in total; the 43 % overhead is the per-step attribution.

The `detail` phase was not run, since the detail term only reweights the same
per-pixel error and a 1.03 lift leaves little for it to change.

**V1** (equal attribution, scores from the current views only, unseen Gaussians
at 0). Wuxi capture, 30M Gaussians, 108 held-out views. Discussion in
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

**V1.1** (persistent sums with the prior; T·α attribution, normalized per
pixel; still 4 views at 768 px). Seeds 42–44, mean change from the same-seed
E0: +0.02 dB held-out at both 30M and 10M, and +0.01–0.02 dB on all 874
test-every-8 views; SSIM and LPIPS unchanged. Neutral. At `tau` 8 only 0.9 %
of Gaussians at 30M had enough coverage; `tau` 1 and 0.25 (seeds 42 and 43)
raised that to 6 % and 15 % but changed held-out PSNR by +0.04 and +0.01 dB.
The coverage bound above explains both. Discussion in PR #93.
