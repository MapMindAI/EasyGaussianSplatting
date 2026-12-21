# Detail-aware splitting for MCMC

MCMC moves every dead Gaussian (opacity ≤ `min_opacity`) onto a live one drawn
by opacity. Detail-aware splitting gives part of those dead rows to splits
instead: Gaussians whose training views show a large footprint with a high
absolute screen-space gradient, preferring close views, are split in two
along their longest axis. MCMC's fixed budget (`cap_max`), addition, noise,
and the relocation of the remaining dead rows are unchanged. It is off in
every shipped config.

It follows error-aware MCMC ([PR #93](https://github.com/MapMindAI/EasyGaussianSplatting/pull/93)),
which changed which parents relocation draws, and found the per-Gaussian error
scores too uniform to move the draw. Here the operation changes too: a split
puts two smaller Gaussians where one covered unresolved detail, rather than
stacking a copy on an opaque Gaussian.

## Settings

```text
strategy: STRATEGY_MCMC
mcmc_detail_split_enabled: true
mcmc_detail_split_fraction: 0.5      # share of each refinement's dead rows that splits take
mcmc_detail_split_min_radius: 4      # pixels; R_min
mcmc_detail_split_max_radius: 0      # pixels; R_max, 0 for uncapped
mcmc_detail_split_close_weight: 1    # lambda
mcmc_detail_split_offset: 0.45       # d, in longest-axis scales
random_seed: 42                      # simple_trainer's own seed
```

It requires one GPU and no `with_eval3d`, and cannot be combined with
significance pruning. A `--ckpt` evaluation never splits.

## Algorithm

**Signals.** Every training step until `refine_stop_iter` rasterizes with
gsplat's absolute gradients (simple_trainer only requests them for
DefaultStrategy). For each camera and each Gaussian that blended into one of
its pixels (a nonzero gradient, so occluded Gaussians are left out), the
strategy adds up:

* `G`: the norm of the absolute gradient of the projected centre, in [-1, 1]
  screen units, as DefaultStrategy's `absgrad`;
* `R`: the projected radius in pixels, the larger of gsplat's two;
* the observation scale `sqrt(fx·fy) / depth`, keeping its maximum.

The sums restart after each refinement, as DefaultStrategy's do, so a
refinement sees the `refine_every` steps since the last one.

**Score.** At each refinement, with `Ḡ` and `R̄` the means over a Gaussian's
observations and `C` its largest observation scale's log, mapped from its
10th–90th percentile over the observed Gaussians onto [0, 1]:

```text
S = Ḡ · max(0, min(R̄, R_max) − R_min) · (1 + λ·C)
```

Uncapped, the radius term picks the parents: in the 10M seed runs they averaged
114 px against 17.5 px for the eligible Gaussians, mostly sky and far
background, and PSNR fell 0.3 dB. `R_max` stops the score growing with
footprint, so it ranks by gradient above `R_max`.

**Selection.** Of the `D` dead rows, `fraction · D` go to splits, at most one
per eligible Gaussian: those with `S > 0` whose children would stay above
`min_opacity`. The highest scores are split; MCMC relocates the remaining dead
rows by opacity as upstream, so split children can be relocation parents.

**Long-axis split** ([Deng et al., arXiv 2508.12313](https://arxiv.org/abs/2508.12313)).
For a parent with longest scale `σ` along unit axis `v`:

```text
μ₁ = μ − d·σ·v      μ₂ = μ + d·σ·v
σ_child along v = (1 − d)·σ          # both children end where the parent did
other scales × sqrt(1 − d²)
opacity × 0.6
```

`d = 0.45` and the 0.6 opacity factor are the paper's. One child replaces the
parent and the other takes a dead row with the parent's colour and rotation;
both start with empty Adam state, as MCMC's relocated rows do.

## Logs

Each refinement with dead rows appends a line to `<result_dir>/detail_split.jsonl`
and prints it: step, Gaussians, dead, observed, eligible, split, and relocated
counts; the mean score, `Ḡ`, `R̄`, close score, opacity, and largest scale of
the eligible Gaussians and of the split parents; and the seconds taken. A
rerun in the same directory starts the log afresh. `detail_split_views.csv`
gives each image's median SfM-point depth, which the report uses for its
distance terciles.

## Cost

Four per-Gaussian sums stay resident until `refine_stop_iter`: 480 MB at 30M
Gaussians. Each step adds gsplat's absolute-gradient output to the backward
pass and a scatter over the contributing Gaussians; each refinement adds a
top-k and the split itself.

## Benchmark

`mapping/benchmark/detail_split_mcmc_sweep.sh` trains on the large config with
the Wuxi grid sweep's best learning rates, the same base as the
observation-scale sweep ([PR #94](https://github.com/MapMindAI/EasyGaussianSplatting/pull/94)),
evaluates every run at every 8th image, and writes `report.md`:

```bash
S=mapping/benchmark/detail_split_mcmc_sweep.sh
$S $W smoke  --cache_images_gpu
$S $W seeds  --cache_images_gpu
$S $W matrix --cache_images_gpu
$S $W cap    --cache_images_gpu
```

| Run | Fraction | `R_min` | `R_max` | λ |
| --- | --- | --- | --- | --- |
| `S0_baseline` | off | — | — | — |
| `S1_fraction_0.25` | 0.25 | 4 | — | 1 |
| `S2_fraction_0.5` | 0.5 | 4 | — | 1 |
| `S3_fraction_1.0` | 1 | 4 | — | 1 |
| `S4_close_weight_0` | 0.5 | 4 | — | 0 |
| `S5_max_radius_32` | 0.5 | 4 | 32 | 1 |
| `S6_max_radius_8` | 0.5 | 4 | 8 | 1 |

`smoke` runs S0 and S2 for 6,000 iterations; `seeds` runs them at seeds 42,
43, and 44; `matrix` adds S1, S3, and S4 and `cap` adds S5 and S6, at seed 42. Add `field=value`
arguments to change every run, such as `cap_max=10000000`; each set trains
into its own directory, such as `detail_split_mcmc_cap_max_10000000`. Plain
MCMC baselines from #94's sweep with the same overrides can be linked in as
`S0_baseline*` instead of retrained. Regenerate the report alone with
`python3 -m mapping.benchmark.summarize_detail_split_mcmc <sweep>`.

The report compares each run view by view with the same-seed baseline on the
held-out views (test_every 64) and on every 8th view, by distance tercile and
cube face, and averages each configuration's change over seeds. It also
summarizes the splits and the cost.

To see the change, `mapping/benchmark/detail_split_comparison.sh <output_dir> <baseline_run> <run>...`
picks, for each run and distance tercile of the held-out views, the view
where the run gains most PSNR over the baseline, loses most, and changes
nearest the tercile's median (`COUNT`, default 1, each), renders them from
every run's checkpoint into `<run>/renders_comparison/`, and writes one sheet
per view to `<output_dir>`: ground truth, the baseline, and each run with its
PSNR, then the window where the chosen run's error improves most, or worsens
most on a view it loses, zoomed. `views.csv` lists the views. A rendered run
is skipped on the next call. Runs may come from any sweeps of the workspace,
the baseline's grandparent, so the best runs of detail-aware splitting,
error-aware MCMC, and observation-scale MCMC compare side by side (example in
the script): the terciles come from a `detail_split_mcmc*` sweep, and each
run's parameters lose the fields this checkout does not know, which only
training reads.
