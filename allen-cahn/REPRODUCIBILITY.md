# Numerical Conventions and Limitations

This release follows the saved implementation/checkpoints associated with
`neurips_final.pdf`, rather than making retrospective methodological changes.
The research branch and its original artifacts remain untouched.

## Actual Training Settings

- Periodic domain [0,2*pi)^2, epsilon=0.01; resolutions 64, 96, 128 only.
- One recurrent FNO: forcing 1->32 linear lift, state 1->32 pointwise lift,
  one spectral plus parallel pointwise convolution, additive forcing injection,
  GELU, 32->128->1 GELU head, residual state update with step 0.2.
- 32x32 retained Fourier modes, padding 9 on the right/bottom, default PyTorch
  FFT normalization, no normalization layers or clipping. Padding is preserved
  even though the physical problem is periodic.
- 512 training instances and the next 1000 validation instances. The source
  forcing bank contains 10000 training fields and 1000 test fields. The PDF's
  statement of 1000 training instances does not match the saved runs.
- 120 epochs, 8 trajectories per training instance, 16 in validation; horizons
  [2,4,8,12,16,20] at epochs [0,20,40,60,80,100]. Validation uses twice the
  current training horizon, not the final evaluation's 50 steps.
- Actual learning rate stays 0.001. The old launcher listed decreasing stage
  rates, but its trainer applied those only to `deq`, not `deq_simple`.
- Original complex-aware Adam with coupled weight decay 1e-4. Substituting
  PyTorch Adam's complex update can change the experiment.
- Unsupervised loss is mean energy minus lambda times mean pairwise **squared**
  spatial distance, divided by the 8 trajectories. It is not an energy-plus-
  residual training loss. The supervised loss is summed relative L2 divided by
  8, using one IMEX-GRF label per forcing field.
- Unsupervised checkpoint selection minimizes validation mean residual RMS;
  supervised selection minimizes the original aggregated relative-L2 metric.
- All row-specific schedules, seeds, worker counts, and batch sizes are taken
  from actual saved checkpoint arguments in `paper.json`. Lambda_init=0.9
  uses manually selected seed 1; it is not an average over seeds.

## Initializations and Metrics

The GRF Fourier filter is
`exp(-|k|^2/(2*ell^2)) / (1+|k|^2)^(alpha/2)`, applied to independent complex
Gaussian coefficients with zero DC coefficient. Take the real inverse FFT,
subtract its spatial mean, and normalize its spatial standard deviation before
scaling. Training uses scale=0.5, alpha=3, ell=8.

Preserved implementation distinctions matter for exact seeded replay:

- Forcing and label GRFs use frequency spacing L/n, NumPy population standard
  deviation and normalization epsilon 1e-12.
- Neural-state GRFs use spacing L/(n-1), PyTorch corrected standard deviation
  and epsilon 1e-6. Random draws depend on device and batch shape.
- Sensitivity/convergence banks use spacing L/(n-1), NumPy population standard
  deviation and epsilon 1e-6. Identical base coefficients are reused across alpha.
- Historical accuracy curves came from evaluating the full training bank before
  the test bank; raw-state evaluations were separate test-only seeded runs.
  The release advances those initial-state RNG draws without computing unused
  training curves, and saves both test banks. The import route preserves the
  exact original arrays if device/library changes alter seeded results.

Residual MSE is the spatial mean of
`(-epsilon^2*Delta(u) + u^3 - u - f)^2`. Energy is the spatial mean of
`epsilon^2*|grad(u)|^2/2 + (u^2-1)^2/4 - f*u`, using periodic FFT derivatives.

Tables 4 and 14 independently minimize residual MSE and energy along each
trajectory, including the recorded initial state (indices 0 through 50). Then
take the mean and population standard deviation across trajectories **within
each instance**, and average those two statistics across instances. Residual
and energy minima need not occur at the same step. The PDF says "50 iterations";
the saved arrays also include iteration 0.

Raw # Sols greedily clusters the final fields, in trajectory order. A candidate
joins the first representative with spatial RMSE strictly below the threshold;
otherwise it creates a new cluster. Thresholds are 0.8 at n64 and 0.6 at n96/128.
The energy-only row is not forcibly assigned 1. These are calibrated cluster
counts, not validated counts of exact PDE equilibria.

Diversity is `2/(M*(M-1)) * sum_{i<j} sqrt(mean_grid((u_i-u_j)^2))`.
Refined diversity applies the same formula to the IMEX-refined fields.
For counts/diversity, reported standard deviations are **across instances**.
No sign quotient or validity filter is applied. Table 15 instead reports the
mean **final-iterate** residual MSE and energy, so it must not be interpreted as
the same minimum-over-time statistic as Table 4.

## Equilibrium Comparison and Timing

The Table 16 code is preserved from the original single-seed stress suite.
BPTT trains for 20 unrolled steps and evaluates for 50. The equilibrium variant
uses Anderson with a 20-iteration cap for forward and backward solves. Thus the
methods do not use identical finite forward states. Neither is constrained to
be contractive. The solver implementation overrides its nominal epsilon=1e-4
argument with an effective stopping tolerance of **1e-9**; this is retained.

Peak gradient is the largest logged Euclidean norm of all parameter gradients
over the run, before any update. Complex gradients contribute their squared
magnitudes. The test objective is energy plus the historical validation metric
`mean_instances((mean_trajectories(residual_RMS))^2)`, not mean trajectory MSE.
Historical `hit_max_iter` counters use the solver's best-iterate index, rather
than its actual number of iterations; zero does **not** establish convergence.
The release retains these diagnostic names but does not use them to support a
convergence claim.

Published Table 17 uses 0.0888838875 seconds per learned step and 0.416732205
seconds per IMEX step, estimated from previous logs. For handoff step s,
estimated time at step t is `min(t,s)*learned_cost + max(0,t-s)*imex_cost`,
averaged over trajectories. Select the latest saved iterate within each budget;
do not interpolate. These are not per-step timestamps measured during the
original rollout. Newly recorded `iteration_seconds` include diagnostics and
sum sequential batch costs; they are not directly comparable performance data.

## What Is and Is Not Guaranteed

The archived raw arrays and checkpoint checksums identify the exact sources of
the numeric tables. Retraining and fresh random-state evaluation can differ
across CUDA/PyTorch versions and hardware; bitwise retraining equivalence is
not promised. The original Figure 4 selection/plotting source was not found,
so its command recreates the same protocol with a documented fresh bank, not
an identical image. Figure 6 and all numerical tables have located raw inputs.

No full retraining is required for the archive-report route. Cleanup validation
uses numerical unit tests, original/new model parity checks, short training and
evaluation runs, and raw-array report regeneration. It is not a new full
23-model retraining experiment.

## Release Validation

Checked against the original workspace during cleanup:

| Check | Result |
| --- | --- |
| Numerical/safety unit tests | 11 passed |
| Seeded model parameters, GRF state, single update | Maximum difference 0 |
| All 23 checkpoint architectures | Match the retained architecture |
| Full n64 forcing regeneration (10000+1000 fields) | All arrays identical |
| p20 archived rollout, 32 instances x 20 trajectories x 50 steps | Final states identical |
| Pure IMEX trajectories and refined states, two archived initial states | Identical |
| Supervised GRF labels, first two train and test instances | Identical |
| One tiny energy-training epoch vs original trainer | Maximum parameter difference 1.49e-8 (float32) |
| Supervised/BPTT/equilibrium training, alpha, convergence, refinement smoke runs | Completed |
| Tables 4, 14, 15, 16 (AC), 17 and Figure 6 | Regenerated from located raw inputs |
| Python wheel packaging | Built successfully |
