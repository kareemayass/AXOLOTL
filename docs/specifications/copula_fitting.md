# Copula fitting

Use the [forward contracts](copulas.md) and an external build destination.
Compile once with `receipt = build(lib, fitting=True)` and load
`kernels = FittingKernels(lib)` from `axolotl.copulas.native`. Preserve the
build receipt, ordered inputs, assignments, seed streams, panel and settings.
All array-valued fitting inputs are read-only by contract. Use CPU float64.
The native energy and translation kernels are the original smooth.cpp and
axolotl_block_b_vjp.cpp, with SHA-256 respectively
`371899b0677c9c628ee859494379d026f9862cee958be0febe2ed08bf1a1faad` and
`a940d159643893172bc497c3d4fd8bd90c543d5394f25b33348b1b4bef8d00fd`.

## Rank energy

Call rank_energy.fit_rank with a PopulationPair, feature name, one pair of
full-edge assignment vectors, kernels, updates, strata, step, seed and save
indices. Pass result.fitted to pair.prepare with rank_energy_copula and the
same feature and assignments. History holds sampled times, pre-update energy
and projected gradient norm. Recheck saved states independently using
rank_energy(path, B @ state.coefficients, interior_nodes, kernels) on the
uncorrected rank path and B = rank_basis(*path.midranks, path.weights).

B has a fixed 6 × 6 tensor product of cubic splines, giving 36
weighted-centred columns in both fitters. The dependence design appends
two endpoint blocks of configurable width c, giving (36 + 2c) × 2
coefficients per feature. Changing the sketch width affects the endpoint
projection only. Its ordinary thin SVD retains
singular values above the largest times edge count times float64 epsilon.
Optimize edge translations Uc from zero, recovering spline coefficients
V(c/σ). Each step uses a fresh uniform point per equal temporal stratum
and subtracts the supplied step times the unit projected gradient.
An empty subspace or undefined direction fails explicitly.

Spatial integration computes ∫(ρ²S − ρJ²) dx for triangular-smoothed
uniform intervals, with density, flux and velocity second moment respectively.
Native adjoints cover both bounds and both time derivatives. PyTorch
differentiates the straight-reference mean and variance normalization,
including its time derivative. The pre-noise variance includes width²/12.
A finite quadrature estimate alone gives no guarantee of descent.

## Conditional dependence

1. Use dependence.endpoint_context with explicit positive feature scales,
   component count per endpoint, sketch width and seed. Standardize each
   endpoint separately using the shared scales and coupling marginals.
   Apply randomized QR with one power iteration to square-root-weighted
   centred rows. Gather projected scores onto edges, centre, divide by
   weighted SD floored at 1e−12, clip to ±4 and centre again. Missing
   dimensions are zero padded. Retain realized scores for exact evaluation.
2. Supply a Panel with ordered sampled edge ordinals (repeats allowed),
   two observation-aligned conditioning vectors, two endpoint correlations,
   symmetric boolean feature-pair mask, feature names and both observation
   axes. objective.endpoint_correlation computes within-group weighted
   correlations using explicit positive reference masses. Products of SDs
   at or below 1e−24 yield NaN. Supply the actual approved reference weights.
3. Construct DependenceProblem(pair, context, xi, noise, panel, kernels).
   Both assignment matrices have axes (all edges, ordered features).
   Default streaming rebuilds one design per feature per pass. For small
   problems cache_designs=True retains all splines and designs, including
   8 × edges × features × (36 + context width) bytes for the designs.
   Each panel array takes 8 × times × draws × features bytes. Correlation
   matrices require quadratic feature storage. CDF correction uses all edges.
4. Supply Settings, Guards and VelocityChecks explicitly. Call
   dependence.fit_dependence(problem, settings, checks). For feature j use
   pair.prepare with dependence_regularized_copula, the same assignment
   columns, scale=result.context.scales[j], context=result.context.scores
   and fitted=result.selected[j]. Retain the rejected candidate separately.
   The selected zero correction recovers the expression-anchored baseline.

For standardized panel Q (time, draw, feature), motion sums mean squared
successive differences divided by progress spacing. Excursion integrates
mean squared distance outside each draw's endpoint box. Dependence integrates
mean squared off-diagonal Pearson discrepancy from linearly interpolated
reference correlations. At interior knots centre draws separately by each
endpoint's labels and combine losses with weights 1−t and t. Draws have equal
weight, including multiplicities. Use trapezoidal weights and zero endpoint
dependence contributions. Freeze eligibility on each grid's neutral baseline
using both finite references and conditional variances above 1e−12. Add
1e−20 to variance inside the SD. Empty eligible masks contribute zero.
Each component is divided by its baseline floored at 1e−12.

The reverse pass differentiates the positive quantile above the hurdle and
uses zero derivative at or below it. Native translation adjoints include
both moving queries and mixture contributors. Both time modes are active.
Normalize each feature gradient by its norm floored at the larger of the
absolute floor and the configured multiple of the median norm. Try steps
in supplied order. Require strict objective descent beyond the configured
drop, strict dependence descent and all guards. Stop on a small gradient,
exhausted trials or the update budget. Reuse shared knots for refinement.
The final candidate must pass refined trace, variance-vector L1 and excursion
guards, motion cap, dependence ratio and strict objective improvement.
Check both baseline and candidate velocities at supplied probes using
ρ times query speed minus flux and the changing hurdle quantile. Compare
against central differences with error divided by max(1, |analytic|, |FD|).
Also compare direct and native CDFs. Failed selection returns zero coefficients.
Invalid numerical domains raise errors. Sampled velocities do not bound
unobserved peaks. Motion is a grid-dependent approximation.

## Optional numerical verification

The three functions in `axolotl.copulas.verification` run only on request.

- `verify_rank_energy(path, kernels, seed=..., strata=..., repetitions=...)`
  takes a prepared fitted rank path. Supply a seed independent of fitting.
  Each repetition draws one uniform time per stratum and reuses those nodes
  for neutral and fitted translations. Reuse the same verification seed and
  counts across checkpoints. The returned paired reduction is baseline minus
  fitted energy. Its mean has Monte Carlo SE equal to the sample SD of paired
  reductions divided by √repetitions, undefined (None) for one repetition.
  The endpoint bound is the weighted mean of squared centre displacement
  plus squared width displacement divided by 12. Excess fraction divides mean
  reduction by mean baseline minus this bound when positive, otherwise None.
- `verify_population_gradient(objective, q, direction, steps=..., tolerance=...)`
  checks the normalized objective on a standardized time × draw × feature
  panel. Supply a nonzero direction with zero endpoint slices and use the
  same baseline-bound objective throughout.
- `verify_feature_gradient(problem, feature, theta, direction, edges, adjoint,
  t=..., steps=..., tolerance=...)` checks one feature at an interior time.
  Supply both coefficient modes, repeated or distinct query ordinals and
  one standardized-expression adjoint per query. The full mixture contributes.

Both gradient checks normalize the direction and return the analytical
derivative and all central differences. Pass requires the minimum absolute
discrepancy divided by max(|analytic|, |difference|, floor) across steps
to be strictly below tolerance. Floors are 1e−8 for the panel and 1e−5 for
the feature. Historical probes used panel steps 1e−3 through 1e−5 by decades
with tolerance .005 and feature steps 1e−5 through 1e−8 with tolerance .02.

Rank verification reuses the gradient-capable energy routine, including its
derivative cost. Each feature probe evaluates the full CDF twice per step
plus the analytical pass. Panel probes repeat full correlation calculations.
The checks assess supplied populations and directions only. Monte Carlo
uncertainty describes temporal sampling. It excludes training and donor variation.

## Archived settings, for reference only

The production rank run used eight updates, 64 strata, PCG64
[20261210,7831,j], saves 1/4/8 and step 0.654449 except NTM
0.628284721567701 and COL1A1 0.6806136557427759. Independent verification used
four paired 64-stratum repetitions with PCG64 [20261210,7833,j]. Block B used seed 731,
eight components per side, sketch 16, first archived 2,048-draw panel,
donor-balanced within-donor endpoint correlations and all eligible pairs.
The grid was 0, .125, .25, .5, .75, .875, 1 with midpoint bisection.
Weights were (.1,.1,1), three updates maximum, steps (.01,.002,.0004,.00008),
gradient stop 1e−12, floor 1e−14 and median fraction .1. Trace limits
were [.95,1.05], variance L1/trace ≤ .10, excursion RMS ratio ≤ 1.05,
motion ratio ≤ 1.05, training drop 1e−8 and refined dependence drop 1e−6.
Velocity probes used steps 1e−6 through 1e−9 by decades, early stop .001,
velocity limit .02 and CDF limit 2e−6. Original probe identities, sampling
streams, time budgets and production scheduling remain external.

## Software verification

Run the following from the checkout with the reviewed interpreter.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s tests -p 'test_copula_fitting.py' -v
```

The test file provides executable examples of both fits on synthetic 4×5
and 6×7 sparse couplings. It checks direct spatial quadrature, moving-query
finite differences, time derivatives, objective components, gradients on
two grids, independent rank evaluation, constrained selection and fallback.
These fixtures establish implementation behavior only.
