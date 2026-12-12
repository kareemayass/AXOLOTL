# Copula fitting

Use the [forward contracts](copulas.md) and an external build destination.
Compile once with `receipt = build(lib, fitting=True)` and load
`kernels = FittingKernels(lib)` from `axolotl.copulas.native`. Preserve the
build receipt, ordered inputs, assignments, seed streams, panel and settings.
All array-valued fitting inputs are read-only by contract. Use CPU float64.
The native energy and translation kernels ship as
[smooth.cpp](../../src/axolotl/copulas/smooth.cpp) and
[center_vjp.cpp](../../src/axolotl/copulas/center_vjp.cpp)
(originally axolotl_block_b_vjp.cpp), with SHA-256 respectively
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

### CDF-corrected rank velocity and energy

For one feature, draw edge $i$ with probability $w_i$ and independent
$\xi\sim U[0,1]$ and $Z$ with density $1-|z|$ on $[-1,1]$. Keep the draw
fixed along the path. With normalized interval bounds $a_i(t),b_i(t)$,
the auxiliary position and velocity are

$$
X=(1-\xi)a_i+\xi b_i+sZ,\qquad
V=\dot X=(1-\xi)\dot a_i+\xi\dot b_i+\dot s Z,
\qquad s=0.16t^2(1-t)^2.
$$

Let $F_t$ be the full auxiliary CDF and $\rho=\partial_x F_t$ its density.
The native kernel accumulates the density, flux
$J=\rho\,\mathbb E[V\mid X=x]$ and second moment density
$S=\rho\,\mathbb E[V^2\mid X=x]$. These moments include edge probabilities.
Conservation of mass gives $\partial_t\rho=-\partial_x J$. Integrating
from the left, where the flux vanishes, gives $\partial_t F_t(x)=-J(x)$.
Thus the corrected rank $U(t)=F_t(X(t))$ has velocity almost everywhere

$$
\dot U=\rho(X)V-J(X).
$$

Conditioning on position and integrating over the population gives

$$
\mathbb E[\dot U^2]
=\int \left(\rho^2 S-2\rho J^2+\rho J^2\right)\,dx
=\int \rho(\rho S-J^2)\,dx.
$$

This is the spatial integral in [smooth.cpp](../../src/axolotl/copulas/smooth.cpp).
The objective integrates it over unit progress. It measures squared rank
velocity before applying expression quantiles.

By Cauchy–Schwarz,

$$
\int_0^1\mathbb E[\dot U^2]dt\ge\mathbb E[(U(1)-U(0))^2].
$$

At both endpoints the correction and smoothing
vanish and the weighted rank intervals give a uniform auxiliary law.
With endpoint interval centre $c_i$ and width $\ell_i$, the same fraction
$\xi$ gives displacement $\Delta c_i+(\xi-1/2)\Delta\ell_i$. The centred
fraction has mean zero and variance $1/12$, so the lower bound used by
[verification](../../src/axolotl/copulas/verification.py) is

$$
\sum_i w_i\left[(\Delta c_i)^2+(\Delta\ell_i)^2/12\right].
$$

This bound applies to the continuous objective. A finite temporal quadrature
estimate need not satisfy it.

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

## Software verification

From the checkout, set `env_root` as in the [installation guide](../../environment/README.md).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$env_root/venv/bin/python" -I -B -m unittest discover -s tests -p 'test_copula_fitting.py' -v
```

The test file provides executable examples of both fits on synthetic 4×5
and 6×7 sparse couplings. It checks direct spatial quadrature, moving-query
finite differences, time derivatives, objective components, gradients on
two grids, independent rank evaluation, constrained selection and fallback.
These fixtures establish implementation behavior only.
