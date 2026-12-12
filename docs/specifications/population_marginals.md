# Population and marginal contracts

## Axes and joint mass

`axolotl.population.ExpressionPopulation` binds nonnegative finite expression
(observations × features) to unique ordered string axes and row probabilities.
Optional coordinates have the same observation order and a required representation
name. Distinguish released coordinates from encoder outputs. Callers establish
row provenance before passing tensors. Float32 and float64 tensors share a
device. Weight sums allow absolute error max(1e−12, dtype epsilon). Treat inputs
as read-only. The existing paired encoder output type remains specific to paths.

`optimal_transport.support.CouplingSupport.from_coupling` uses the
[weighted path contract](weighted_molecular_paths.md). Edge identity is the
ordinal within a specific ordered plan. Repeated observations share their
original IDs. Use validate_populations with an explicit absolute tolerance
before indexing. Preserve the plan, both ordered axes, feature order and
masses with assignments. No implicit reordering or renormalization occurs.

## One feature at a time

In `axolotl.marginals`, use finite real vectors and aligned nonnegative
float64 probabilities summing to one within 1e−12. Stable sorting and exact
ties give intervals [mass below, mass through] and their midpoint ranks.
The terminal bound is exactly one. Empirical quantiles take the first
positive-weight observation reaching u, with the minimum at u=0.
Zero-weight rows carry no probability. Use positive support for spline fitting.

For nonnegative endpoint expression x, set p to the upper rank of zero
(or zero if absent). For x>0 sort assigned ranks and form knots
((u−p)/(1−p), x), padded by (0,0) and (1,max x). Require strictly increasing
knot positions and nondecreasing values. Use float64 PCHIP slopes with
initial derivative replaced by zero in the cubic Hermite spline. Evaluate
only on [0,1]. An all-zero endpoint gives the historical zero continuation.
Duplicate positive rank knots and unresolved boundary knots are unsupported.

At progress t in [0,1], zero_mass linearly interpolates p. hurdle_quantile
returns zero through that probability, then interpolates the two splines
at the same rescaled positive percentile. This differs from the step inverse.

## Persistent assignments and reference identities

Use `auxiliary.sample_auxiliaries` once per feature on the complete ordered
support with explicit NumPy generators. Retain both float64 vectors across
progress and batching. Use the same uniform fraction ξ in [0,1) at both
endpoints via assigned_ranks = lower + ξ (upper − lower). The triangular
variate is the first uniform vector minus the second from the noise stream.
Store assignments or exact initial generator states, order and draw counts.

The benchmark input convention in `experiments/sampling.py` uses PCG64
[20261210,1,j] and [20261210,4871,j]. For the 16 integer linspace feature
positions the first stream instead advances seed 20261210 by 33 times
the position ordinal times edge count. Original artifact names remain external.

| Canonical identifier | Benchmark provenance |
|---|---|
| ot_linear | OT-Linear |
| rank_copula | Smoothed zero-centre correction |
| rank_energy_copula | Update 8, Experiment 1 Dep-Copula |
| expression_anchored_copula | Block A, Mol-Copula |
| dependence_regularized_copula | Selected Block B, later Dep-Copula |

These mappings document identities only. Reference formulae follow the
analytical interval transport marginal.inc and the frozen application kernels.
Synthetic checks in tests/test_population_contracts.py cover alignment,
ties, boundaries, the hurdle and both assignment streams.

See [continuous copula generation](copulas.md) for preparation and forward evaluation.

See [continuous characterization](characterization.md) for full populations,
sampled panels, distribution comparisons and numerical derivatives.
