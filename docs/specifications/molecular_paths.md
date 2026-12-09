# Encoder-consistent molecular paths

A batch contains aligned source and target molecular matrices of shape (pairs, features). The caller selects endpoints and supplies a frozen deterministic pointwise encoder and geometry. The same constructor accepts a disease-interval pair or a recovery pair. No selection, coupling or reassignment occurs inside the optimizer.

`straight_path` places molecular knots at equal parameter intervals. Between knots, `sample_path` linearly interpolates molecular coordinates. `encode_states` applies the encoder to the interpolated states and preserves the leading pair and sample axes. In general this produces a curved latent path even for straight molecular interpolation.

## Current continuous evaluation

For an encoder F and a molecular state (q,u), `instantaneous_energy` evaluates
the latent squared speed at F(q) with velocity J_F(q)u and the molecular
squared speed ‖u/S‖². `integrate_energy` uses an explicitly supplied
Gauss–Legendre order and panel count on [0,1]. `piecewise_energy` integrates
each uniform molecular segment with its exact constant velocity and the
correct global time factor. Increasing quadrature resolution preserves the
path representation. Check convergence separately for each relevant path,
including extremes. A finite rule provides a numerical estimate.

## Historical chord approximation

For N uniform intervals with molecular displacements Δq and encoded displacements Δz, `historical_chord_measures` evaluates

- latent energy as N times the sum of squared metric norms of Δz at the **latent chord midpoints**;
- molecular energy as N times the sum of squared Euclidean norms of Δq divided componentwise by the supplied positive scale;
- individual step lengths in both metrics. Summing those lengths measures path shortening separately from changes in energy due to movement along the parameter grid.

This surrogate is superseded for scientific evaluation. The latent chord
midpoint need not be F(q) for any point on the segment. On the longest
healthy–mild edge, the archived 17-knot optimizer reduced its own energy
estimate to 2.384 million while independent integration of its saved path gave
238.241 million. The corresponding continuous straight energy was 86.137 million.
Legacy names emit a compatibility warning and retain their historical arithmetic.

The [geometry interface](geometry.md) accepts Euclidean or fitted RBF metrics. The tested molecular penalty is diagonal. Supply a feature scale explicitly. The historical `reference_scale` uses sample SD with the lower median of positive SDs as a floor. Unit scales implement unstandardized molecular energy.

## Historical constrained optimization

The tested objective divides each energy by its own value on the same straight path and weights the molecular term. A zero baseline energy makes this normalization undefined. The solver accepts per-pair, per-feature lower and upper bounds in original molecular units and pins both endpoints. Its optimization variable is the displacement from the straight path divided by feature scale. Bounds transform with that variable; the objective is evaluated in original molecular units.

`historical_optimize_path` uses per-pair spectral projected-gradient steps and backtracking. The first step is one. Subsequent step lengths use the squared step norm divided by the step–gradient-change inner product (denominator floor 1e-24, step limits 1e-5 and 1000). The line search halves rejected steps with Armijo coefficient 1e-4, absolute slack 1e-13 and at most 45 trials. These constants describe the extracted optimizer. Budget and optional stationarity tolerance are explicit. A batch stops early only when every pair meets that tolerance. The result includes actual update count, objective and unit-step projected-gradient infinity norm per pair. Finite-budget termination alone does not certify convergence.

## Progress and diagnostics

`historical_chord_progress` samples molecular states on a caller-sized uniform grid and computes the cumulative midpoint metric lengths separately for every path. `sample_progress` also accepts molecular step lengths at the original knots. It linearly inverts normalized cumulative length using the historical rightmost knot on an interior plateau. An entirely stationary path has undefined normalized progress. The sampled output contains parameter times, molecular coordinates and their recomputed latent coordinates. These per-pair grids differ from the shared population-progress grid in [trajectory evaluation](trajectory_evaluation.md). The existing nearest-neighbour diagnostics apply directly to the returned latent states, using the caller's chosen independent reference population.

## Frozen replay

The [pilot configuration](../../replay/molecular_pilot.json) records experimental choices independently of the package. See [external provenance and environment requirements](../reproducibility/historical_encoding.md). In the same reviewed CPU inference environment:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH="$PWD/src" "$inference" -B scripts/check_molecular_path_replay.py \
  --results "$results" --reports "$reports" --assets "$manuscript_assets"
```

This bounded regression reuses saved identities and verified arrays. It compares the 12-pair RBF and Euclidean optimizations, geometric and molecular arc readouts, and the 12 midpoint-start modal recovery paths with archived outputs. The regression uses a maximum absolute numerical discrepancy of 1e-10 in the units of each array. This is a software replay criterion. The selection of geometry, penalty, population, feasibility bounds, budget and evaluation resolution remains experiment-specific.
