# Weighted expression paths

`axolotl.optimal_transport.support.CouplingSupport.from_coupling` takes a rectangular
SciPy sparse float64 joint probability matrix and both ordered observation axes.
Duplicate coordinates sum to one edge. Every positive edge retains its mass.
The row-major edge ordinal identifies a path within its coupling. Source and
target indices may repeat and refer to the original observations.
`axolotl.paths.interpolation.straight_batches(paths, source, target, times, batch_size=..., mass_tolerance=...)` checks the two expression
populations’ observation order, feature order and marginals and yields an ordinal slice and a tensor
with axes (edges, parameter values, genes). Use the corresponding slice of
`mass` for population summaries. The continuous definition is linear in the
expression parameter on [0, 1]. Use `encode_states` for recomputed latent states.
The released latent observations used to establish the coupling are separate inputs.

Within a selected grade, `axolotl.population.population_weights(ids)` assigns equal cell mass.
Supply `donors` keyed by original observation ID to give each donor equal mass
and distribute it uniformly across that donor’s eligible cells. Repeat the
construction independently at each grade. The returned axis follows `ids`.
`paths.as_sparse_coupling().sample(n, generator=rng)` draws original source
and target positions with replacement without densifying the joint law.

## Continuous grade populations

`axolotl.paths.landscape.WeightedLandscape` joins adjacent weighted plans
on ordered observation axes. For four grades its coordinate knots are 0, 1/3,
2/3 and 1. The local interpolation parameter in interval j is 3s − j.
This coordinate indexes configurations and has no biological time units.
At exact knots, queries return each observed atom with its consolidated mass.
Neighbouring plans must agree on that marginal within the specified tolerance.
At interior positions, each positive transport edge retains its original mass.
The source and target indices in each batch address the indicated grade axes.
Edge identities apply within one interval only.

Call `landscape.batches(s, interpolant=model, encoder=encoder, batch_size=128)`
to stream expression and recomputed latent states. Pass `interpolant=None` for
straight interpolation. Use aligned ExpressionPopulation inputs. Optional stored coordinates
remain separate. At boundaries and interior positions the same supplied encoder
evaluates expression. Pass encoder=None for expression alone.

See [population and marginal contracts](population_marginals.md) for axis and assignment rules.

## Current continuous evaluation

For an encoder F and an expression state (q,u), `instantaneous_energy` evaluates
the latent squared speed at F(q) with velocity J_F(q)u and the expression
squared speed ‖u/S‖². `integrate_energy` uses an explicitly supplied
Gauss–Legendre order and panel count on [0,1]. `piecewise_energy` integrates
each uniform expression segment with its exact constant velocity and the
correct global time factor. Increasing quadrature resolution preserves the
path representation. Check convergence separately for each relevant path,
including extremes. A finite rule provides a numerical estimate.

In axolotl.paths.interpolation, straight_path and sample_path use uniform
parameter knots (pairs × knots × features). In axolotl.paths.energy,
straight_state returns the line and its constant derivative. encode_states
preserves leading axes, dtype and device. Use a deterministic frozen pointwise
encoder with [Euclidean or RBF geometry](geometry.md). The diagonal
reference_scale uses sample standard deviations floored at the lower median
of positive values. Constant references are invalid.

In axolotl.paths.progress, sample_progress inverts per-pair cumulative lengths
on a uniform grid, choosing the rightmost knot on interior plateaus.
It evaluates expression before encoding. Each path needs positive total length.
For shared times, cumulative_arc_lengths integrates supplied speeds (time × rows)
by trapezoids. population_progress averages absolute lengths equally across
rows before normalization. This assumes equal row weights. Stationary rows
are permitted if the population moves. select_boundary_times uses linear
inversion, the earliest interior plateau time and fixed endpoints.

## Shared expression interpolant

`axolotl.paths.interpolant.ExpressionInterpolant` takes a positive expression
feature scale and the existing MLP configuration, whose dimension here is the
number of ordered expression features. Inputs are nonnegative row-aligned
expression endpoints and one scalar parameter in [0,1] per pair. Callers retain
observation and feature identities. The residual MLP consumes both standardized
endpoints and time. Hidden layers use SELU or SiLU with private seeded uniform initialization
on [−1/√fan-in, 1/√fan-in]. The output layer starts at zero.

With scale S, residual φ and w=t(1−t), the preactivation is
x=(1−t)a+tb+wSφ. Interior coordinates are τ softplus(x/τ), τ=εwS
(elementwise), with exact endpoints and one-sided time derivatives there.
`position_and_velocity` returns q and ∂q/∂t. `encoded_state` additionally
returns F(q) and J_F(q)∂q/∂t through differentiable Jacobian-vector products.
The caller supplies a frozen row-wise encoder. Exact straight interpolation
uses the unsmoothed line. For zero residual the standardized smoothing error
per feature is at most ε log(2)/4. Expression coordinates can exceed the
endpoint range. Generated excursions describe the fitted interpolant.

The feasibility objective averages instantaneous latent and standardized
expression squared speeds over uniformly sampled times and coupling-sampled
endpoint pairs. Each term is divided by its own pair-specific integrated
straight energy, using the same latent metric for its numerator and denominator.
The expression term is multiplied by the explicit nonnegative expression_weight. Both denominators must be positive. The experiment records the metric, scale, pair partition, quadrature, seeds,
optimizer and checkpoints externally.

Use the weighted population interface above to sample
paired row positions from an aligned joint law. For each draw, gather the
straight integrals for that same edge. Estimate them with the
continuous evaluator above and check convergence before caching.
Independent evaluation should use a separately refined rule and report
unresolved discrepancies. The following single-pair example exercises the
training interface on synthetic coordinates.

```python
import torch
from axolotl.geometry import EuclideanGeometry
from axolotl.paths.energy import integrate_energy, straight_state
from axolotl.paths.interpolant import ExpressionInterpolant, InterpolantConfig
from axolotl.paths.objective import sampled_objective

a = torch.tensor([[0., 1.]], dtype=torch.float64)
b = torch.tensor([[2., 1.]], dtype=a.dtype)
s = torch.ones_like(a[0])
metric = EuclideanGeometry()
model = ExpressionInterpolant(s, InterpolantConfig(feature_dim=2, hidden_dims=(8,), seed=1),
                             epsilon=1e-3)
with torch.no_grad():
    baseline = integrate_energy(straight_state, a, b, torch.square, metric, s,
                                order=3, panels=2)
loss = sampled_objective(model, a.new_tensor([0.25]), a, b, torch.square, metric,
                         baseline, expression_weight=1.)
loss.backward()
```
