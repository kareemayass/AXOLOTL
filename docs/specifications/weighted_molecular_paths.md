# Weighted molecular populations and paths

`axolotl.optimal_transport.support.CouplingSupport.from_coupling` takes a rectangular
SciPy sparse float64 joint probability matrix and both ordered observation axes.
Duplicate coordinates sum to one edge. Every positive edge retains its mass.
The row-major edge ordinal identifies a path within its coupling. Source and
target indices may repeat and refer to the original observations.
`axolotl.molecular.weighted.straight_batches(paths, source, target, times, batch_size=...)` checks the two molecular
populations' observation and gene order and yields an ordinal slice and a tensor
with axes (edges, parameter values, genes). Use the corresponding slice of
`mass` for population summaries. The continuous definition is linear in the
molecular parameter on [0, 1]. Use `encode_states` for recomputed latent states.
The released latent observations used to establish the coupling are separate inputs.

Within a selected grade, `axolotl.population.population_weights(ids)` assigns equal cell mass.
Supply `donors` keyed by original observation ID to give each donor equal mass
and distribute it uniformly across that donor’s eligible cells. Repeat the
construction independently at each grade. The returned axis follows `ids`.
`paths.as_sparse_coupling().sample(n, generator=rng)` draws original source
and target positions with replacement without densifying the joint law.

## Continuous grade populations

`axolotl.molecular.landscape.WeightedLandscape` joins adjacent weighted plans
on ordered observation axes. For four grades its coordinate knots are 0, 1/3,
2/3 and 1. The local interpolation parameter in interval j is 3s − j.
This coordinate indexes configurations and has no biological time units.
At exact knots, queries return each observed atom with its consolidated mass.
Neighbouring plans must agree on that marginal within the specified tolerance.
At interior positions, each positive transport edge retains its original mass.
The source and target indices in each batch address the indicated grade axes.
Edge identities apply within one interval only.

Call `landscape.batches(s, interpolant=model, encoder=encoder, batch_size=128)`
to stream molecular and recomputed latent states. Pass `interpolant=None` for
straight interpolation. Supply observed populations with cached coordinates
from the same encoder, ordered features and a common molecular representation.

See [population and marginal contracts](population_marginals.md) for axis and assignment rules.
