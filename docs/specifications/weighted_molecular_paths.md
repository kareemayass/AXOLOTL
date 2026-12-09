# Weighted molecular populations and paths

`axolotl.molecular.weighted.WeightedPaths.from_coupling` takes a rectangular
SciPy sparse float64 joint probability matrix and both ordered observation axes.
Duplicate coordinates sum to one edge. Every positive edge retains its mass.
The row-major edge ordinal identifies a path within its coupling. Source and
target indices may repeat and refer to the original observations.
`batches(source, target, times, batch_size=...)` checks the two molecular
populations' observation and gene order and yields an ordinal slice and a tensor
with axes (edges, parameter values, genes). Use the corresponding slice of
`mass` for population summaries. The continuous definition is linear in the
molecular parameter on [0, 1]. Use `encode_states` for recomputed latent states.
The released latent observations used to establish the coupling are separate inputs.

Within a selected grade, `population_weights(ids)` assigns equal cell mass.
Supply `donors` keyed by original observation ID to give each donor equal mass
and distribute it uniformly across that donor’s eligible cells. Repeat the
construction independently at each grade. The returned axis follows `ids`.
`paths.as_sparse_coupling().sample(n, generator=rng)` draws original source
and target positions with replacement without densifying the joint law.
