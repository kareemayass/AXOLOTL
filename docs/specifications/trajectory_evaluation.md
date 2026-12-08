# Trajectory evaluation and the original IPF latent-space trajectory pilot

The population trajectory comparison uses the methods and partitions in the
[research design](research_design.md). Evaluation happens in the released
latent coordinates and, once verified, in observed expression units.
Latent diagnostics use all 64 original dimensions for the initial IPF
experiment. UMAP is reserved for visualization.

The IPF-specific settings below record the original feasibility comparison.
The numerical diagnostics accept their parameters from the caller. The
archived three-arm held-out invocation used the checkout as its working
directory, the core interpreter in `$core` and the private pilot output
root in `$out` (containing the partition and fitted pilot artifacts).

```bash
PYTHONPATH="$PWD/src" "$core" -B scripts/evaluate_ipf_trajectory.py held-out \
  --partition "$out/partition" --fit "$out/fit-full-2048" --out "$out/eval" \
  --seed 521011 --source-size 321 --linear-targets 788 \
  --increments 8 --grids 17 33 65 129 --include-pilot-flows
```

The held-out command includes the two learned pilot flows only when
`--include-pilot-flows` is supplied. The repository reporting script adds
one safeguard to the archived producer: it requires the final JSON boolean
`completed: true` before creating any output. Intermediate metrics files
are written as each method finishes.

## Partition and references

The H5AD adapter reads `obsm/z`, `obs/stage`, `obs/final.ident`,
`obs/Subject.ID` and the ordered AnnData observation and feature indexes.
It verifies the input SHA-256, aligned axes, annotation encoding and
unique IDs. The stored coordinates keep their float64 values and order.
Expression values, graph edges and checkpoint tensors are outside this
adapter's read. The exact alveolar label is `FibroblastAlveolar`. The
control and IPF labels check the original disease-stage mapping.

Allocate the nearest global tenth by assigning each disease-grade and
cell-type stratum the floor of its tenth, then allocating the remaining
slots by descending fractional remainder and ordered stratum key. Sample
each stratum without replacement with an explicit NumPy PCG64 seed.
Both partitions retain original row order. The private partition artifact
retains the original integer donor field and observation IDs. The aggregate
manifest records stratum counts, row and feature fingerprints, hashes and seed.

Evaluation uses a shared initialization cohort from the held-out advanced
alveolar population. It excludes those cells and the entire healthy
linear-construction pool from both all-cell and alveolar analysis
references. The linear method computes a separate exact coupling to the
construction pool and draws one target conditional on each source row.
Keep source identity and selected construction rows in the private artifact.
The common healthy scoring reference is disjoint from the construction pool.
An actual held-out linear interpolation can access target cells during
trajectory construction. Both learned flows begin from the same source
cells and use only a velocity field learned on the training partition.

## Progress, support and identity

Use the existing [population-progress definition](trajectory_segmentation.md)
and a shared fitted RBF geometry. Calculate per-cell Euclidean and
Riemannian speeds and squared Riemannian speeds on an original time grid.
Trapezoidal integration gives lengths and energy. Convert uniformly
spaced normalized population-progress levels to method-specific times and
evaluate the trajectory at those times. Preserve the level, time and
absolute population-mean arc length. Choose the dense time-grid resolution
using a bounded convergence check. Geometric costs describe the paths.
They give no independent evidence of biological quality.

Compute exact Euclidean neighbours in row blocks. Resolve equal distances
by original reference order. `D_k` is the mean of the first `k`
distances; the alveolar fraction uses the same neighbours in the all-cell
panel. Report medians and quartiles for `k=15`, with `k=5,30` for
sensitivity. Use separate all-cell and alveolar-only reference panels.
Calibrate on real held-out cells in each panel, excluding query cells by
their original row identity. Real held-out alveolar cells additionally
calibrate the alveolar fraction in the all-cell panel. This fraction is
an evaluation outcome and leaves the learned trajectories free to explore
states with differing neighbour compositions.

## Squared MMD

Both sample sizes `m` and `n` must be at least two.

```text
MMD²ᵤ = sum(i≠j) k(xᵢ,xⱼ) / [m(m−1)]
      + sum(i≠j) k(yᵢ,yⱼ) / [n(n−1)]
      − 2 sum(i,j) k(xᵢ,yⱼ) / (mn)
k(x,y) = exp(−||x−y||² / (2σ²))
```

The exact quadratic-time implementation uses float64 blockwise
accumulation. All cross terms are retained. An estimate may be negative.
Report its signed value at each of `0.5σ₀`, `σ₀` and `2σ₀` and the
arithmetic mean. Compute `σ₀` as the median Euclidean distance over
unordered pairs in a seeded, balanced sample of real reference cells.
A zero or nonfinite bandwidth raises an error. Use separate bandwidth
samples for latent and expression spaces. Within one space and comparison,
keep bandwidths and estimator fixed across methods, progress and grades.

The IPF evaluation uses equal sample sizes for generated–real and
real–real comparisons. It reuses source positions across frames and methods
and the same fixed reference sample per grade. The real–real comparator
repeatedly draws two disjoint sets from one grade. Distinct comparisons
can reuse real cells. Store sample positions, seeds, individual bandwidth
results and the mean. Raw observation overlap is excluded within each
comparison. This statistic is descriptive because the assumptions behind
the estimator's theoretical unbiasedness cannot be established for the
donor-dependent observations. It is not a formal test or a biological
threshold. The disease grades are cross-sectional and carry no prescribed
trajectory ordering. [Gretton et al., JMLR 2012](https://jmlr.csail.mit.edu/papers/volume13/gretton12a/gretton12a.pdf) · [CellOT](https://doi.org/10.1038/s41592-023-01969-x)

## Decoder checks and intervention segmentation

`decoder_diagnostics` accepts an externally verified expected-expression
callable, an ordered expression reference and latent neighbours. It
checks gene ordering, expression shape and nonnegativity. It reports
cell totals, expected profiles, gene means, between-cell population
standard deviations, and each query's mean Euclidean discrepancy to
the observed expressions of its latent reference neighbours. For real
cells it can also report discrepancy to each cell's own observed
expression. Use the supplied observation units and retain the separate
calibration from real decoded cells. Assess distribution agreement with
the same MMD implementation and a reference bandwidth specific to
expression space.

At the time of the pilot, the checkpoint audit had established a historical
decoder parameter map, while the producing likelihood and expression scale
remained unresolved. Subsequent exploratory work characterized 20 fixed
segments using provisional additive decoded changes. Adaptive merging
remained deferred. Module 7 also supports pseudocount-adjusted log₂-fold
responses when a compatible expression scale and pseudocount are specified.
See the [segmentation and response decisions](research_design.md#population-trajectory-progress-and-segmentation)
and [Module 7 interface](transcriptional_characterization.md).
