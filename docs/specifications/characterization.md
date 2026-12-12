# Continuous population characterization

The array-based estimators below use finite float64 inputs. The PyTorch
discrepancy functions also accept float32 inputs and compute in float64. Rows are observations, positive
transport edges or panel occurrences. Columns are ordered features.
Preserve row and feature order when passing arrays. Array-only routines cannot
detect an upstream permutation. Use the [population contracts](population_marginals.md)
and the bound continuum selections below when associating results.

## Description and evaluation

In `axolotl.characterization.statistics`, feature_statistics returns weighted
means, population variances and exact-zero probabilities. paired_changes
summarizes end minus start for the same rows. Supply normalized weights.
Use marginals.intervals, midranks and empirical_quantile for weighted laws.

Covariance uses denominator N for sampled rows, counting repeated draws.
weighted_covariance sums weighted residual outer products with total mass one.
Labels select within-group centring. Group means use conditional weights,
while residuals retain original masses. Zero-mass groups contribute nothing.
No degrees-of-freedom correction applies. Constant columns have zero variance.
association returns NaN for SD products at or below 1e−24. evaluation.common_mask
intersects finite strict-upper pairs across the supplied correlation matrices.
Pass the saved mask to pearson_mae for a fixed comparison. Empty masks and
undefined selected correlations produce NaN. Recomputing the mask changes
the evaluated pair set. The fitting loss has separate baseline eligibility,
regularized denominators and squared errors.

evaluation.compare requires aligned feature names and raw nonnegative
populations. Pass weights=None for equal-occurrence samples or two explicit
probability vectors for full laws. Divide by the same positive feature scale
for per-feature Wasserstein-1, variance trace ratio and energy. Cell totals
use raw units and sparsity uses the fraction of exact zeros. Zero reference
trace makes the ratio undefined and raises. Energy is twice the cross mean
Euclidean distance minus both within means, with product masses and zero
within diagonals included. There is no square root of this discrepancy.
The separate discrepancy.gaussian_mmd uses the diagonal-excluding
unbiased squared estimator and retains negative values.

For sampled panels only, neighbours=k returns each query's mean distance to
k nearest reference occurrences and the reverse coverage distances, with
P50/P90. The caller ensures independent populations. Duplicates count.
The archived Gram formula clips negative squared roundoff to zero. It can
leave small positive cross-distances for identical rows. Within diagonals
are explicitly zeroed. Distance blocks bound memory, while work remains
quadratic. Covariance requires quadratic feature storage only when requested.

## Paths and refinement

In characterization.dynamics, derivative solves the local quadratic moment
equations on three distinct knots, one-sided at endpoints. It returns
per-feature changes per unit progress and a row floor of machine epsilon
times the sum of absolute stencil weights times state norms. Pass either
raw or standardized states consistently, including endpoints. geometry
reports speed and chord alignment. transverse_velocity removes the component
parallel to the assigned chord. Unresolved directions yield NaN. Coherence
excludes undefined pairs and returns defined counts. distinct_neighbours
collapses repeated edge ordinals, checks equal coordinates and uses stable
squared Euclidean ordering on sorted edge IDs, excluding the query itself.
random_pairs samples distinct nonself controls per query using an explicit seed.

refinement takes decreasing nested integer strides on [0,1] and evaluates
only grids containing the probe knot. It retains left/right gaps, zero
switches, velocity differences and cosines. verify_derivative checks an
aligned analytical or refined reference with caller-supplied absolute and
relative tolerances. Resolution is local. A stencil crossing a kink can
return a finite value even without a unique derivative. These are individual
path derivatives in progress coordinates. They imply neither biological
time nor a learned state-dependent velocity field.

## Storage and indexed access

Use axolotl.continuum.Axes(support, features, progress, scale, draws=None).
save(root, axes, columns) takes a fresh directory and an iterable yielding
(feature name, raw matrix) in feature order. Each matrix spans all knots
by full canonical edges. Include actual endpoint states. The producer must
supply the declared edge and knot order. For sampled storage, pass draws
as full-support ordinals. Each occurrence receives equal weight, including
repeats. Full storage uses original support mass. The read-only NPY layout
is feature × progress × retained row. Storage costs eight bytes per value
plus axes. Writing requires one full feature at a time.

Open Continuum(root, expected=axes) to check all axes exactly. The completion
record binds the ordered metadata digest to a unique realization filename.
It does not checksum the entire payload. Preserve the directory as immutable.
Only requested values are read and validated. Use the same Selection for
every stencil read. Retain the selection, knot, stride and estimator with any
exported results. No derivatives are stored. Different realizations may share
axes. A Selection rejects a different realization.

```python
from axolotl.characterization.dynamics import derivative
from axolotl.continuum import Continuum

def velocity(root, axes, rows, knot):
    data = Continuum(root, expected=axes)
    selection = data.selection(coordinates="standardized", rows=rows)
    return derivative(data.axes.progress, knot, lambda i: selection.read(data, i))
```

See tests/test_characterization.py for synthetic generation, reopening,
nonuniform derivatives and independent statistical calculations.

## Population discrepancy

In axolotl.characterization.discrepancy, nearest_neighbours uses exact float64
Euclidean distances with reference-order ties. Supply one excluded reference
index per query (−1 for no match). Equal coordinates alone never establish
identity. reference_bandwidth is the median over unordered off-diagonal
Euclidean distances, averaging the two middle values for even counts.
For n reference rows, `reference_bandwidth()` materializes and sorts all
n(n−1)/2 float64 distances. Memory is quadratic in n, including sorting
workspace. The block size in `gaussian_mmd()` bounds its pairwise working
arrays to a block at a time and does not reduce bandwidth-selection memory.

gaussian_mmd returns signed unbiased squared estimates and their arithmetic
mean for explicit positive bandwidths. For each Gaussian kernel with exponent
−d²/(2σ²), sum off-diagonal within-sample terms divided by m(m−1) and n(n−1)
and subtract twice the full cross sum divided by mn. Blockwise float64 sums
require at least two rows per population. Callers enforce disjoint identities.
Unbiasedness assumes independent draws. Donor-dependent results are descriptive.
