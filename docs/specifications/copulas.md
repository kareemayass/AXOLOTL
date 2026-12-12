# Continuous copula generation

Use the [population and marginal contracts](population_marginals.md). Each
prepared column spans the complete ordered positive support. Assemble columns
in the population's feature order. Work one feature at a time to bound memory.
All computations use CPU float64. Float32 observations are promoted with their
original precision. Treat populations, support and prepared arrays as read-only.

## Preparation and evaluation

The following synthetic example uses the reviewed CPU environment and a C++17
compiler. Set CXX to the compiler executable if needed. Build once per run in
a new external location. Retain the returned provenance with durable builds.
Only load trusted libraries.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.sparse import coo_matrix

from axolotl.auxiliary import sample_auxiliaries
from axolotl.copulas.native import build, native_cdf
from axolotl.copulas.population import PopulationPair
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.population import ExpressionPopulation

a = ExpressionPopulation(torch.tensor([[0.], [2.]]), ("a", "b"), ("x",),
                         torch.tensor([.25, .75]))
b = ExpressionPopulation(torch.tensor([[1.], [3.]]), ("c", "d"), ("x",),
                         torch.tensor([.5, .5]))
law = coo_matrix([[.25, 0.], [.25, .5]])
plan = CouplingSupport.from_coupling(law, a.observations, b.observations)
pair = PopulationPair(a, b, plan, mass_tolerance=1e-12)
xi, noise = sample_auxiliaries(len(plan.mass), np.random.default_rng(3),
                               np.random.default_rng(4))
path = pair.prepare("rank_copula", "x", xi, noise)
with TemporaryDirectory() as folder:
    lib = Path(folder) / "cdf.so"
    receipt = build(lib)
    cdf = native_cdf(lib)
    states = [path.evaluate(t, cdf, edges=np.array([2, 0])) for t in (0., .3, 1.)]
```

For fitted methods supply a FittedFeature(method, feature, fingerprint,
coefficients, assignment_digest) recorded at fitting. Compute pair.fingerprint(feature, scale=scale,
context=context) with the original inputs. It binds the observation and feature
axes, support indices, masses, endpoint column values, scale and ordered context
matrix. Verify coefficient origin separately. Dependence fitting records a separate
SHA-256 of the full ordered float64 ξ vector followed by the triangular noise
vector for each feature, including fallback states. Retain the original arrays
or reproducible stream specifications alongside the digest. Exact evaluation
requires matching both hashes. A deliberately different draw requires
`allow_new_assignments=True` in pair.prepare. Record those new draws and label
the result as reassigned. The original fit identity remains intact. A missing
dependence digest cannot establish provenance. Rank energy integrates the
auxiliary population independently of individual draws, so rank coefficients
can be evaluated with any admissible assignments. Reproducing specific
realized trajectories still requires the original draws.
Marginal splines are derived once from these assignments and endpoint columns.
Use path.prescribed(t, u) for the marginal alone.

## Auxiliary laws

Let k=t(1−t). Both families add 0.16 k² Z using persistent triangular Z.
B is the weighted-column-centred tensor product of clamped cubic B-splines
on endpoint midranks with simple knots 1/3 and 2/3, target index varying fastest.

* rank_copula linearly interpolates rank interval centres and widths.
  rank_energy_copula adds k Bθ to centres with 36 coefficients. Restore the
  unshifted weighted mean and variance by a common affine transformation
  before smoothing. Include width squared divided by 12 in the second moment.
* expression_anchored_copula interpolates bounds x/scale + 0.01 times
  the corresponding rank bound, with positive endpoint-derived feature scale.
  dependence_regularized_copula translates both bounds by
  k [B, context] θ [1, 2t−1]ᵀ. Supply edge-by-d context in fitted column order
  and (36+d)-by-2 coefficients. The second mode vanishes at the midpoint.

At interior progress, compute the weighted sum of uniform-interval CDFs
convolved with the triangular law at each assigned query. Apply the hurdle
quantile after correcting against all edges. Indexed outputs preserve repeats
and order. At endpoints use assigned ranks directly. Reject unresolved widths
and smoothing. Rank mass tolerance is 1e−9 with admissible ranks [0,1+1e−12].
Anchored mass and rank tolerance is 1e−7 with clipping after validation.

The rank evaluator permits upper roundoff through 1+1e−12 and extrapolates
the positive spline for that case. It rejects overshoot on all-zero support.
The public hurdle quantile itself accepts only probabilities in [0,1].

The packaged [cdf.cpp](../../src/axolotl/copulas/cdf.cpp) has SHA-256
`c820d7fc3d234aa23278c9d189ec318d3a7de0e5e5b94dd0f3127ea6101479e9`.
It extracts the density channel of the original production source (SHA-256
`c538fb269bdf5d9babead6f52167b9d5318c2df51a7e15aff1026442f3701755`).
Six events per edge, local polynomial integration and compensated accumulation
give O(E log E) work and O(E) storage. No dense pair matrix is needed.

See [copula fitting](copula_fitting.md) for the native fitting build, statistical
inputs, optimization, selection and synthetic verification contracts.
