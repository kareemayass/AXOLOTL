# AXOLOTL technical reference

**Anchored Exploration of Latent Trajectories for Therapeutic Learning**

This guide covers the current implementation of continuous population
generation, fitting and characterization. The broader research motivation
extends to therapeutic learning.

## Installation and examples

Use native macOS ARM64 (12 or later) or Linux x86_64, Bash, uv 0.13.6 and
a C++17 compiler. Set `CXX` to a compiler executable if needed. Start in
the checkout and choose a dedicated external directory. Setup installs the
wheel and checks its sources, dependency versions and native kernels.

```bash
export PATH="$HOME/.local/bin:$PATH"
repo="$PWD"
env_root="$HOME/.local/share/axolotl/framework-cpu"
uv python install "$(cat environment/python-version)"
bash scripts/setup_cpu.sh --env-root "$env_root"
py="$env_root/venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$py" -I -B "$repo/examples/population_generation.py"
"$py" -I -B "$repo/examples/copula_fitting.py"
"$py" -I -B "$repo/examples/continuum_characterization.py"
```

| Synthetic example | What to inspect |
|---|---|
| [Population generation](../examples/population_generation.py) | Compare weighted means along straight and rank paths. The example checks individual edge states at both endpoints. |
| [Copula fitting](../examples/copula_fitting.py) | Inspect independent paired energy reductions, their sampling uncertainty, the dependence selection decision and off-grid evaluations. |
| [Continuum characterization](../examples/continuum_characterization.py) | Reopen a temporary grid, select rows and features, compare weighted populations and check straight-path derivatives against the known chord. |

The examples use no research inputs. The first two compile packaged kernels
in temporary directories. The third discards its synthetic continuum on exit.
See [CPU installation](../environment/README.md) for platform locks and the
macOS PyTorch wheel metadata exception.

## A minimal weighted path

Run with the installed interpreter. The synthetic populations have two and
three observations respectively. Their single feature uses the same units.
Each positive entry in the optimal plan defines one path. Weight its state
by the entry's probability even when several edges share an observation.

```python
import torch

from axolotl.optimal_transport import ExactOT, global_coupling
from axolotl.paths.energy import straight_state

a = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
b = a.new_tensor([[0.0], [1.0], [2.0]])
plan = global_coupling(
    a, b,
    solver=ExactOT(max_iterations=100, marginal_tolerance=1e-12, num_threads=1),
    source_weights=a.new_tensor([0.4, 0.6]),
    target_weights=a.new_tensor([0.2, 0.3, 0.5]),
)
mass = plan.probabilities
midpoint, velocity = straight_state(
    torch.full_like(mass, 0.5), a[plan.rows], b[plan.columns]
)
torch.testing.assert_close(mass @ midpoint, a.new_tensor([1.25]))
torch.testing.assert_close(mass @ velocity, a.new_tensor([0.1]))
```

Here the source mean is 1.2 and the target mean is 1.3. The mean derivative
is 0.1 expression units per unit progress. This check follows from linearity
and conservation of both marginals. It says nothing about covariance or
cellular heterogeneity.

## A minimal distribution comparison

This independent synthetic example compares two equally weighted samples
in the same feature order. Moving both observations to the reference mean
preserves the mean exactly while removing all variance.

```python
import numpy as np

from axolotl.characterization.evaluation import compare

reference = np.array([[0.0, 2.0], [2.0, 0.0]])
generated = np.ones_like(reference)
scores, details = compare(
    generated,
    reference,
    features=("a", "b"),
    reference_features=("a", "b"),
    scale=np.ones(2),
    weights=None,
    neighbours=None,
)
np.testing.assert_allclose(details["gene_w1"], [1.0, 1.0])
assert scores["total_w1"] == 0.0
assert scores["variance_ratio"] == 0.0
```

Both configurations still have total expression two. A perfect match in
cell totals can therefore conceal losses of feature-level variability.

## Public interfaces and specifications

Import paths below are relative to `axolotl`. Each linked specification
defines the corresponding mathematical and numerical conventions.

| Operation | Principal entry points |
|---|---|
| [Bind observations and features](specifications/population_marginals.md) | `population.ExpressionPopulation` stores nonnegative observations × features, ordered IDs, probabilities and optional aligned coordinates. `population.population_weights` supports uniform and equal-donor weighting. |
| [Establish correspondence](specifications/optimal_transport.md) | `optimal_transport.global_coupling` uses `ExactOT` or `SinkhornOT`. `optimal_transport.support.CouplingSupport` binds ordered positive edges to both ID axes. Use `validate_populations` before indexing. |
| [Prepare marginals](specifications/population_marginals.md) | `marginals.intervals`, `midranks` and `empirical_quantile` describe weighted empirical laws. `zero_mass`, `positive_quantile` and `hurdle_quantile` construct the continuous positive part separately from the zero atom. |
| [Generate copula paths](specifications/copulas.md) | `auxiliary.sample_auxiliaries` supplies persistent draws. `copulas.population.PopulationPair.prepare` returns one feature path with `ranks`, `prescribed` and `evaluate`. Build the CDF with `copulas.native.build` and load it with `native_cdf`. |
| [Fit and verify](specifications/copula_fitting.md) | `copulas.rank_energy.fit_rank` fits feature-specific coefficients. `copulas.dependence.fit_dependence` uses a `DependenceProblem`, explicit settings and velocity checks. `copulas.verification` exposes independent energy and finite-difference checks. |
| [Evaluate geometric alternatives](specifications/paths.md) | `paths.interpolation.straight_batches`, `paths.landscape.WeightedLandscape`, `paths.interpolant.ExpressionInterpolant`, `paths.energy.integrate_energy` and `paths.objective.sampled_objective` support direct paths and differentiable encoder composition with [Euclidean or RBF geometry](specifications/geometry.md). |
| [Store and characterize](specifications/characterization.md) | `continuum.save` and `continuum.Continuum` bind states to `Axes`. Use `characterization.statistics.feature_statistics`, `evaluation.compare`, `discrepancy.gaussian_mmd`, and `dynamics.derivative`, `refinement` and `coherence` within the characterization package. |

### Method identifiers

- `ot_linear` denotes straight expression interpolation on coupled endpoints.
  Use the paths interface. It is not a method argument to `PopulationPair.prepare`.
- `rank_copula` interpolates rank intervals with persistent auxiliary draws.
  `rank_energy_copula` adds fitted centre corrections.
- `expression_anchored_copula` uses scaled expression and rank bounds.
  `dependence_regularized_copula` adds fitted translations using endpoint
  context and supplied statistical targets. Inspect `result.accepted` before
  describing the selected state. A rejected candidate yields zero corrections.

## Repository map

- [src/axolotl](../src/axolotl/) contains the scientific package and native sources.
- [examples](../examples/) contains the three standalone demonstrations.
- [docs/specifications](specifications/) contains method contracts and the
  [research design](specifications/research_design.md).
- [tests](../tests/README.md) describes asset-independent regression coverage.
- [pyproject.toml](../pyproject.toml), [environment](../environment/),
  [scripts](../scripts/) and [CI](../.github/workflows/ci.yml) define package
  metadata, CPU locks, installation, verification and automated checks.

## Limits and validation requirements

- Both transport solvers use dense costs. Sparse exact output still requires
  dense solver workspace. Exact OT uses CPU float64. Sinkhorn also accepts
  float32. The minibatch strategy samples uniformly.
- Copula evaluation uses CPU float64 and the complete ordered edge mixture
  even for indexed queries. A finite realization can differ from its prescribed
  marginal. Preserve edge ordering, feature scales, draws, context and fitted
  coefficients. A fingerprint cannot reconstruct missing inputs.
- The fixed spline basis has 36 columns. Dependence fitting adds configurable
  context. Check temporal quadrature independently and inspect refinement
  before interpreting descent. Reduced fitting loss does not establish
  improved recovery of observed dependencies.
- Stored continua contain sampled states. Arbitrary progress evaluation needs
  the generating construction. Metadata checks do not authenticate the entire
  numerical payload. Retain external checksums and immutable outputs.
- A normalized progress derivative is not a biological rate. Kinks and
  near-stationary paths can leave directions unresolved. Verify the chosen
  grid and distinguish Monte Carlo uncertainty from donor or training variation.
- Before release, verify Linux CI on the intended revision and establish
  redistribution permissions and a license. GPU and HPC execution remain
  unverified.
