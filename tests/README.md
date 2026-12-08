# Technical test boundaries

After installing the approved environment and package, use the `repo` and
`env_root` paths from the [quick start](../README.md#install-and-test):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$env_root/venv/bin/python" -m unittest discover -s "$repo/tests" -v
```

The standard-library suite tests specification drift, manifest parsing and source
hash failures, path/symlink isolation, environment ownership, dependency version
drift, command failure behavior, installed lightweight package ownership/imports
and Gitignore protections. Any generated content is explicitly synthetic
software-test input in temporary directories, never experimental evidence.
Environment tests mock remote reads. The ordinary suite includes small
synthetic CPU fits and needs no internet, research assets or GPUs. The Gitignore
test needs Git and a checkout. The wheel regression check uses uv when available.

The [Linux environment check](../environment/README.md#verification) performs the 48
upstream and dependency imports, checks dependency consistency and verifies
installed source. The [macOS check](../environment/README.md#macos-arm64-cpu-installation)
verifies the separate core environment. Unit tests may restore in-memory states from synthetic fits.
Checkpoint compatibility and scientific validity require separate evidence.
Research-scale experiments, asset-backed integration and scientific validation
require authorization and run outside ordinary test discovery. Report checks
with missing assets as unrun.

`test_geometry.py` checks local metric identities, explicit matrix agreement,
broadcasting, gradients, deterministic seeded fitting under controlled CPU
conditions, degenerate-cluster errors, and fitted-state round trips. Its
synthetic semicircle tests movement costs on and off the curve. The geometry
evaluation checks require PyTorch, and fitting checks additionally require
scikit-learn. For a focused test with controlled CPU thread counts, set `env_root`
to the managed environment root and run from the checkout. Change the file
pattern to select a different module.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$env_root/venv/bin/python" -m unittest discover -s tests -p test_geometry.py -v
```

`test_optimal_transport.py` uses synthetic populations and analytic transport
plans to check costs, marginals, solver failures, sample frequencies, and
restoration of sparse and dense couplings. Cost and sampling tests require
PyTorch. Solver tests also require POT from the approved CPU lock.

`test_conditional_interpolant.py` compares analytical and finite-difference
velocities with the JVP, checks fixed validation and best-state restoration,
and uses a synthetic RBF semicircle to check integrated energy, unchanged
geometry and coupling probabilities, seeded training and state restoration.

`test_metric_flow_matching.py` checks analytical objectives, private RNGs,
fixed validation supervision, best-state restoration, and frozen dependencies.
Independent times test regression on a known translation, a quadratic path,
and a fitted synthetic RBF semicircle path.

`test_ode_integration.py` checks analytical solutions, time boundaries,
population batching and preservation of model state. A single-pair synthetic
semicircle checks reconstruction of a conditional path from a fitted velocity field.

`test_trajectory_segmentation.py` verifies constant and variable speed,
absolute population averaging, plateau selection, zero movement and
precision, and a synthetic semicircle with a fitted RBF metric. Boundary
state tests exercise ODE reintegration and preservation of model state
and population order.

`test_transcriptional_characterization.py` checks analytic nonlinear decoding,
paired changes, population variability, threshold equality, log-fold changes,
batch equivalence, optional profile retention, numerical stability, decoder
state preservation and input validation on synthetic CPU tensors.

`test_perturbation_evaluation.py` verifies response and recovery metrics,
distinguishability, matching and repeated-run stability using analytical
software fixtures. `test_perturbation_evaluation_scale.py` checks 5,000 cells,
1,993 genes and 118 targets with sparse-valued fractional synthetic inputs.
See the [Module 8 validation report](perturbation_evaluation_validation.md).

`test_shared_execution.py` checks random stream construction, restoration of
module modes on success and failure, and independent model state snapshots.

`test_trajectory_evaluation.py` checks exact neighbour distances and self-exclusion,
independent kernel-matrix expectations for signed MMD²ᵤ, population geometric
progress and expected-expression diagnostics on synthetic fixtures.

The original IPF pilot fixtures also check partition allocation and ordering
and the final-report completion requirement.
