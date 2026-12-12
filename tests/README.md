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

The path tests cover weighted support, shared boundaries, nonlinear encoder
JVPs, energy integration, reproducible private initialization, sampled loss,
endpoint derivatives and progress inversion. See [paths](../docs/specifications/paths.md).
The discrepancy tests check positional self-exclusion, reference-order ties,
bandwidth and signed squared MMD against explicit kernels. Population, copula,
fitting and characterization fixtures exercise the remaining framework
independently of historical experiment assets.
