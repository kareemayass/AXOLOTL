# Technical test boundaries

Run after installing the approved environment and package:

```bash
/external/environment/venv/bin/python -m unittest discover -s /path/to/AXOLOTL/tests -v
```

The standard-library suite tests specification drift, manifest parsing and source
hash failures, path/symlink isolation, environment ownership, dependency version
drift, command failure behavior, installed lightweight package ownership/imports
and Gitignore protections. Any generated content is explicitly synthetic
software-test input in temporary directories, never experimental evidence.
Remote reads are mocked; tests do not need internet, research data, GPUs or
training. The repository must be a Git checkout for the Gitignore test.

The separate `scripts/check_environment.py` command performs the real 48
upstream/dependency imports, dependency check and installed-source verification.
Neither suite restores models or establishes scientific validity. Future
asset-backed integration and approved scientific validation must remain opt-in,
outside ordinary test discovery, and must report missing assets as unrun rather
than passing.

The read-only H5AD inspector's tests additionally require the lightweight
`[inspect]` extra with `environment/inspection.txt` constraints. They construct
small, explicitly synthetic dense/sparse/nullable/raw/link fixtures in temporary
directories. They test hashes, ordered fingerprints, privacy, bounded reads,
output isolation, malformed inputs and original byte/mtime preservation. No
manuscript file is accessed. The same unittest command works in the separate inspection environment,
where geometry tests are skipped if their dependencies are absent.

`test_characterization.py` adds explicitly synthetic six-cell CSR/annotation
fixtures. Tests cover aggregate replication/cross-tab counts, missing and
conflicting identifier associations, required cell-type mappings, exact
biological category preservation, unchanged input bytes/timestamps, ordered fingerprints,
exact gene exports and missingness, CSR validity and numerical descriptors,
bounded oversized-row reads, latent variance, exact UMAP comparisons, unsafe
links, malformed inputs and exclusive external outputs. No real manuscript
annotations, identifiers, expression values or experimental results are used.

`test_geometry.py` checks local metric identities, explicit matrix agreement,
broadcasting, gradients, deterministic seeded fitting under controlled CPU
conditions, degenerate-cluster errors, and fitted-state round trips. Its
synthetic semicircle tests movement costs on and off the curve. The geometry
evaluation checks require PyTorch, and fitting checks additionally require
scikit-learn. For controlled CPU thread counts, run from the checkout with
the approved interpreter.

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
Run the synthetic checks from the checkout in the managed CPU environment.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$env_root/venv/bin/python" -m unittest discover -s tests -p test_conditional_interpolant.py -v
```

`test_metric_flow_matching.py` checks analytical objectives, private RNGs,
fixed validation supervision, best-state restoration, and frozen dependencies.
Independent times test a known translation, a quadratic path, and a fitted
synthetic RBF semicircle path. Run with the managed CPU interpreter.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$env_root/venv/bin/python" -m unittest discover -s tests -p test_metric_flow_matching.py -v
```

`test_ode_integration.py` checks analytical solutions, time boundaries,
population batching and preservation of model state. A single-pair synthetic
semicircle checks integration of a fitted velocity field. In the managed
CPU environment, run with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$env_root/venv/bin/python" -m unittest discover -s tests -p test_ode_integration.py -v
```

`test_trajectory_segmentation.py` verifies constant and variable speed,
absolute population averaging, plateau selection, zero movement and
precision, and a synthetic semicircle with a fitted RBF metric. Boundary
state tests exercise ODE reintegration and preservation of model state
and population order.
