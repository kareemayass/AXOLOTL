# AXOLOTL

AXOLOTL (Anchored Exploration of Latent Trajectories for Therapeutic Learning)
is a publication-oriented computational biology framework for learning
continuous trajectories between cellular populations and using associated
transcriptional changes to guide inverse therapeutic discovery. The repository
currently provides read-only H5AD inspection and characterization, Euclidean
and isotropic RBF geometry, balanced optimal transport, conditional
interpolants, and metric flow matching.

The provisional distribution is `axolotl-research` (`0.0.0.dev0`); its import
namespace is `axolotl`. The unrelated PyPI `axolotl` LLM trainer must not be
installed in the same environment. No public package publication or release
license is established at this stage.

## Development environment

The reviewed environment is **Linux x86_64, CPU, CPython 3.10.22**, using
preinstalled **uv 0.13.6** and a bootstrap `python3` supporting Python 3.10 or
newer. macOS, Apple Silicon, CUDA and HPC execution have not been validated.
Configurable paths alone do not establish platform compatibility.

Choose a new, dedicated external directory. Both it and the checkout path may
contain spaces. Run from any working directory, replacing these example paths:

```bash
repo=/path/to/AXOLOTL
env_root=/path/to/external/axolotl-cpu
bash "$repo/scripts/setup_cpu.sh" --env-root "$env_root"
```

Alternatively set `AXOLOTL_ENV_ROOT`; `--env-root` takes precedence. There is no
implicit research-data or environment location. The setup refuses roots inside
or containing the checkout, and non-empty directories it does not own. Leave
the previously verified environment intact rather than pointing this migration
at it.

Setup verifies the reviewed dependency lock and UNAGI manifest, installs the
exact interpreter/dependencies, fetches only pinned external UNAGI package and
reference resources, installs UNAGI and AXOLOTL, and validates dependencies,
source/license integrity and all 48 upstream/dependency imports. It does not
fetch manuscript assets, example datasets, checkpoints or notebooks. Repeating
setup refreshes the same managed root: sync removes packages outside the lock,
then reinstalls both local distributions. Modified upstream files cause failure
and are not overwritten. Setup requires GitHub/raw GitHub, PyPI package hosts
and the PyTorch CPU wheel hosts; it preserves TLS and hash verification.

Use the selected interpreter explicitly; shell activation is optional:

```bash
"$env_root/venv/bin/python" -c 'import axolotl; print(axolotl.__file__)'
"$env_root/venv/bin/python" "$repo/scripts/check_environment.py" --env-root "$env_root"
"$env_root/venv/bin/python" -m unittest discover -s "$repo/tests" -v
```

For a dependency-free specification check with bootstrap Python:

```bash
python3 "$repo/scripts/check_environment.py" --spec-only
```

See [environment/README.md](environment/README.md) for integrity and external-root
details, [tests/README.md](tests/README.md) for test boundaries, and
[AGENTS.md](AGENTS.md) for the contributor contract.

## Local geometry

Use the approved CPU environment for PyTorch and scikit-learn. The geometry
module has no UNAGI runtime dependency. All coordinates and tangents use
the final tensor axis. Leading axes broadcast.

```python
import torch
from axolotl.geometry import EuclideanGeometry, RBFConfig, RBFGeometry

# Synthetic software example. These settings describe no research experiment.
angles = torch.linspace(0, torch.pi, 36, dtype=torch.float64)
states = torch.stack((angles.cos(), angles.sin()), dim=-1)
tangent = torch.tensor([1.0, 0.0], dtype=states.dtype)
config = RBFConfig(
    n_centroids=3, kappa=1.0, epsilon=0.05, learning_rate=0.05,
    max_epochs=80, batch_size=12, seed=17,
)

q_euclidean = EuclideanGeometry().squared_norm(states, tangent)
geometry = RBFGeometry.fit(states, config=config)
mean_on_curve = geometry.squared_norm(states, tangent).mean()
off_curve = geometry.squared_norm(torch.zeros_like(tangent), tangent)

restored = RBFGeometry.from_state_dict(geometry.state_dict())
```

Both geometries also expose `norm(z, v)` and `inner_product(z, u, v)`.
The fitted state dict includes centroids, precisions, weights, epsilon and
fitting metadata. See the [geometry specification](docs/specifications/geometry.md)
for numerical contracts, provenance and fitting behavior.

## Optimal transport

The approved CPU environment includes POT. Use a caller-owned CPU PyTorch
generator to sample paired positions. Exact OT takes a float64 CPU cost
matrix. Log-domain Sinkhorn also accepts float32 and requires explicit
regularization and a stopping threshold.

```python
import torch
from axolotl.optimal_transport import Coupling, ExactOT, global_coupling

# Synthetic software example. These settings describe no research experiment.
source = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
target = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
solver = ExactOT(max_iterations=100, marginal_tolerance=1e-12, num_threads=1)
coupling = global_coupling(source, target, solver=solver)
generator = torch.Generator(device="cpu").manual_seed(17)
source_ids, target_ids = coupling.sample(256, generator=generator)
z_source, z_target = source[source_ids], target[target_ids]

restored = Coupling.from_state_dict(coupling.state_dict())
```

To supply a different cost, call `solver.solve(cost)` or pass
`cost_function` to a strategy. `minibatch_coupling` takes independent subset
sizes and the caller's generator, and returns pairs in the original
population index space. See the [OT specification](docs/specifications/optimal_transport.md)
and [research design](docs/specifications/research_design.md).

## Conditional interpolants

Use `LinearInterpolant` for analytical paths or fit a `LearnedInterpolant`
under a supplied geometry and a fixed coupling. Time has no coordinate axis.
Use `position_and_velocity` to evaluate both outputs together.

```python
import torch

from axolotl.conditional_interpolant import (
    InterpolantConfig, LearnedInterpolant, TrainingConfig, fit_interpolant,
)
from axolotl.geometry import EuclideanGeometry
from axolotl.optimal_transport import ExactOT, global_coupling

# Synthetic software example. These settings describe no research experiment.
source = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
target = torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=source.dtype)
coupling = global_coupling(source, target, solver=ExactOT(100, 1e-12, 1))
model = LearnedInterpolant(
    InterpolantConfig(latent_dim=2, seed=17, hidden_dims=(16, 16)),
    device=source.device, dtype=source.dtype,
)
config = TrainingConfig(
    batch_size=8, learning_rate=0.01, max_steps=20, validation_frequency=5,
    validation_samples=32, patience=2, min_improvement=0.0, seed=23,
)
report = fit_interpolant(
    model, source, target, geometry=EuclideanGeometry(), coupling=coupling,
    config=config,
)
restored = LearnedInterpolant.from_state_dict(model.export_state())
position, velocity = restored.position_and_velocity(source.new_tensor(0.5), source, target)
```

See the [conditional interpolant specification](docs/specifications/conditional_interpolant.md)
for training, reproducibility and tensor contracts.

## Metric flow matching

With a fixed `coupling` and ordered `source` and `target` tensors, fit
a velocity field using a linear or previously fitted conditional interpolant.

```python
from axolotl.conditional_interpolant import LinearInterpolant
from axolotl.metric_flow_matching import (
    MLPVelocityField, TrainingConfig, VelocityFieldConfig, fit_velocity_field,
)

# Illustrative software settings.
field = MLPVelocityField(
    VelocityFieldConfig(latent_dim=source.shape[-1], seed=17, hidden_dims=(24, 24)),
    device=source.device, dtype=source.dtype,
)
settings = TrainingConfig(
    batch_size=32, learning_rate=0.01, max_steps=100, validation_frequency=10,
    validation_samples=128, patience=4, min_improvement=0.0, seed=41,
)
report = fit_velocity_field(
    field, source, target, interpolant=LinearInterpolant(), coupling=coupling,
    config=settings,
)
restored_field = MLPVelocityField.from_state_dict(field.export_state())
velocity = restored_field(source.new_tensor(0.5), source)
```

Regression defaults to Euclidean. An explicit `geometry` enables metric
weighting. Inference requires only the time and current latent state.
See the [metric flow matching specification](docs/specifications/metric_flow_matching.md).

## ODE integration

Reconstruct ordered trajectories from a callable velocity field. The
managed CPU environment includes the pinned torchdiffeq backend.

```python
import torch
from axolotl.ode_integration import Dopri5Config, integrate

# Synthetic software example.
initial = torch.tensor([[0.0, 1.0], [2.0, -1.0]], dtype=torch.float64)
result = integrate(
    vector_field=lambda t, z: z.new_tensor([0.2, -0.1]).expand_as(z),
    initial_states=initial, times=initial.new_tensor([0.0, 0.17, 0.5, 1.0]),
    solver=Dopri5Config(rtol=1e-7, atol=1e-9, max_internal_steps=1000),
    batch_size=1,
)
```

Pass `RK4Config(step_size=...)` to select the fixed-step alternative.
The result includes requested times, states and integration diagnostics.
See the [ODE integration specification](docs/specifications/ode_integration.md).

## Trajectory segmentation

With an ODE `result`, the same `field` used to generate it, and an
explicit arc-length `geometry`, find shared segment boundaries and
reintegrate the population at those times.

```python
from axolotl.ode_integration import Dopri5Config
from axolotl.trajectory_segmentation import segment_trajectories

# Illustrative software settings.
segments = segment_trajectories(
    result, vector_field=field, geometry=geometry, n_segments=4,
    solver=Dopri5Config(rtol=1e-7, atol=1e-9, max_internal_steps=1000),
    evaluation_batch_size=32, integration_batch_size=32,
)
```

The result retains individual speeds and arc lengths, normalized population
progress, and boundary times and states. See the
[segmentation specification](docs/specifications/trajectory_segmentation.md).

## Lightweight local H5AD inspection

This operation needs **h5py and NumPy only**, not UNAGI, AnnData, PyTorch, JAX or
the legacy environment. Use a separate external environment. The lightweight
profile was tested on Linux x86_64 with Python 3.10.22; the following macOS/local
commands must first be validated on the researcher's machine. They do not imply
that macOS, Apple Silicon or the manuscript dataset was tested in Codex Cloud.

From this repository checkout, with `uv` installed:

```bash
inspect_env="$HOME/.venvs/axolotl-inspect"
uv python install 3.10.22
uv venv --python 3.10.22 "$inspect_env"
uv pip install --python "$inspect_env/bin/python" \
  --constraint environment/inspection.txt --only-binary h5py,numpy '.[inspect]'
"$inspect_env/bin/python" -m unittest discover -s tests -v
"$inspect_env/bin/axolotl-inspect-h5ad" --help
```

Use a new environment path if that location is already in use. Build-tool
requirements come from pyproject.toml; the HDF5/NumPy constraints are independent
of the managed CPU lock. Binary-wheel availability depends on the
local macOS/Python/architecture combination; installation fails rather than
silently requiring a local HDF5 build when no compatible wheel is available.

After the synthetic software tests pass locally, provide the actual path
explicitly and choose a new report directory outside every Git checkout:

```bash
input_h5ad="/absolute/path/to/original/dataset.h5ad"
mkdir -p "$HOME/axolotl-reports"
report_dir="$HOME/axolotl-reports/ipf-inspection-$(date +%Y%m%d-%H%M%S)"
"$inspect_env/bin/axolotl-inspect-h5ad" "$input_h5ad" --output-dir "$report_dir"
```

This writes `report.json` and `summary.txt` exclusively; an existing output
directory is rejected. No report is written beside the input automatically.
Without `--output-dir`, JSON goes to stdout and the human summary to stderr.
Shell redirection is the caller's responsibility and can overwrite files;
prefer the exclusive directory option. The reusable API is
`axolotl.inspect_h5ad.inspect_h5ad(path, ...)`.

The inspector records file size/SHA256, encoding, shapes/dtypes/storage, metadata
missingness and label-free categorical aggregates, ordered identifier hashes,
raw/layers/arrays/graphs/uns structure, software versions and name-based candidate
fields. It explicitly checks `spliced` and `unspliced` even if another listing is
truncated. Names establish neither latent semantics, counts nor velocity
suitability. Expression normalization/preprocessing is never inferred.

By default dense X is not read. Add `--scan-x` for an extra bounded numerical
scan of X; `--chunk-mib 4` controls numeric block/cache size. Dense nonzeros are
counted exactly (NaNs count as nonzero). Sparse stored entries and optional
stored-nonzero-value counts are **not** a canonical matrix nonzero count: zeros,
duplicate indices and cancellation may be present. No sparse densification or
canonicalization occurs. Layers and raw X receive structural inspection only.

External/soft links are not followed; virtual datasets, external raw storage,
custom-filter payloads and oversized storage chunks are not read for values.
Traversal/field/cardinality limits and unsupported encodings are explicit in the
JSON. Variable-length strings and HDF5 internals mean the numeric chunk budget
is not a strict total-process RAM limit. File hashing reads all input bytes;
metadata columns/identifiers are scanned in batches. Concurrent input changes
detected through stat identity/size/mtime/ctime cause failure.

Reports omit input paths/names, identifier/annotation values, category labels
and nested uns keys. Counts and whole-sequence fingerprints remain sensitive
provenance, not an anonymization guarantee. Schema names are retained to make
the inventory useful; review them locally before sharing if the source embeds
private identifiers in field names. No report is automatically uploaded.
Legacy/unsupported encodings are reported as unavailable or fail explicitly;
no pickle loader or scientific fallback is used.

## Local biological characterization

`axolotl-characterize-h5ad` uses the same separate lightweight inspection
environment. It requires neither UNAGI nor its training dependencies. From the
reviewed checkout, install the updated entry point without changing either
dependency specification:

```bash
inspect_env="$HOME/.venvs/axolotl-inspect"
uv pip install --python "$inspect_env/bin/python" \
  --constraint environment/inspection.txt --only-binary h5py,numpy \
  --reinstall-package axolotl-research '.[inspect]'
"$inspect_env/bin/python" -m unittest discover -s tests -v
"$inspect_env/bin/axolotl-characterize-h5ad" --help
```

For a fresh environment, first follow the Python 3.10.22 environment creation
commands above. macOS execution of this new operation and actual manuscript
data characterization remain local validation tasks; Linux synthetic tests
do not establish either result.

Set the input and explicitly approved cell-type mapping locally. `final.ident`
is provisional, not automatically selected or biologically validated. The
operation requires `--cell-type-column` even when that field exists. Subject,
sample and library defaults below reflect the researcher-supplied column names,
not an inference of their biological meaning.

```bash
input_h5ad="/absolute/path/to/original/dataset.h5ad"
# Set cell_type_column to the explicitly approved field before continuing.
# Accepted fields: stage, Disease.Ident, final.ident, ident, name.simple, leiden.
: "${cell_type_column:?Set the explicitly approved cell-type obs column}"
mkdir -p "$HOME/axolotl-reports"
report_dir="$HOME/axolotl-reports/ipf-characterization-$(date +%Y%m%d-%H%M%S)"
"$inspect_env/bin/axolotl-characterize-h5ad" "$input_h5ad" \
  --cell-type-column "$cell_type_column" \
  --subject-column Subject.ID --sample-column Sample.ID \
  --library-column Library.Ident \
  --reference-artifact-cells 231423 --manuscript-cells 231477 \
  --output-dir "$report_dir"
```

The two reference counts record the researcher-reported artifact/manuscript
discrepancy (54 cells), separately from the observations actually counted in
the input. Its cause remains unresolved. They neither assert that an arbitrary
input is the manuscript artifact nor enforce filtering to a reference size.

The new external directory contains `characterization.json`, `summary.txt`,
`cell_type_by_stage.json`, `disease_status_by_stage.json`,
`subjects_per_cell_type_stage.json`, and, if available, `gene_inventory.tsv`.
Tables use explicitly named `left`/`right` labels: cell type/stage or disease
status/stage; subject counts use cell type/stage, with stage marginals in the
full report. Existing directories and destinations inside Git are rejected.
The gene TSV preserves original order and both strings exactly (including
duplicates, case, whitespace and version suffixes); position is zero-based,
and `features_is_missing` distinguishes encoded missingness from literal empty
strings. Missing `var/features` produces a partial report without a fabricated
inventory. A TSV reader must honor standard CSV quoting for tabs/newlines.

The six requested annotation fields retain their original observed values in
aggregate counts and cross-tabulations. Subject, sample and library values are
used directly for internal grouping; there is no individual identifier hashing,
label collision detection, suppression or category transformation. Reports do
not export individual subject/sample/library/cell records or per-cell numerical
results. Empty strings remain literal values and are flagged; only encoded
missingness is missing. Association checks report missingness and conflicting
parent assignments without assuming that a sample is a subject or that stages
mean clinical time. Research data and outputs remain outside Git, and applicable
data-use and sharing permissions still govern access and redistribution.

Numeric characterization supports the verified CSR X representation, scans
stored entries and validates all pointers/indices without densifying,
canonicalizing or changing the file. Duplicate CSR indices are legal; stored
entries are not a canonical nonzero count. Sign counts include infinities;
finite ranges and exact integer-valued checks exclude nonfinite entries.
Per-cell float64 sums include all stored entries and implicit-zero rows;
finite sums receive NumPy linear quartiles and population standard deviation,
with nonfinite sums separately counted. `obsm/z` receives shape, finite-value
and per-coordinate population variance checks (streaming Chan moments,
finite values only, ddof=0). These descriptions do not establish preprocessing
or latent semantics. UMAP comparison reports exact coordinate equality with
paired NaNs treated equal, separately from dtype-and-byte equality. It does
not align observations or apply a numerical tolerance.

`--chunk-mib 4` bounds numeric reads/cache, not total RAM: O(cells + identifier
cardinality) metadata, pointers and a cell-sum vector are retained, plus gene
strings. Variable-length strings and HDF5 internals can exceed that budget.
Unsupported encodings/representations and unsafe
storage are unavailable or fail, never silently substituted. The same external
link, virtual-storage, filter and original-file preservation guards as the
structural inspector apply. A partial report is diagnostic evidence, not a
successful biological validation. No model loading or scientific method is run.

Reports record input SHA256/size, ordered identifier fingerprints, mappings,
software versions and characterizer source hash. Retain code/environment
provenance alongside the report, outside Git, from the reviewed checkout:

```bash
(set -C
git rev-parse HEAD > "$report_dir/axolotl-commit.txt"
git status --porcelain > "$report_dir/axolotl-working-state.txt"
git diff --binary > "$report_dir/axolotl-working-diff.patch"
shasum -a 256 environment/inspection.txt environment/cpu-linux-x86_64.lock \
  environment/unagi-provenance.json > "$report_dir/specification-sha256.txt"
uv pip freeze --python "$inspect_env/bin/python" > "$report_dir/installed-packages.txt"
)
```

Retain the exact executed command locally as well. If the checkout is dirty,
`git diff` does not include untracked files; retain the reviewed source files
separately or execute a reviewed committed version. The reviewed UNAGI source
pin is recorded for provenance only; UNAGI is not executed. Real reports and
gene inventories must remain outside this repository. No original manuscript
asset has been inspected by this operation in Codex Cloud.

## Upstream and research assets

UNAGI ([McGill Ding Lab](https://github.com/mcgilldinglab/UNAGI)) remains external
at provisional development commit
`ebea44a519adf24c8c243cbb6487373f1cb4d60d`; this is not a finalized publication
baseline. Its PyPI version alone does not identify the code. Upstream code is
source-available under its noncommercial/commercial licensing notices; preserve
those notices. This does not establish rights to datasets or checkpoints.

Upstream attribution: Zheng, Y., Schupp, J.C., Adams, T. et al., *A deep
generative model for deciphering cellular dynamics and in silico drug discovery
in complex diseases*, Nature Biomedical Engineering (2025),
https://doi.org/10.1038/s41551-025-01423-7.

Keep datasets, checkpoints, actual asset manifests, outputs and research notes
outside Git on authorized storage. The committed manifest is a technical
template, not a research inventory. No manuscript download, loading or training
is authorized by these setup commands. Never use this legacy PyTorch environment
to deserialize unverified checkpoints or silently enable `weights_only=False`
or `allow_pickle=True`. A separately reviewed patched inspection environment is
required when such loading is authorized. Import checks are neither checkpoint
compatibility tests nor scientific validation.
