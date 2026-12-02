# AXOLOTL

AXOLOTL (Anchored Exploration of Latent Trajectories for Therapeutic Learning)
is a publication-oriented computational biology framework for learning
continuous trajectories between cellular populations and using associated
transcriptional changes to guide inverse therapeutic discovery. The repository
provides Euclidean and isotropic RBF geometry, balanced optimal transport,
conditional interpolants, metric flow matching, ODE integration, and
trajectory segmentation.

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

## Python linting and formatting

Ruff 0.14.14 is pinned in [environment/dev-tools.txt](environment/dev-tools.txt).
Install it in a separate external environment using the managed Python
interpreter. From the repository root, set `ruff_env` to a new external path.

```bash
uv venv --python "$env_root/venv/bin/python" "$ruff_env"
uv pip install --python "$ruff_env/bin/python" --no-deps -r environment/dev-tools.txt
ruff="$ruff_env/bin/ruff"

"$ruff" check .
"$ruff" check --diff .      # Review proposed fixes first.
"$ruff" check --fix .      # Apply the reviewed safe fixes.
"$ruff" format .
"$ruff" format --check .
```

Ruff checks repository Python sources, scripts and tests. The managed
UNAGI checkout remains external, and ignored build outputs are excluded.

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
outside Git on authorized storage. No manuscript download, loading or training
is authorized by these setup commands. Never use this legacy PyTorch environment
to deserialize unverified checkpoints or silently enable `weights_only=False`
or `allow_pickle=True`. A separately reviewed patched inspection environment is
required when such loading is authorized. Import checks are neither checkpoint
compatibility tests nor scientific validation.
