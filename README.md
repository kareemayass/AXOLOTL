# AXOLOTL

AXOLOTL (Anchored Exploration of Latent Trajectories for Therapeutic Learning)
is a research software project for modeling continuous paths between
populations in single-cell latent spaces. It investigates whether those
paths and the transcriptional changes along them can inform inverse
therapeutic discovery.

## Method and scope

AXOLOTL uses balanced optimal transport to couple ordered source and
target populations. Conditional interpolants define paths between sampled
endpoint pairs. A velocity field learns from those paths, and ODE
integration reconstructs trajectories for a population. Segmentation
places shared boundary times at equal increments of population mean
geometric arc length. Transcriptional characterization decodes each cell at
those boundaries and summarizes paired expression changes across the population.

The [research design](docs/specifications/research_design.md) defines a
controlled comparison between optimal-transport conditional flow matching
(OT-CFM) with linear paths and metric flow matching (MFM) with learned,
geometry-aware paths. The design shares the coupling and uses Euclidean
velocity regression in both arms to isolate the contribution of the
conditional interpolant.

### Implemented modules

| Module | Responsibility |
| --- | --- |
| [Geometry](docs/specifications/geometry.md) | Evaluate movement costs with Euclidean or fitted isotropic radial basis function (RBF) geometry. |
| [Optimal transport](docs/specifications/optimal_transport.md) | Construct balanced couplings with exact or Sinkhorn solvers and sample endpoint pairs. |
| [Conditional interpolants](docs/specifications/conditional_interpolant.md) | Evaluate linear paths or learn endpoint-preserving paths under a supplied geometry. |
| [Metric flow matching](docs/specifications/metric_flow_matching.md) | Fit a population velocity field from fixed conditional supervision. |
| [ODE integration](docs/specifications/ode_integration.md) | Reconstruct ordered trajectories with adaptive Dormand–Prince or fixed-step RK4 integration. |
| [Trajectory segmentation](docs/specifications/trajectory_segmentation.md) | Measure geometric progress and reconstruct states at shared segment boundaries. |
| [Transcriptional characterization](docs/specifications/transcriptional_characterization.md) | Decode expected expression and summarize signed changes and cellular heterogeneity. |
| [Perturbation evaluation](docs/specifications/perturbation_evaluation.md) | Evaluate supplied perturbations, response distinguishability, and intervention recovery. |

The implemented core operates on caller-supplied tensors and accepts a
model-independent decoder. Planned research stages include UNAGI integration,
gene modulation, inverse intervention optimization, and compound nomination
and evaluation.

The [shared molecular interpolant](docs/specifications/molecular_interpolant.md) generates
nonnegative molecular configurations and instantaneous velocities for weighted endpoint
pairs. Continuous energy uses the frozen encoder JVP at each generated configuration.
Molecular marginal flow matching remains planned.

The historical [molecular landscape and recovery workflows](docs/reproducibility/molecular_workflows.md)
generate encoder-consistent paths, evaluate direct aggregate perturbations against
position-specific healthy references, and characterize paired recovery paths.
Their IPF replay uses the superseded latent-chord energy approximation.

## Install and test

Use managed **CPython 3.10.22** and **uv 0.13.6**. Choose the setup for your
platform and a dedicated external environment directory.

For **macOS ARM64 CPU**, use the installed uv-managed interpreter:

```bash
repo="/path/to/AXOLOTL"
env_root="$HOME/.local/share/axolotl/macos-arm64-core"
PATH="$HOME/.local/bin:$PATH" bash "$repo/scripts/setup_macos_cpu.sh" "$env_root"
```

For **Linux x86_64 CPU**, the setup also requires a bootstrap `python3` with
Python 3.10 or newer:

```bash
repo="/path/to/AXOLOTL"
env_root="/path/to/external/axolotl-cpu"
bash "$repo/scripts/setup_cpu.sh" --env-root "$env_root"
```

Both setups use hash-locked dependencies and install AXOLOTL as a wheel.
The Linux setup also installs and verifies pinned external UNAGI source.
See the [environment guide](environment/README.md) for verification and
the [test guide](tests/README.md) for test commands and validation boundaries.

## Continuous integration

The [CI workflow](.github/workflows/ci.yml) runs on pushes to `main` and pull
requests targeting `main`. It verifies the locked Linux x86_64 CPU environment,
builds AXOLOTL from the checkout, and runs the complete unittest suite and pinned
Ruff lint and format checks. View logs and results in the repository’s **Actions**
tab or in the pull request’s **Checks** tab.

## Synthetic example

Compose Euclidean geometry, ODE integration, trajectory segmentation and
transcriptional characterization for a two-point population. An analytic
field moves both points along the first coordinate at increasing speed.
A synthetic decoder squares each coordinate to produce two expression channels.
Run this example with the managed interpreter.

```python
import torch

from axolotl.geometry import EuclideanGeometry
from axolotl.ode_integration import Dopri5Config, integrate
from axolotl.trajectory_segmentation import segment_trajectories
from axolotl.transcriptional_characterization import characterize_transcription

initial = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
direction = initial.new_tensor([1.0, 0.0])
times = torch.linspace(0.0, 1.0, 33, dtype=initial.dtype, device=initial.device)


def field(time: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    return (2.0 * time * direction).expand_as(states)


# Synthetic software settings.
solver = Dopri5Config(rtol=1e-7, atol=1e-9, max_internal_steps=1000)
trajectories = integrate(
    vector_field=field,
    initial_states=initial,
    times=times,
    solver=solver,
)
segments = segment_trajectories(
    trajectories,
    vector_field=field,
    geometry=EuclideanGeometry(),
    n_segments=4,
    solver=solver,
)
characterization = characterize_transcription(
    segments.boundary_states,
    decoder=torch.square,
    pseudocount=0.1,
    change_threshold=0.01,
    batch_size=1,
)

print(segments.boundary_times)                     # Five shared boundary times.
print(characterization.mean_expression_change)   # (4, 2): segments, genes.
```

## Development and reference

The development distribution is `axolotl-research` and imports as `axolotl`.
Keep the unrelated PyPI `axolotl` trainer out of this environment. Refresh the
managed installation after editing package code so tests use the current wheel.

Use the [separately pinned Ruff installation](environment/README.md#ruff)
and run `ruff check .` and `ruff format --check .` from the checkout root,
using that installation's executable. The [contributor contract](AGENTS.md)
governs development. The linked module specifications define computational
behavior, and the [research design](docs/specifications/research_design.md)
records experimental decisions.

## Validation and limitations

Current evidence covers software checks on synthetic CPU fixtures. Research-scale
execution, biological validity, therapeutic utility and the initial idiopathic
pulmonary fibrosis (IPF) comparison remain unvalidated. The CPU setups cover
the AXOLOTL core on macOS ARM64 and AXOLOTL with UNAGI on Linux x86_64.
Native macOS UNAGI integration, MPS, CUDA and HPC execution remain unverified.
Setup and import checks establish software integrity. Manuscript assets and
checkpoint compatibility require separately authorized work.

### Regulatory modelling and intervention dynamics

The planned intervention formulation parameterizes gene modulation through signed log-fold changes in target gene expression. Network-based influence propagation and learned cellular representations will be evaluated as mechanisms for estimating downstream transcriptional responses, without explicitly learning the underlying regulatory dynamics.

Future work could incorporate regulatory dynamics learned from interventional single-cell data to improve perturbation-response fidelity and extend trajectory-guided intervention discovery towards temporally coordinated therapeutic interventions.

## Upstream attribution

[UNAGI](https://github.com/mcgilldinglab/UNAGI) remains external and its
[development pin](environment/unagi-provenance.json) is provisional.
Upstream source licensing and rights to datasets and checkpoints are separate.
AXOLOTL has no established public release or release license.

Zheng, Y., Schupp, J. C., Adams, T., et al. (2025). *A deep generative model for
deciphering cellular dynamics and in silico drug discovery in complex diseases*.
[Nature Biomedical Engineering](https://doi.org/10.1038/s41551-025-01423-7).

The [development midpoint molecular fidelity experiment](docs/specifications/molecular_fidelity_experiment.md) compares five frozen population constructions and documents each local execution stage.
