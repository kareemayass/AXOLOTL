# AXOLOTL

AXOLOTL (Anchored Exploration of Latent Trajectories for Therapeutic Learning)
is research software for modelling continuous paths between weighted
single-cell expression populations.

## Method and scope

Balanced transport assigns mass to ordered endpoint pairs. The
[research design](docs/specifications/research_design.md) distinguishes
expression paths, encoder-induced geometry and copula constructions.

### Implemented modules

| Module | Responsibility |
| --- | --- |
| [Geometry](docs/specifications/geometry.md) | Evaluate movement costs with Euclidean or fitted isotropic radial basis function (RBF) geometry. |
| [Optimal transport](docs/specifications/optimal_transport.md) | Construct balanced couplings with exact or Sinkhorn solvers and sample endpoint pairs. |
| [Population and marginals](docs/specifications/population_marginals.md) | Align weighted observations, features, ranks and quantiles. |
| [Paths](docs/specifications/paths.md) | Evaluate straight and shared expression paths, velocities, energies and progress. |
| [Copulas](docs/specifications/copulas.md) | Generate continuous populations with persistent auxiliary assignments. |
| [Fitting](docs/specifications/copula_fitting.md) | Fit and verify rank-energy and dependence parameters. |
| [Characterization](docs/specifications/characterization.md) | Measure population discrepancies and local dynamics. |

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

## Upstream attribution

[UNAGI](https://github.com/mcgilldinglab/UNAGI) remains external and its
[development pin](environment/unagi-provenance.json) is provisional.
Upstream source licensing and rights to datasets and checkpoints are separate.
AXOLOTL has no established public release or release license.

Zheng, Y., Schupp, J. C., Adams, T., et al. (2025). *A deep generative model for
deciphering cellular dynamics and in silico drug discovery in complex diseases*.
[Nature Biomedical Engineering](https://doi.org/10.1038/s41551-025-01423-7).

## Synthetic examples

After installing the current wheel, run these from the checkout with the
managed CPU environment. The first two compile temporary native kernels
using a C++17 compiler (set `CXX` if needed). All three use synthetic data
and temporary storage. Their numerical settings illustrate the interfaces.

```bash
"$env_root/venv/bin/python" examples/population_generation.py
"$env_root/venv/bin/python" examples/copula_fitting.py
"$env_root/venv/bin/python" examples/continuum_characterization.py
```

The examples compare weighted paths, fit and verify small copulas, and
reopen a sampled grid to inspect expression statistics and derivatives.
