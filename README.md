# AXOLOTL

**Anchored Exploration of Latent Trajectories for Therapeutic Learning**

AXOLOTL is a computational research framework for modelling continuous transitions between cellular populations. The project is motivated by understanding cellular state plasticity and ultimately identifying interventions capable of directing cells toward desired states.

Conventional interpolation between cellular states can contract gene expression distributions, diminish cellular heterogeneity and distort gene–gene dependencies. AXOLOTL explores distribution-aware alternatives that account for both marginal expression distributions and joint dependence throughout a constructed continuum.

The current implementation focuses on continuous population generation, fitting and characterization, establishing the methodological foundations for the broader research objective.

## Methodology

AXOLOTL provides several complementary approaches to continuous population modelling.

| Method | Description |
|---|---|
| Linear transport | Straight interpolation between coupled endpoint configurations. |
| Rank copula | Population generation through continuous rank-based constructions and interpolated marginal distributions. |
| Rank-energy copula | Optimization of rank-based paths through a population energy objective. |
| Expression-anchored copula | Copula construction anchored in expression coordinates. |
| Dependence-regularized copula | Learned corrections to joint expression structure using endpoint context and statistical dependence objectives. |
| Geometric interpolation | Continuous expression paths incorporating Euclidean or learned geometry through differentiable encoder composition. |

These constructions operate on weighted endpoint populations and support persistent correspondence across continuous progress.

The framework additionally provides population-level statistical characterization, distributional evaluation, numerical differentiation, geometric analysis and efficient storage and interrogation of generated continua.

<a name="install-and-test"></a>

## Installation

CPU execution has been verified on macOS ARM64 (macOS 12 or later required). The Linux x86-64 dependency lock has been resolved, but installation and execution remain unverified. Installation requires Bash, uv 0.13.6 and a C++17 compiler.

From the repository root:

```bash
export PATH="$HOME/.local/bin:$PATH"
repo="$PWD"
env_root="$HOME/.local/share/axolotl/framework-cpu"
uv python install "$(cat environment/python-version)"
bash scripts/setup_cpu.sh --env-root "$env_root"
```

See the [installation guide](environment/README.md) for platform requirements, locked dependencies and environment verification.

## Examples

Three self-contained examples demonstrate the principal capabilities using synthetic populations without requiring external datasets or pretrained models.

| Example | Description |
|---|---|
| [Population generation](examples/population_generation.py) | Construct weighted populations, establish optimal transport correspondence and generate intermediate populations. |
| [Copula fitting](examples/copula_fitting.py) | Fit rank-energy and dependence-regularized constructions, verify numerical behavior and evaluate fitted paths. |
| [Continuum characterization](examples/continuum_characterization.py) | Store, access and characterize generated populations and their continuous dynamics. |

Run the examples using the installed environment:

```bash
py="$env_root/venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$py" -I -B "$repo/examples/population_generation.py"
"$py" -I -B "$repo/examples/copula_fitting.py"
"$py" -I -B "$repo/examples/continuum_characterization.py"
```

## Documentation

The [technical reference](docs/technical_reference.md) provides an overview of the framework interfaces, numerical conventions and implementation requirements.

Detailed mathematical specifications are available for:

- [Population representations and marginal distributions](docs/specifications/population_marginals.md)
- [Optimal transport](docs/specifications/optimal_transport.md)
- [Copula constructions](docs/specifications/copulas.md)
- [Copula fitting](docs/specifications/copula_fitting.md)
- [Geometry](docs/specifications/geometry.md)
- [Continuous paths](docs/specifications/paths.md)
- [Population characterization](docs/specifications/characterization.md)

## Repository structure

```text
src/axolotl/
├── population.py
├── marginals.py
├── auxiliary.py
├── continuum.py
├── optimal_transport/
├── copulas/
├── geometry/
├── paths/
└── characterization/

examples/       Executable scientific examples
docs/           Mathematical and technical documentation
tests/          Independent numerical and software tests
environment/    Reproducible CPU environments
scripts/        Installation and verification
```

## Scientific scope

AXOLOTL constructs continuous population models from endpoint distributions. Progress along a constructed continuum does not necessarily correspond to biological time, and modelled statistical dependencies do not establish causal relationships.

The current implementation addresses population generation, distributional structure and continuous cellular state characterization. Therapeutic learning remains the broader research objective rather than a validated capability of the present software.

## Development and verification

The framework includes independent mathematical tests, numerical gradient verification, synthetic fitting tests and reproducible computational environments.

See [tests](tests/README.md) for validation procedures and [AGENTS.md](AGENTS.md) for the project's scientific and engineering conventions.
