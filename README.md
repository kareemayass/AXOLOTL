# AXOLOTL

AXOLOTL is a computational biology research project for biologically constrained
therapeutic trajectory optimization and perturbation discovery in single-cell
latent spaces. This repository currently provides package and environment
foundations only. It does not implement scientific methodology or research-data
inspection, restore manuscript models, or run experiments.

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

Setup verifies the unchanged dependency lock and UNAGI manifest, installs the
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
