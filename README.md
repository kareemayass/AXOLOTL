# AXOLOTL

AXOLOTL is a computational biology research project for biologically constrained
therapeutic trajectory optimization and perturbation discovery in single-cell
latent spaces. This repository currently provides package and environment
foundations and read-only H5AD structural inspection. It does not implement
scientific methodology, restore manuscript models, or run experiments.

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
of the unchanged legacy CPU lock. Binary-wheel availability depends on the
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
