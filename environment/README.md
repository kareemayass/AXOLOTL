# Verified CPU environment

This specification preserves the reviewed Linux x86_64 CPU environment. Its
supported interpreter is CPython **3.10.22**, managed by **uv 0.13.6**. No
macOS/Apple Silicon/CUDA/HPC compatibility claim is made.

| File | Role |
| --- | --- |
| `python-version` | Exact interpreter pin |
| `cpu-linux-x86_64.in` | Reviewed CPU requirements and compatibility constraints |
| `cpu-linux-x86_64.lock` | Exact versions and artifact SHA256 hashes |
| `unagi-source-files.tsv` | Unchanged 55-file selector: Git blob hash, bytes, relative path |
| `unagi-provenance.json` | Exact source/specification identities and provisional baseline status |
| `assets-manifest.example.json` | Generic technical template only; no actual asset inventory |

The approved dependency lock SHA256 is shown below.

```text
856557065267e9f135b98fb609d588a0ad276cd339e4090cad0ac8bb518b8ba4
```

The approved POT 0.9.6.post1 addition pins one CPython 3.10 Linux x86_64
wheel. The approved torchdiffeq 0.2.5 addition pins its universal wheel.
Both additions retain all other version and artifact pins.

Its generation comment retains historical absolute paths; they are not executable
path dependencies. Do not regenerate or edit the lock as part of routine setup.
The scripts verify its digest, the requirements input and source manifest before
installation, and verify installed dependency versions afterward. Changes to any
pin or reviewed hash require an intentional compatibility review.

## Portable software installation

From any directory:

```bash
bash /path/to/AXOLOTL/scripts/setup_cpu.sh --env-root /external/dedicated/environment
```

`--env-root` overrides `AXOLOTL_ENV_ROOT`. Relative values resolve against the
invocation's working directory; absolute values are recommended for repeatable
commands. The root must be disjoint from the checkout, including through
symlinks. An empty root is initialized with an ownership marker; unrelated
non-empty roots and escaping managed-directory symlinks are rejected. Keep the
marker and do not manually repurpose the directory.

The root retains `python/`, `venv/`, `bin/`, `uv-cache/`, `source-verified/` and
writable validation caches. It contains software, not manuscript assets. Paths
are resolved relative to the script/checkouts and this explicit root, with no
Codex/developer path fallback. The setup uses reviewed build tools, no dependency
resolution outside the hash-locked sync, then `--no-deps --no-build-isolation`
for the two local packages. Refresh removes unreviewed extra distributions.

The source selector preserves unchanged upstream code, its five packaged
reference resources and license/build files. Every fetched file is length- and
Git-blob-verified before writing; modified existing files fail validation rather
than being repaired. Interrupted downloads/writes may leave a failed file that
needs review; the next run must not silently replace it. No full Git clone,
experimental asset, notebook or model checkpoint is fetched.

`check_environment.py` verifies exact pins, selected environment/interpreter,
UNAGI source and installed package hashes, installed upstream license notices,
AXOLOTL package ownership, dependency consistency and all 48 previous imports.
It configures writable uv-independent scientific-library caches under the root
and defaults import-check BLAS/OpenMP thread counts to two unless explicitly set.
These settings affect only the validation subprocess; they do not select an
experimental device, latent definition or numerical method.

No services, CUDA, Java/iDREM or research-data access are required. Upstream
deprecation warnings can remain; do not suppress them to claim validation.

## Separate lightweight inspection profile

`inspection.txt` constrains h5py/NumPy for the optional `[inspect]` installation.
It does not extend or regenerate the legacy CPU lock, fetch UNAGI, or provide a
checkpoint loader. The profile has been tested separately on Linux x86_64 with
Python 3.10.22. macOS runtime validation must happen on the researcher's machine
using the documented synthetic tests before inspecting the original dataset.
Use the local commands in the root README; do not run the full CPU setup for
this operation. No actual manuscript data was inspected in Codex Cloud.

## External research roots

Future explicitly authorized operations may use `AXOLOTL_ASSET_ROOT`,
`AXOLOTL_RUN_ROOT` and `AXOLOTL_SCRATCH_ROOT` for separate immutable inputs,
derived runs and disposable work. These setup helpers do not access those roots
or implement a research configuration loader. Keep real manifests and resolved
run configurations there, not in this directory. The read-only H5AD inspector
accepts explicit paths independently; no scientific methodology is implemented.
