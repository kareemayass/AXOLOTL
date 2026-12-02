# Verified CPU environment

This specification preserves the reviewed Linux x86_64 CPU environment. Its
supported interpreter is CPython **3.10.22**, managed by **uv 0.13.6**. No
macOS/Apple Silicon/CUDA/HPC compatibility claim is made.

| File | Role |
| --- | --- |
| `python-version` | Exact interpreter pin |
| `cpu-linux-x86_64.in` | Reviewed CPU requirements and compatibility constraints |
| `cpu-linux-x86_64.lock` | Exact versions and artifact SHA256 hashes |
| `unagi-source-files.tsv` | 55-file selector with Git blob hashes, sizes in bytes and relative paths |
| `unagi-provenance.json` | Exact source/specification identities and provisional baseline status |
| `dev-tools.txt` | Separate Ruff pin |

The approved dependency lock SHA256 is shown below.

```text
856557065267e9f135b98fb609d588a0ad276cd339e4090cad0ac8bb518b8ba4
```

The lock pins a CPython 3.10 Linux x86_64 wheel for POT 0.9.6.post1 and
the universal wheel for torchdiffeq 0.2.5.

Its generation comment retains historical absolute paths; they are not executable
path dependencies. Do not regenerate or edit the lock as part of routine setup.
The scripts verify its digest, the requirements input and source manifest before
installation, and verify installed dependency versions afterward. Changes to any
pin or reviewed hash require an intentional compatibility review.

## Linux CPU installation

Setup requires Linux x86_64, the reviewed uv version on `PATH` and a
bootstrap `python3` supporting Python 3.10 or newer. Downloads use GitHub,
PyPI and the PyTorch CPU wheel index. Setup preserves TLS and hash verification.
From any directory, substitute absolute paths for the checkout and external root:

```bash
repo="/path/to/AXOLOTL"
env_root="/path/to/external/axolotl-cpu"
bash "$repo/scripts/setup_cpu.sh" --env-root "$env_root"
```

`--env-root` overrides `AXOLOTL_ENV_ROOT`. Relative values resolve against the
invocation's working directory; absolute values are recommended for repeatable
commands. The root must be disjoint from the checkout, including through
symlinks. An empty root is initialized with an ownership marker; unrelated
non-empty roots and managed-directory symlinks are rejected. Keep the
marker and do not manually repurpose the directory.

The root retains `python/`, `venv/`, `bin/`, `uv-cache/`, `source-verified/` and
writable validation caches. It contains software, not manuscript assets. Paths
are resolved relative to the checkout and the explicit external root. The setup
uses reviewed build tools and a hash-locked dependency sync, then installs the
two local packages with `--no-deps --no-build-isolation`. AXOLOTL's wheel is
built offline from staged
package sources using the managed interpreter. Existing checkout build
directories are ignored. Refreshing an owned root removes distributions outside
the lock, then reinstalls the two local distributions. Use a new dedicated root
to preserve a separate environment.

The source selector preserves unchanged upstream code, its five packaged
reference resources and license/build files. Every fetched file is length- and
Git-blob-verified before writing; modified existing files fail validation rather
than being repaired. Interrupted downloads/writes may leave a failed file that
needs review; the next run must not silently replace it. No full Git clone,
experimental asset, notebook or model checkpoint is fetched.

## Verification

Setup runs the full environment check. Repeat it with the managed interpreter,
or use bootstrap Python to verify the pinned specification files without importing
scientific packages:

```bash
"$env_root/venv/bin/python" "$repo/scripts/check_environment.py" --env-root "$env_root"
python3 "$repo/scripts/check_environment.py" --spec-only
```

`check_environment.py` verifies exact pins, selected environment/interpreter,
UNAGI source and installed package hashes, installed upstream license notices,
AXOLOTL package ownership, dependency consistency and the 48 upstream and
dependency imports listed by its import inventory.
It configures writable uv-independent scientific-library caches under the root
and defaults import-check BLAS/OpenMP thread counts to two unless explicitly set.
These settings affect only the validation subprocess; they do not select an
experimental device, latent definition or numerical method.

No services, CUDA, Java/iDREM or research-data access are required. Upstream
deprecation warnings can remain; do not suppress them to claim validation.

## Ruff

Install the version pinned in [`dev-tools.txt`](dev-tools.txt) into a separate
external environment using the managed Python interpreter. From the checkout root,
substitute an external path for `ruff_env` and use the `env_root` selected above:

```bash
ruff_env="/path/to/external/axolotl-ruff"
uv venv --python "$env_root/venv/bin/python" "$ruff_env"
uv pip install --python "$ruff_env/bin/python" --no-deps -r environment/dev-tools.txt
ruff="$ruff_env/bin/ruff"
"$ruff" check .
"$ruff" format --check .
```

Review proposed lint fixes with `"$ruff" check --diff .` before applying them.
Ruff rules are defined in [`pyproject.toml`](../pyproject.toml).

## External research roots

Future explicitly authorized operations may use `AXOLOTL_ASSET_ROOT`,
`AXOLOTL_RUN_ROOT` and `AXOLOTL_SCRATCH_ROOT` for separate immutable inputs,
derived runs and disposable work. These setup helpers do not access those roots
or implement a research configuration loader. Keep real manifests and resolved
run configurations there, outside the checkout.
