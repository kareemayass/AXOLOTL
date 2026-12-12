# CPU installation

Use native Linux x86_64 or macOS ARM64 (12 or later), Bash, uv 0.13.6
and a C++17 compiler. Install a C++ toolchain such as g++ on Linux or
Xcode Command Line Tools on macOS. Set CXX to a compiler executable if
the default c++ command is unavailable. Use the managed CPython 3.10.22.

Run from the checkout with a new, dedicated location outside it.

```bash
export PATH="$HOME/.local/bin:$PATH"
repo="$PWD"
env_root="$HOME/.local/share/axolotl/framework-cpu"
uv python install "$(cat environment/python-version)"
bash scripts/setup_cpu.sh --env-root "$env_root"
```

The same command refreshes an owned installation. Setup refuses unrelated
nonempty roots and symlinked managed directories. It synchronizes the venv
to the platform lock, builds a wheel in fresh scratch, installs it and checks
the result. It also creates a separate Ruff environment. Keep other packages,
data and outputs elsewhere. Set UV_CACHE_DIR to relocate uv's package cache.

## Dependencies

The [package metadata](../pyproject.toml) pins the numerical stack. NumPy
and SciPy provide arrays, interpolation, statistics and sparse matrices.
PyTorch provides tensors and differentiation. POT solves balanced transport.
Scikit-learn fits RBF centres and threadpoolctl records numerical runtimes.
The build uses setuptools and wheel. Packaging is required by wheel and the
metadata regression test. Tests use standard-library unittest and Git for
the ignore-rule check. No research assets are required.

The [Linux lock](cpu-linux-x86_64.lock) and [macOS lock](cpu-macos-arm64.lock)
contain the complete runtime and build closure. Linux selects the CPU local
build of torch 2.0.1 from the PyTorch CPU wheel listing. macOS uses PyPI.
Use setup for reproducible CPU builds. Package metadata alone does not choose
a Linux CPU wheel. Review changes to wheel hashes and the matching file
digests in [the checker](../scripts/check_environment.py) together.

## Verification

```bash
"$env_root/venv/bin/python" -I -B scripts/check_environment.py --env-root "$env_root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$env_root/venv/bin/python" -I -B -m unittest discover -s tests -v
```

Verification checks exact versions, installed ownership, Python and C++
source identity, dependency consistency and imports. It builds and exercises
the CDF, energy and translation VJP in temporary storage. Native compilation
is explicit. No persistent kernel cache is used, and builds refuse existing
destinations. Use a fresh output path after a failed build.

The published macOS ARM64 torch 2.0.1 wheel contains an x86_64 metadata tag.
Only the known single uv diagnostic is accepted after checking the locked
version, internal tag and native ARM64 architecture of both PyTorch binaries.
All other dependency errors fail verification.

## Ruff

The [development lock](dev-tools.txt) pins Ruff separately.

```bash
"$env_root/ruff/bin/ruff" check .
"$env_root/ruff/bin/ruff" format --check .
```
