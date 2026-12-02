#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/setup_macos_cpu.sh EXTERNAL_ENV_DIRECTORY'
}

if [[ $# == 1 && ( "$1" == --help || "$1" == -h ) ]]; then
    usage
    exit 0
fi
if [[ $# != 1 || "$1" == -* ]]; then
    usage >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$script_dir/.." && pwd)"
uv_version="$(uv --version)"
if [[ "$uv_version" != 'uv 0.13.6' && "$uv_version" != 'uv 0.13.6 '* ]]; then
    echo 'This recipe requires uv 0.13.6.' >&2
    exit 1
fi

python_pin="$(cat "$repo/environment/python-version")"
managed_python="$(uv python find --no-config --no-project --system --managed-python \
    --no-python-downloads "$python_pin")"
env_root="$("$managed_python" -B "$script_dir/check_macos_cpu.py" --prepare-root --env-root "$1")"
export UV_CACHE_DIR="$env_root/uv-cache"

for venv in "$env_root/venv" "$env_root/ruff"; do
    if [[ ! -e "$venv" ]]; then
        uv venv --no-config --no-python-downloads --python "$managed_python" "$venv"
    fi
    "$venv/bin/python" -B -c 'import pathlib, platform, sys
if (
    pathlib.Path(sys.prefix).resolve() != pathlib.Path(sys.argv[1])
    or sys.prefix == sys.base_prefix
    or platform.machine() != "arm64"
    or platform.python_version() != sys.argv[2]
):
    sys.exit("Existing venv has the wrong interpreter or prefix")
' "$venv" "$python_pin"
done

env_python="$env_root/venv/bin/python"
uv pip sync --no-config --python "$env_python" --default-index https://pypi.org/simple \
    --require-hashes --only-binary :all: --reinstall --strict "$repo/environment/cpu-macos-arm64.lock"
wheel_dir="$(mktemp -d "$env_root/axolotl-wheel.XXXXXX")"
trap 'rm -rf -- "$wheel_dir"' EXIT
TMPDIR="$wheel_dir" bash "$script_dir/build_package.sh" "$repo" "$env_python" "$wheel_dir"
uv pip install --no-config --offline --python "$env_python" --no-deps \
    "$wheel_dir"/axolotl_research-*.whl

uv pip sync --no-config --python "$env_root/ruff/bin/python" --default-index https://pypi.org/simple \
    --only-binary :all: "$repo/environment/dev-tools.txt"
"$env_root/ruff/bin/ruff" --version
OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" \
    "$env_python" -B "$script_dir/check_macos_cpu.py" --env-root "$env_root"
