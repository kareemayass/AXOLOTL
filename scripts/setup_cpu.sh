#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/setup_cpu.sh [--env-root EXTERNAL_DIRECTORY]'
    echo 'Set AXOLOTL_ENV_ROOT instead of --env-root if preferred; the flag takes precedence.'
}

env_root="${AXOLOTL_ENV_ROOT:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-root)
            if [[ $# -lt 2 || -z "$2" ]]; then usage >&2; exit 2; fi
            env_root="$2"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -z "$env_root" ]]; then usage >&2; exit 2; fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"
uv_version="$(uv --version)"
if [[ "$uv_version" != 'uv 0.13.6' && "$uv_version" != 'uv 0.13.6 '* ]]; then
    echo 'This recipe requires the reviewed uv 0.13.6; do not auto-upgrade the environment.' >&2
    exit 1
fi
env_root="$(python3 "$script_dir/fetch_unagi_source.py" --env-root "$env_root" --prepare-root)"
export UV_CACHE_DIR="$env_root/uv-cache"
export UV_PYTHON_INSTALL_DIR="$env_root/python"
export UV_PYTHON_BIN_DIR="$env_root/bin"
mkdir -p "$UV_PYTHON_BIN_DIR"
python_pin="$(cat "$repo_root/environment/python-version")"
uv python install "$python_pin"
env_python="$env_root/venv/bin/python"
if [[ ! -f "$env_root/venv/pyvenv.cfg" ]]; then
    if [[ -e "$env_root/venv" ]]; then
        echo 'Refusing to replace a pre-existing non-venv directory.' >&2
        exit 1
    fi
    uv venv --python "$python_pin" "$env_root/venv"
fi
"$env_python" -c 'import platform; assert platform.python_version() == "3.10.22", "Existing venv has the wrong interpreter"'
"$env_python" "$script_dir/fetch_unagi_source.py" --env-root "$env_root"
uv pip sync --python "$env_python" --require-hashes \
    --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    "$repo_root/environment/cpu-linux-x86_64.lock"
# Sync deliberately removes packages outside the lock; reinstall both local distributions.
wheel_dir="$(mktemp -d "$env_root/axolotl-wheel.XXXXXX")"
trap 'rm -rf -- "$wheel_dir"' EXIT
bash "$script_dir/build_package.sh" "$repo_root" "$env_python" "$wheel_dir"
uv pip install --python "$env_python" --no-deps --no-build-isolation \
    "$env_root/source-verified" "$wheel_dir"/axolotl_research-*.whl
"$env_python" "$script_dir/check_environment.py" --env-root "$env_root"
