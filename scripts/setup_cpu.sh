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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1
pin="$(cat "$repo_root/environment/python-version")"
[[ "$pin" == 3.10.22 ]] || { echo 'Unexpected Python pin' >&2; exit 1; }
managed="$(uv python find --no-config --no-project --system --managed-python "$pin")"
checker="$script_dir/check_environment.py"
env_root="$("$managed" -I -B "$checker" --prepare-root --env-root "$env_root")"
case "$(uname -s)" in
    Linux) lock=cpu-linux-x86_64.lock ;;
    Darwin) lock=cpu-macos-arm64.lock ;;
    *) exit 1 ;;
esac

for dir in "$env_root/venv" "$env_root/ruff"; do
    if [[ ! -e "$dir" ]]; then
        uv venv --no-config --python "$managed" "$dir"
    fi
    "$dir/bin/python" -I -B -c 'import pathlib, platform, sys
if sys.prefix == sys.base_prefix or pathlib.Path(sys.prefix).resolve() != pathlib.Path(sys.argv[1]) or platform.python_version() != sys.argv[2]:
    sys.exit("Unexpected virtual environment prefix or interpreter")' "$dir" "$pin"
done

python="$env_root/venv/bin/python"
sync=(uv pip sync --no-config --require-hashes --only-binary :all: --default-index https://pypi.org/simple)
if [[ "$lock" == cpu-linux-x86_64.lock ]]; then
    sync+=(--find-links https://download.pytorch.org/whl/cpu/torch/)
fi
"${sync[@]}" --python "$python" "$repo_root/environment/$lock"
wheel_dir="$(mktemp -d "$env_root/wheel.XXXXXX")"
trap 'rm -rf -- "$wheel_dir"' EXIT
bash "$script_dir/build_package.sh" "$repo_root" "$python" "$wheel_dir"
uv pip install --no-config --offline --python "$python" --no-deps --reinstall "$wheel_dir"/*.whl
"${sync[@]}" --python "$env_root/ruff/bin/python" "$repo_root/environment/dev-tools.txt"
"$env_root/ruff/bin/ruff" --version
"$python" -I -B "$checker" --env-root "$env_root"
