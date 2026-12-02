#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo 'Usage: build_package.sh SOURCE_CHECKOUT MANAGED_PYTHON WHEEL_DIRECTORY' >&2
    exit 2
fi

source_root="$1"
python="$2"
wheel_dir="$3"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT

# Stage the package inputs only, excluding checkout-local build products.
mkdir -p "$stage/src"
cp -- "$source_root/pyproject.toml" "$source_root/README.md" "$stage/"
cp -R -- "$source_root/src/axolotl" "$stage/src/"
find "$stage/src" -type d -name '__pycache__' -prune -exec rm -r -- {} +
uv build --offline --wheel --no-build-isolation --python "$python" --out-dir "$wheel_dir" "$stage"
