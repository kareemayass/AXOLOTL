"""Prepare or verify the external macOS ARM64 core CPU environment."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

from check_environment import canonical_name, locked_versions, verify_versions
from fetch_unagi_source import (
    PYTHON_VERSION,
    ROOT_MARKER,
    repository_root,
    resolve_environment_root,
)

LOCK_SHA256 = "9bb8c3e86382e9a57dc6af0cfed4e2bd0e1cc1b9ef030ce95a9c418b0794638e"
ROOT_IDENTITY = {"kind": "axolotl-macos-arm64-core", "schema_version": 1}
CORE_IMPORTS = (
    "numpy",
    "scipy",
    "sklearn",
    "torch",
    "ot",
    "torchdiffeq",
    "threadpoolctl",
    "axolotl.geometry",
    "axolotl.optimal_transport",
    "axolotl.conditional_interpolant",
    "axolotl.metric_flow_matching",
    "axolotl.ode_integration",
    "axolotl.trajectory_segmentation",
)


def verify_root(root: Path, *, prepare: bool = False) -> None:
    """Identify owned roots and reject symlinks for managed paths."""
    marker = root / ROOT_MARKER
    for name in (ROOT_MARKER, "venv", "ruff", "uv-cache"):
        if (root / name).is_symlink():
            raise ValueError(f"Managed path is a symlink: {name}")
    if prepare and not marker.exists():
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError("Refusing a non-empty root without an AXOLOTL macOS marker")
        with marker.open("x") as handle:
            json.dump(ROOT_IDENTITY, handle)
            handle.write("\n")
    if json.loads(marker.read_text()) != ROOT_IDENTITY:
        raise ValueError("External macOS core environment ownership marker mismatch")


def check_dependencies() -> str:
    """Require a clean dependency check apart from the verified PyTorch tag."""
    result = subprocess.run(
        [
            "uv",
            "--no-config",
            "--no-cache",
            "--color",
            "never",
            "pip",
            "check",
            "--python",
            sys.executable,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode == 0:
        return "passed"

    diagnostics = (result.stdout + result.stderr).splitlines()
    torch_dist = importlib.metadata.distribution("torch")
    known_tag = "Tag: cp310-cp310-macosx_11_0_x86_64"
    if (
        result.returncode != 1
        or diagnostics[-2:]
        != [
            "Found 1 incompatibility",
            "The package `torch` was built for a different platform",
        ]
        or torch_dist.version != "2.0.1"
        or known_tag not in (torch_dist.read_text("WHEEL") or "").splitlines()
    ):
        result.check_returncode()

    # The hash-locked PyPI ARM64 wheel carries an x86_64 WHEEL tag.
    for name in ("torch/_C.cpython-310-darwin.so", "torch/lib/libtorch_cpu.dylib"):
        path = torch_dist.locate_file(name)
        kind = subprocess.check_output(["/usr/bin/file", "-bL", str(path)], text=True).strip()
        if not kind.startswith("Mach-O 64-bit ") or not kind.endswith(" arm64"):
            raise ValueError(f"Expected a native ARM64 PyTorch binary: {name}")
    print("Verified ARM64 PyTorch binaries for the published WHEEL tag mismatch.", flush=True)
    return "passed_with_torch_wheel_tag_exception"


def check_runtime(repo: Path, root: Path, lock: Path) -> None:
    """Check installed package versions, AXOLOTL ownership and core imports."""
    if Path(sys.prefix).resolve() != root / "venv":
        raise ValueError("Interpreter is not from the selected macOS core environment")
    actual = {
        canonical_name(dist.metadata["Name"]): dist.version
        for dist in importlib.metadata.distributions()
    }
    verify_versions(locked_versions(lock), actual)

    package = importlib.import_module("axolotl")
    distribution = importlib.metadata.distribution("axolotl-research")
    installed_init = Path(distribution.locate_file("axolotl/__init__.py")).resolve()
    if Path(package.__file__).resolve() != installed_init or not installed_init.is_relative_to(
        root / "venv"
    ):
        raise ValueError("AXOLOTL package ownership mismatch")
    source = repo / "src/axolotl"
    for source_file in source.rglob("*.py"):
        installed_file = installed_init.parent / source_file.relative_to(source)
        if source_file.read_bytes() != installed_file.read_bytes():
            raise ValueError(
                f"AXOLOTL installed source mismatch: {source_file.relative_to(source)}"
            )

    dependency_check = check_dependencies()
    for name in CORE_IMPORTS:
        importlib.import_module(name)
        print(f"PASS {name}", flush=True)
    threadpoolctl = importlib.import_module("threadpoolctl")
    runtimes = [
        {
            "api": pool["internal_api"],
            "library": Path(pool["filepath"]).name,
            "version": pool["version"],
            "threads": pool["num_threads"],
        }
        for pool in threadpoolctl.threadpool_info()
    ]
    print(
        json.dumps(
            {
                "platform": f"{platform.system()} {platform.machine()}",
                "python": platform.python_version(),
                "lock_sha256": LOCK_SHA256,
                "locked_distributions": len(actual) - 1,
                "axolotl_version": distribution.version,
                "imports_passed": len(CORE_IMPORTS),
                "dependency_check": dependency_check,
                "thread_runtimes": runtimes,
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-root", required=True)
    parser.add_argument("--prepare-root", action="store_true")
    args = parser.parse_args()
    try:
        if (platform.system(), platform.machine(), platform.python_implementation()) != (
            "Darwin",
            "arm64",
            "CPython",
        ) or platform.python_version() != PYTHON_VERSION:
            raise ValueError(f"Requires native macOS ARM64 CPython {PYTHON_VERSION}")
        repo = repository_root()
        lock = repo / "environment/cpu-macos-arm64.lock"
        if hashlib.sha256(lock.read_bytes()).hexdigest() != LOCK_SHA256:
            raise ValueError("macOS core lock SHA256 mismatch")
        root = resolve_environment_root(args.env_root, repo)
        verify_root(root, prepare=args.prepare_root)
        if args.prepare_root:
            print(root)
        else:
            check_runtime(repo, root, lock)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"macOS core environment error: {error}\n")


if __name__ == "__main__":
    main()
