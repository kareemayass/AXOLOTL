"""Verify the reviewed CPU locks, external environment and installed wheel."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PYTHON_VERSION = "3.10.22"
ROOT_MARKER = ".axolotl-environment.json"
IDENTITY = {"kind": "axolotl-framework-cpu", "schema_version": 1}
PROFILES = {
    ("Linux", "x86_64"): "cpu-linux-x86_64.lock",
    ("Darwin", "arm64"): "cpu-macos-arm64.lock",
}
HASHES = {
    "dev-tools.txt": "89038c0f30709b96f37a7b92ee58643127de1e8470d1b580e972d048744ff02b",
    "cpu-macos-arm64.lock": "52e8ca87bac316f6c51f4ddd3bb845c010a32484ce96c6f2d1b5122064097599",
    "cpu-linux-x86_64.lock": "3d9f047a0f611b67522e1de1583c9e1fbb259cca16683fbd45418c7b4a461ea4",
}


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def verify_specifications(repo: Path) -> None:
    if (repo / "environment/python-version").read_text().strip() != PYTHON_VERSION:
        raise ValueError("CPython pin mismatch")
    for name, digest in HASHES.items():
        if hashlib.sha256((repo / "environment" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {name}")


CORE_IMPORTS = (
    "numpy",
    "scipy",
    "sklearn",
    "torch",
    "ot",
    "threadpoolctl",
    "axolotl.geometry",
    "axolotl.optimal_transport",
    "axolotl.paths.interpolant",
    "axolotl.copulas",
    "axolotl.continuum",
    "axolotl.characterization.discrepancy",
)


def canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_versions(path: Path) -> dict[str, str]:
    """Read exact pins from the reviewed generated requirements lock."""
    versions = {}
    for line in path.read_text().splitlines():
        if line and not line[0].isspace() and not line.startswith("#"):
            match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s;\\]+)(?:\s+\\)?", line)
            if not match:
                raise ValueError(f"Unsupported lock entry: {line}")
            name, version = match.groups()
            name = canonical_name(name)
            if name in versions:
                raise ValueError(f"Duplicate locked distribution: {name}")
            versions[name] = version
    if not versions:
        raise ValueError("Dependency lock is empty")
    return versions


def verify_versions(expected: dict[str, str], actual: dict[str, str]) -> None:
    """Reject missing, drifted and unexpected distributions."""
    differences = {
        name: {"expected": version, "actual": actual.get(name)}
        for name, version in expected.items()
        if actual.get(name) != version
    }
    extras = sorted(set(actual) - set(expected) - {"axolotl-research"})
    if differences or extras:
        raise ValueError(f"Installed distribution drift: {differences}; unexpected: {extras}")


def resolve_environment_root(value: str, repo: Path) -> Path:
    """Require a dedicated external directory, resolving symlinks first."""
    if not value.strip():
        raise ValueError("An explicit external environment root is required")
    root = Path(value).expanduser().resolve()
    checkout = repo.resolve()
    if root.is_relative_to(checkout) or checkout.is_relative_to(root):
        raise ValueError("Environment root must be disjoint from the repository")
    if root.exists() and not root.is_dir():
        raise ValueError("Environment root is not a directory")
    return root


def verify_root_marker(root: Path) -> None:
    """Reject unrelated roots rather than refresh another environment."""
    marker = root / ROOT_MARKER
    if marker.is_symlink() or not marker.is_file() or json.loads(marker.read_text()) != IDENTITY:
        raise ValueError("External environment ownership marker mismatch")
    for name in ("venv", "ruff"):
        if (root / name).is_symlink():
            raise ValueError(f"Managed directory is a symlink: {name}")


def prepare_environment_root(root: Path) -> None:
    """Initialize an empty root without overwriting pre-existing user files."""
    if (root / ROOT_MARKER).exists() or (root / ROOT_MARKER).is_symlink():
        verify_root_marker(root)
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError("Refusing non-empty external root without an AXOLOTL marker")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ROOT_MARKER).open("x") as handle:
        json.dump(IDENTITY, handle)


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
        platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or result.returncode != 1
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


def check_native() -> None:
    """Exercise all packaged C++ kernels on a single synthetic interval."""
    import numpy as np

    from axolotl.copulas.native import FittingKernels, build

    with TemporaryDirectory() as folder:
        lib = Path(folder) / "fit.so"
        build(lib, fitting=True)
        kernels = FittingKernels(lib)
        a, b, x = np.zeros(1), np.ones(1), np.array([0.5])
        out = np.empty(1)
        kernels.cdf(1, a, b, b, 0.1, x, out)
        energy, _ = kernels.energy(a, b, a, a, b, 0.1, 0.0)
        grad = kernels.translate(a, b, b, 0.1, x, np.array([0]), b)
        np.testing.assert_allclose([out[0], energy, grad[0]], [0.5, 0.0, 0.0], rtol=0, atol=1e-12)


def check_runtime(repo: Path, root: Path, lock: Path) -> None:
    """Check installed package versions, AXOLOTL ownership and core imports."""
    if Path(sys.prefix).resolve() != root / "venv":
        raise ValueError("Interpreter is not from the selected CPU environment")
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

    def sources(root: Path) -> dict[Path, bytes]:
        return {
            f.relative_to(root): hashlib.sha256(f.read_bytes()).digest()
            for f in root.rglob("*")
            if f.suffix in (".py", ".cpp")
        }

    if sources(repo / "src/axolotl") != sources(installed_init.parent):
        raise ValueError("Installed Python or C++ source differs from the checkout")

    dependency_check = check_dependencies()
    for name in CORE_IMPORTS:
        importlib.import_module(name)
        print(f"PASS {name}", flush=True)
    check_native()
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
                "native_kernels": "passed",
                "lock_sha256": HASHES[lock.name],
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
    repo = repository_root()
    verify_specifications(repo)
    profile = PROFILES.get((platform.system(), platform.machine()))
    if (
        not profile
        or platform.python_implementation() != "CPython"
        or platform.python_version() != PYTHON_VERSION
    ):
        parser.error(f"Expected native Linux x86_64 or macOS ARM64 with CPython {PYTHON_VERSION}")
    root = resolve_environment_root(args.env_root, repo)
    if args.prepare_root:
        prepare_environment_root(root)
        print(root)
    else:
        verify_root_marker(root)
        check_runtime(repo, root, repo / "environment" / profile)


if __name__ == "__main__":
    main()
