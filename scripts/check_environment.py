"""Check exact specifications, installed sources/dependencies and 48 imports."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from fetch_unagi_source import (
    PYTHON_VERSION,
    read_manifest,
    repository_root,
    resolve_environment_root,
    verify_blob,
    verify_root_marker,
    verify_source,
    verify_specifications,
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


def import_names(entries: list[tuple[str, int, str]]) -> list[str]:
    names = {
        ".".join(Path(name).with_suffix("").parts).removesuffix(".__init__")
        for _, _, name in entries
        if name.startswith("UNAGI/") and name.endswith(".py")
    }
    return sorted(names) + ["jax", "numpyro", "scvi", "torchvision", "torchaudio"]


def check_runtime(repo: Path, root: Path, provenance: dict) -> dict:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Only Linux x86_64 CPU execution is validated")
    if platform.python_version() != PYTHON_VERSION:
        raise ValueError(f"Run with the managed Python {PYTHON_VERSION} interpreter")
    if Path(sys.prefix).resolve() != (root / "venv").resolve():
        raise ValueError("Interpreter is not from the selected external environment")
    verify_root_marker(root)
    entries = read_manifest(repo / "environment/unagi-source-files.tsv")
    verify_source(root / "source-verified", entries)
    expected = locked_versions(repo / "environment/cpu-linux-x86_64.lock")
    expected["scunagi"] = provenance["version"]
    actual = {
        canonical_name(d.metadata["Name"]): d.version for d in importlib.metadata.distributions()
    }
    verify_versions(expected, actual)
    dist = importlib.metadata.distribution("scUNAGI")
    for blob, size, name in entries:
        if name.startswith("UNAGI/"):
            with Path(dist.locate_file(name)).open("rb") as handle:
                verify_blob(handle.read(size + 1), blob, size, name)
    for notice in provenance["required_license_notices"]:
        paths = [f for f in dist.files or [] if Path(f).name == notice]
        if (
            len(paths) != 1
            or Path(dist.locate_file(paths[0])).read_bytes()
            != (root / "source-verified" / notice).read_bytes()
        ):
            raise ValueError(f"Installed upstream license notice mismatch: {notice}")

    package = importlib.import_module("axolotl")
    own_dist = importlib.metadata.distribution("axolotl-research")
    installed_init = Path(own_dist.locate_file("axolotl/__init__.py")).resolve()
    if (
        Path(package.__file__).resolve() != installed_init
        or hashlib.sha256(installed_init.read_bytes()).digest()
        != hashlib.sha256((repo / "src/axolotl/__init__.py").read_bytes()).digest()
    ):
        raise ValueError("AXOLOTL package ownership/source mismatch")
    subprocess.run(["uv", "pip", "check", "--python", sys.executable], check=True)

    for variable, directory in [
        ("MPLCONFIGDIR", "matplotlib"),
        ("NUMBA_CACHE_DIR", "numba-cache"),
        ("XDG_CACHE_HOME", "cache"),
    ]:
        os.environ[variable] = str(root / directory)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    names = import_names(entries)
    if len(names) != provenance["expected_imports"]:
        raise ValueError("Import inventory count mismatch")
    failures = []
    for name in names:
        try:
            importlib.import_module(name)
            print(f"PASS {name}", flush=True)
        except Exception as error:
            failures.append({"module": name, "error": repr(error)})
            print(f"FAIL {name}: {error!r}", flush=True)
    result = {
        "python": platform.python_version(),
        "unagi_commit": provenance["commit"],
        "distributions": len(actual),
        "axolotl_version": own_dist.version,
        "imports_passed": len(names) - len(failures),
        "imports_failed": failures,
        "specifications_and_source_integrity": "verified",
    }
    print(json.dumps(result), flush=True)
    if failures:
        raise ValueError("Upstream import checks failed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-root", default=os.environ.get("AXOLOTL_ENV_ROOT"))
    parser.add_argument(
        "--spec-only",
        action="store_true",
        help="Verify retained specifications without importing scientific packages",
    )
    args = parser.parse_args()
    try:
        repo = repository_root()
        provenance = verify_specifications(repo)
        if args.spec_only:
            print(json.dumps({"specifications": "verified", "unagi_commit": provenance["commit"]}))
            return
        if not args.env_root:
            raise ValueError("Specify --env-root or AXOLOTL_ENV_ROOT")
        check_runtime(repo, resolve_environment_root(args.env_root, repo), provenance)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Environment validation error: {error}\n")


if __name__ == "__main__":
    main()
