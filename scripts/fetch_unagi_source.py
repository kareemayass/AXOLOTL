"""Verify environment specifications and fetch pinned, external UNAGI files.

Only reviewed package/reference files are fetched. No research artifact is loaded.
"""

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

UNAGI_COMMIT = "ebea44a519adf24c8c243cbb6487373f1cb4d60d"
PYTHON_VERSION = "3.10.22"
LOCK_SHA256 = "856557065267e9f135b98fb609d588a0ad276cd339e4090cad0ac8bb518b8ba4"
INPUT_SHA256 = "9e1e973b99d14ee399e00a77c8ed042e59b264d031b0ca69c5813e3b864d516a"
MANIFEST_SHA256 = "692aee7ff5f11457eb1b3ce6f8a7f228fc5770aab4d7dfa1004de1cfa026c0ed"
ROOT_MARKER = ".axolotl-environment.json"
MAX_SOURCE_BYTES = 32 * 1024 * 1024


def repository_root() -> Path:
    """Locate specifications relative to this script, independent of cwd."""
    return Path(__file__).resolve().parents[1]


def read_manifest(path: Path) -> list[tuple[str, int, str]]:
    """Read Git blob identities, rejecting ambiguous or escaping paths."""
    entries = []
    seen = set()
    for line in path.read_text().splitlines():
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError("Source manifest needs three tab-separated fields")
        blob, size_text, name = fields
        size = int(size_text)
        parts = name.split("/")
        if (
            not re.fullmatch(r"[0-9a-f]{40}", blob)
            or not 0 <= size <= MAX_SOURCE_BYTES
            or not name
            or "\\" in name
            or PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in parts)
            or name in seen
        ):
            raise ValueError(f"Invalid or duplicate source manifest entry: {name!r}")
        entries.append((blob, size, name))
        seen.add(name)
    if not entries:
        raise ValueError("Source manifest is empty")
    return entries


def verify_specifications(repo: Path) -> dict:
    """Fail before installation if a reviewed specification has drifted."""
    env = repo / "environment"
    for name, expected in [
        ("cpu-linux-x86_64.lock", LOCK_SHA256),
        ("cpu-linux-x86_64.in", INPUT_SHA256),
        ("unagi-source-files.tsv", MANIFEST_SHA256),
    ]:
        if hashlib.sha256((env / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Specification SHA256 mismatch: {name}")
    provenance = json.loads((env / "unagi-provenance.json").read_text())
    expected = {
        "commit": UNAGI_COMMIT,
        "python": PYTHON_VERSION,
        "uv": "0.13.6",
        "lock_sha256": LOCK_SHA256,
        "input_sha256": INPUT_SHA256,
        "source_manifest_sha256": MANIFEST_SHA256,
        "distribution": "scUNAGI",
        "version": "0.5.10",
        "selected_source_files": 55,
        "package_files": 48,
        "expected_imports": 48,
        "required_license_notices": [
            "LICENSE.txt",
            "LICENSE-LEGACY.txt",
            "LICENSE-NONCOMMERCIAL.txt",
        ],
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"Provenance mismatch: {key}")
    if (env / "python-version").read_text().strip() != PYTHON_VERSION:
        raise ValueError("Interpreter pin mismatch")
    entries = read_manifest(env / "unagi-source-files.tsv")
    if len(entries) != provenance["selected_source_files"]:
        raise ValueError("Source file count mismatch")
    return provenance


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
    if marker.is_symlink() or json.loads(marker.read_text()) != {
        "kind": "axolotl-cpu-environment",
        "schema_version": 1,
        "unagi_commit": UNAGI_COMMIT,
    }:
        raise ValueError("External environment ownership marker mismatch")
    for name in (
        "venv",
        "source-verified",
        "uv-cache",
        "python",
        "bin",
        "cache",
        "matplotlib",
        "numba-cache",
    ):
        child = root / name
        if child.is_symlink() or not child.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Managed environment directory is a symlink or escapes root: {name}")


def prepare_environment_root(root: Path) -> None:
    """Initialize an empty root without overwriting pre-existing user files."""
    if (root / ROOT_MARKER).exists() or (root / ROOT_MARKER).is_symlink():
        verify_root_marker(root)
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError("Refusing non-empty external root without an AXOLOTL marker")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ROOT_MARKER).open("x") as handle:
        json.dump(
            {"kind": "axolotl-cpu-environment", "schema_version": 1, "unagi_commit": UNAGI_COMMIT},
            handle,
            indent=2,
        )
        handle.write("\n")


def checked_target(destination: Path, name: str) -> Path:
    """Keep manifest targets inside the designated external source tree."""
    target = destination / name
    if (
        destination.is_symlink()
        or target.is_symlink()
        or not target.resolve().is_relative_to(destination.resolve())
    ):
        raise ValueError(f"Source path escapes destination or is a symlink: {name}")
    return target


def verify_blob(content: bytes, blob: str, size: int, name: str) -> None:
    """Check exact length and Git's canonical blob hash without deserialization."""
    actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if len(content) != size or actual != blob:
        raise ValueError(f"Git blob verification failed: {name}")


def verify_source(destination: Path, entries: list[tuple[str, int, str]]) -> None:
    """Validate retained sources without fetching or repairing them."""
    for blob, size, name in entries:
        with checked_target(destination, name).open("rb") as handle:
            verify_blob(handle.read(size + 1), blob, size, name)


def fetch_source(destination: Path, entries: list[tuple[str, int, str]]) -> None:
    """Fetch missing pinned files; preserve and reject modified existing files."""
    for blob, size, name in entries:
        target = checked_target(destination, name)
        if target.exists():
            with target.open("rb") as handle:
                content = handle.read(size + 1)
        else:
            url = f"https://raw.githubusercontent.com/mcgilldinglab/UNAGI/{UNAGI_COMMIT}/{name}"
            with urlopen(url, timeout=90) as response:
                content = response.read(size + 1)
        verify_blob(content, blob, size, name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target = checked_target(destination, name)
            with target.open("xb") as handle:
                handle.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-root", required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--validate-only", action="store_true")
    actions.add_argument("--prepare-root", action="store_true")
    args = parser.parse_args()
    try:
        repo = repository_root()
        verify_specifications(repo)
        root = resolve_environment_root(args.env_root, repo)
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise ValueError("Only Linux x86_64 CPU setup is validated")
        if args.prepare_root:
            prepare_environment_root(root)
        elif not args.validate_only:
            verify_root_marker(root)
            fetch_source(
                root / "source-verified", read_manifest(repo / "environment/unagi-source-files.tsv")
            )
        print(root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Environment setup error: {error}\n")


if __name__ == "__main__":
    main()
