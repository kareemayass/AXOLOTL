"""Read-only identity checks for external research artifacts."""

import hashlib
import json
import re
from pathlib import Path


def verified_file(path: Path, expected: str) -> Path:
    """Return the file after streaming and checking its complete SHA-256."""
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("invalid SHA-256")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def external_file(root: Path, relative: str) -> Path:
    """Resolve a relative regular file within its authorized external root."""
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("expected a relative artifact path")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve(strict=True)) or not path.is_file():
        raise ValueError("artifact lies outside the root or is not a file")
    return path


def _inventory(root: Path, name: str, entry: dict) -> tuple[Path, dict[Path, str]]:
    manifest = verified_file(external_file(root, f"{name}/{entry['inventory']}"), entry["sha256"])
    if manifest.name == "manifest.json":
        records = [(k, v["sha256"]) for k, v in json.loads(manifest.read_text())["files"].items()]
    elif manifest.name == "SHA256SUMS":
        records = []
        for line in manifest.read_text().splitlines():
            digest, filename = line.split(maxsplit=1)
            records.append((filename, digest))
    else:
        raise ValueError("unknown inventory format")
    files = {Path(filename): digest for filename, digest in records}
    if not files or len(files) != len(records):
        raise ValueError("empty inventory or duplicate artifact")
    for filename in ([entry["recipe"]] if "recipe" in entry else []) + entry.get("controls", []):
        if Path(filename) not in files:
            raise ValueError("replay recipe or control missing from inventory")
    return manifest.parent, files


def verify_bundles(catalog: dict, root: Path, target: str) -> dict[str, int]:
    """Verify the target and its declared dependencies against pinned external inventories."""
    counts = {}
    visiting = set()

    def visit(name):
        if name in counts:
            return
        if name in visiting or name not in catalog:
            raise ValueError("cyclic or missing replay dependency")
        visiting.add(name)
        entry = catalog[name]
        for dependency in entry["requires"]:
            visit(dependency)
        directory, files = _inventory(root, name, entry)
        seen = set()
        for filename, checksum in files.items():
            path = external_file(directory, str(filename))
            if path in seen:
                raise ValueError("duplicate artifact")
            seen.add(verified_file(path, checksum))
        counts[name] = len(seen)
        visiting.remove(name)

    visit(target)
    return counts


def verified_member(root: Path, catalog: dict, bundle: str, filename: str) -> Path:
    """Resolve one named research input from a pinned SHA256SUMS inventory."""
    directory, files = _inventory(root, bundle, catalog[bundle])
    if Path(filename) not in files:
        raise ValueError("missing replay input")
    return verified_file(external_file(directory, filename), files[Path(filename)])
