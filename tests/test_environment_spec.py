"""Technical tests; synthetic byte fixtures are not scientific evidence."""

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
SYNTHETIC_BYTES = b"Synthetic software fixture only; not experimental evidence.\n"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = load_script("fetch_unagi_source")
with patch.dict(sys.modules, {"fetch_unagi_source": fetch}):
    check = load_script("check_environment")


def blob_entry(name="UNAGI/fixture.py", content=SYNTHETIC_BYTES):
    digest = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    return digest, len(content), name


@contextmanager
def temporary_specification():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        shutil.copytree(REPO / "environment", root / "environment")
        yield root


class SpecificationTests(unittest.TestCase):
    def test_real_lock_manifest_and_import_inventory(self):
        provenance = fetch.verify_specifications(REPO)
        entries = fetch.read_manifest(REPO / "environment/unagi-source-files.tsv")
        self.assertEqual(len(entries), 55)
        names = check.import_names(entries)
        self.assertEqual(len(names), provenance["expected_imports"])
        self.assertEqual(len(set(names)), 48)
        self.assertIn("UNAGI.utils.evaluate", names)
        self.assertFalse(any("/example/" in name for _, _, name in entries))
        self.assertTrue(check.locked_versions(REPO / "environment/cpu-linux-x86_64.lock"))

    def test_lock_and_source_selector_tampering_fail(self):
        for name in ["cpu-linux-x86_64.lock", "unagi-source-files.tsv"]:
            with self.subTest(name=name), temporary_specification() as repo:
                path = repo / "environment" / name
                path.write_bytes(path.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    fetch.verify_specifications(repo)

    def test_python_and_source_provenance_drift_fail(self):
        with temporary_specification() as repo:
            (repo / "environment/python-version").write_text("3.11.0\n")
            with self.assertRaisesRegex(ValueError, "Interpreter pin"):
                fetch.verify_specifications(repo)
        with temporary_specification() as repo:
            path = repo / "environment/unagi-provenance.json"
            data = json.loads(path.read_text())
            data["commit"] = "0" * 40
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Provenance mismatch: commit"):
                fetch.verify_specifications(repo)

    def test_lock_parser_rejects_unpinned_or_duplicate_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.lock"
            for content in ["fixture>=1.0\n", "fixture==1.0\nFixture==1.0\n", "# empty\n"]:
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        check.locked_versions(path)

    def test_missing_changed_and_unreviewed_versions_fail(self):
        expected = {"fixture": "1.0"}
        for actual in [{}, {"fixture": "2.0"}, {"fixture": "1.0", "extra": "1.0"}]:
            with self.subTest(actual=actual), self.assertRaisesRegex(ValueError, "drift"):
                check.verify_versions(expected, actual)
        check.verify_versions(expected, {"fixture": "1.0", "axolotl-research": "0.0.0.dev0"})


class SourceSafetyTests(unittest.TestCase):
    def test_empty_upstream_initializers_are_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.tsv"
            digest, size, name = blob_entry("UNAGI/__init__.py", b"")
            path.write_text(f"{digest}\t{size}\t{name}\n")
            self.assertEqual(fetch.read_manifest(path), [(digest, size, name)])

    def test_manifest_rejects_traversal_absolute_duplicate_and_invalid_rows(self):
        digest, size, _ = blob_entry()
        cases = [
            f"{digest}\t{size}\t../escape.py\n",
            f"{digest}\t{size}\t/absolute.py\n",
            f"{digest}\t{size}\tUNAGI/./fixture.py\n",
            f"{digest}\t{size}\tUNAGI\\fixture.py\n",
            f"{digest}\t{size}\tUNAGI//fixture.py\n",
            f"{digest}\t-1\tUNAGI/fixture.py\n",
            f"{digest}\t{fetch.MAX_SOURCE_BYTES + 1}\tUNAGI/fixture.py\n",
            f"bad\t{size}\tUNAGI/fixture.py\n",
            "malformed\n",
            "",
            f"{digest}\t{size}\tUNAGI/fixture.py\n" * 2,
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.tsv"
            for content in cases:
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        fetch.read_manifest(path)

    def test_verified_fetch_is_repeatable_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            entry = blob_entry()
            with patch.object(fetch, "urlopen", return_value=io.BytesIO(SYNTHETIC_BYTES)) as remote:
                fetch.fetch_source(root, [entry])
                remote.assert_called_once()
            with patch.object(fetch, "urlopen", side_effect=AssertionError("No network expected")):
                fetch.fetch_source(root, [entry])
                fetch.verify_source(root, [entry])
            self.assertEqual((root / entry[2]).read_bytes(), SYNTHETIC_BYTES)

    def test_bad_download_is_not_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            for content in [b"truncated", SYNTHETIC_BYTES + b"oversized"]:
                with self.subTest(content=content):
                    with patch.object(fetch, "urlopen", return_value=io.BytesIO(content)):
                        with self.assertRaisesRegex(ValueError, "Git blob verification"):
                            fetch.fetch_source(root, [blob_entry()])
                    self.assertFalse((root / "UNAGI/fixture.py").exists())

    def test_modified_existing_source_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "UNAGI/fixture.py"
            target.parent.mkdir()
            target.write_bytes(b"modified synthetic fixture")
            with patch.object(fetch, "urlopen", side_effect=AssertionError("No network expected")):
                with self.assertRaisesRegex(ValueError, "Git blob verification"):
                    fetch.fetch_source(root, [blob_entry()])
            self.assertEqual(target.read_bytes(), b"modified synthetic fixture")

    def test_symlink_parent_cannot_escape_source_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            other = base / "unrelated"
            other.mkdir()
            (source / "UNAGI").symlink_to(other, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "escapes"):
                fetch.checked_target(source, "UNAGI/fixture.py")
            alias = base / "alias"
            alias.symlink_to(source, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                fetch.checked_target(alias, "fixture.py")
            self.assertEqual(list(other.iterdir()), [])


class PathAndCommandTests(unittest.TestCase):
    def test_repository_root_does_not_depend_on_working_directory(self):
        self.assertEqual(fetch.repository_root(), REPO)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(REPO / "scripts/check_environment.py"), "--spec-only"],
                cwd=directory,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["specifications"], "verified")

    def test_root_resolution_rejects_checkout_ancestors_and_symlinks(self):
        for value in ["", str(REPO), str(REPO / "environment"), str(REPO.parent)]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                fetch.resolve_environment_root(value, REPO)
        with tempfile.TemporaryDirectory() as directory:
            alias = Path(directory) / "alias"
            alias.symlink_to(REPO, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                fetch.resolve_environment_root(str(alias), REPO)
            external = Path(directory) / "root with spaces"
            self.assertEqual(
                fetch.resolve_environment_root(str(external), REPO), external.resolve()
            )

    def test_nonempty_unowned_root_is_never_adopted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "user-file").write_bytes(SYNTHETIC_BYTES)
            with self.assertRaisesRegex(ValueError, "non-empty"):
                fetch.prepare_environment_root(root)
            self.assertEqual((root / "user-file").read_bytes(), SYNTHETIC_BYTES)
            self.assertFalse((root / fetch.ROOT_MARKER).exists())

    def test_owned_root_repeat_and_corruption_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "external"
            fetch.prepare_environment_root(root)
            fetch.prepare_environment_root(root)
            fetch.verify_root_marker(root)
            (root / fetch.ROOT_MARKER).write_text("{}")
            with self.assertRaisesRegex(ValueError, "marker mismatch"):
                fetch.verify_root_marker(root)

    def test_managed_directory_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "environment"
            fetch.prepare_environment_root(root)
            other = base / "other"
            other.mkdir()
            (root / "venv").symlink_to(other, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                fetch.verify_root_marker(root)

    def test_setup_missing_root_and_unknown_option_fail_before_installation(self):
        import os

        clean_environment = dict(os.environ)
        clean_environment.pop("AXOLOTL_ENV_ROOT", None)
        for arguments in [[], ["--env-root"], ["--unknown"]]:
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    ["bash", str(REPO / "scripts/setup_cpu.sh"), *arguments],
                    env=clean_environment,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Usage:", result.stderr)

    def test_gitignore_protects_research_assets_without_hiding_specifications(self):
        protected = [
            "data/input.csv",
            "assets/actual-manifest.json",
            "runs/run/provenance.json",
            "results/plot.png",
            "private/model.pth",
            "private/data.h5ad",
            "private/attribute.pkl.gz",
            "private/embedding.npy",
            "private/model.safetensors",
            "private/reads.bam",
            "research_notes/review.md",
            "private/analysis.ipynb",
            ".env",
            ".env.production",
            ".pypirc",
            ".venv/bin/python",
            "src/axolotl/__pycache__/test.pyc",
            "build/lib/axolotl/stale.py",
            "dist/axolotl.whl",
        ]
        result = subprocess.run(
            ["git", "-C", str(REPO), "check-ignore", "--no-index", "--stdin"],
            input="\n".join(protected) + "\n",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(result.stdout.splitlines()), set(protected))
        for name in [
            "docs/specifications/research_design.md",
            "environment/cpu-linux-x86_64.lock",
            "tests/test_environment_spec.py",
            "pyproject.toml",
        ]:
            result = subprocess.run(
                ["git", "-C", str(REPO), "check-ignore", "--no-index", name],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1, name)


class InstalledPackageTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("uv"), "wheel regression requires managed uv")
    def test_clean_wheel_excludes_stale_build_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkout = root / "checkout with spaces"
            checkout.mkdir()
            for name in ("README.md", "pyproject.toml"):
                shutil.copy2(REPO / name, checkout / name)
            shutil.copytree(REPO / "src/axolotl", checkout / "src/axolotl")
            stale = checkout / "build/lib/axolotl/stale.py"
            stale.parent.mkdir(parents=True)
            stale.write_text("# synthetic obsolete module\n")
            output = root / "wheels"
            result = subprocess.run(
                [
                    "bash",
                    str(REPO / "scripts/build_package.sh"),
                    str(checkout),
                    sys.executable,
                    str(output),
                ],
                env={**os.environ, "UV_CACHE_DIR": str(root / "uv-cache")},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            (wheel,) = output.glob("*.whl")
            with ZipFile(wheel) as archive:
                files = archive.namelist()
                self.assertIn("axolotl/geometry/base.py", files)
                self.assertNotIn("axolotl/stale.py", files)
            self.assertTrue(stale.exists())

    def test_installed_namespace_is_lightweight_and_owned_by_this_distribution(self):
        program = """
import importlib.abc
import importlib.metadata
import pathlib
import random
import sys

class BlockScientificImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'UNAGI', 'torch', 'scanpy', 'anndata', 'numpy', 'jax'}:
            raise AssertionError('Heavy import attempted: ' + fullname)

sys.meta_path.insert(0, BlockScientificImports())
state = random.getstate()
before = set(pathlib.Path.cwd().iterdir())
import axolotl
assert random.getstate() == state
assert set(pathlib.Path.cwd().iterdir()) == before
dist = importlib.metadata.distribution('axolotl-research')
assert dist.version == '0.0.0.dev0'
assert pathlib.Path(axolotl.__file__).resolve() == pathlib.Path(dist.locate_file('axolotl/__init__.py')).resolve()
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-c", program], cwd=directory, capture_output=True, text=True
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
