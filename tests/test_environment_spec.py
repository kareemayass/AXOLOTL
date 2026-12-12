"""Technical tests; synthetic byte fixtures are not scientific evidence."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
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


check = load_script("check_environment")


class SpecificationTests(unittest.TestCase):
    def test_cpu_locks_and_integrity(self):
        check.verify_specifications(REPO)
        linux, mac = [
            check.locked_versions(REPO / "environment" / name) for name in check.PROFILES.values()
        ]
        self.assertEqual(linux.pop("torch"), mac.pop("torch") + "+cpu")
        self.assertEqual(linux, mac)
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            shutil.copytree(REPO / "environment", repo / "environment")
            for name in (*check.HASHES, "python-version"):
                path = repo / "environment" / name
                original = path.read_bytes()
                path.write_bytes(original + b"tampered")
                with self.assertRaises(ValueError):
                    check.verify_specifications(repo)
                path.write_bytes(original)

    def test_installed_runtime_requirements(self):
        from importlib.metadata import requires

        from packaging.requirements import Requirement

        expected = check.locked_versions(REPO / "environment" / "cpu-macos-arm64.lock")
        declared = [Requirement(r) for r in requires("axolotl-research")]
        self.assertEqual(
            {check.canonical_name(r.name): str(r.specifier) for r in declared},
            {
                name: "==" + expected[name]
                for name in ("numpy", "scipy", "torch", "pot", "scikit-learn", "threadpoolctl")
            },
        )

    def test_missing_compiler_and_existing_library(self):
        from axolotl.copulas.native import build

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"CXX": str(Path(folder) / "missing")}),
        ):
            lib = Path(folder) / "kernel.so"
            with self.assertRaisesRegex(RuntimeError, "CXX"):
                build(lib)
            lib.write_bytes(SYNTHETIC_BYTES)
            with self.assertRaises(FileExistsError):
                build(lib)
            self.assertEqual(lib.read_bytes(), SYNTHETIC_BYTES)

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


class PathAndCommandTests(unittest.TestCase):
    def test_repository_root_does_not_depend_on_working_directory(self):
        self.assertEqual(check.repository_root(), REPO)

    def test_root_resolution_rejects_checkout_ancestors_and_symlinks(self):
        for value in ["", str(REPO), str(REPO / "environment"), str(REPO.parent)]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                check.resolve_environment_root(value, REPO)
        with tempfile.TemporaryDirectory() as directory:
            alias = Path(directory) / "alias"
            alias.symlink_to(REPO, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                check.resolve_environment_root(str(alias), REPO)
            external = Path(directory) / "root with spaces"
            self.assertEqual(
                check.resolve_environment_root(str(external), REPO), external.resolve()
            )

    def test_nonempty_unowned_root_is_never_adopted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "user-file").write_bytes(SYNTHETIC_BYTES)
            with self.assertRaisesRegex(ValueError, "non-empty"):
                check.prepare_environment_root(root)
            self.assertEqual((root / "user-file").read_bytes(), SYNTHETIC_BYTES)
            self.assertFalse((root / check.ROOT_MARKER).exists())

    def test_owned_root_repeat_and_corruption_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "external"
            check.prepare_environment_root(root)
            check.prepare_environment_root(root)
            check.verify_root_marker(root)
            (root / check.ROOT_MARKER).write_text("{}")
            with self.assertRaisesRegex(ValueError, "marker mismatch"):
                check.verify_root_marker(root)

    def test_managed_directory_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "environment"
            check.prepare_environment_root(root)
            other = base / "other"
            other.mkdir()
            (root / "venv").symlink_to(other, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                check.verify_root_marker(root)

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
                for kernel in ("cdf.cpp", "smooth.cpp", "center_vjp.cpp"):
                    self.assertIn(f"axolotl/copulas/{kernel}", files)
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
        if fullname.split('.')[0] in {'torch', 'numpy', 'scipy', 'ot', 'sklearn'}:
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
