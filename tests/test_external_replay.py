import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from axolotl.replay import external_file, verified_member, verify_bundles


class ReplayTests(unittest.TestCase):
    def test_relocated_dependency_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            catalog = {}
            for name in ("input", "derived"):
                directory = root / name
                directory.mkdir()
                data = directory / "value"
                data.write_bytes(name.encode())
                digest = hashlib.sha256(data.read_bytes()).hexdigest()
                manifest = directory / ("manifest.json" if name == "input" else "SHA256SUMS")
                manifest.write_text(
                    json.dumps({"files": {"value": {"sha256": digest}}})
                    if name == "input"
                    else f"{digest}  ./value\n"
                )
                catalog[name] = dict(
                    inventory=manifest.name,
                    sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    requires=[] if name == "input" else ["input"],
                )
            self.assertEqual(verify_bundles(catalog, root, "derived"), {"input": 1, "derived": 1})
            self.assertEqual(
                verified_member(root, catalog, "derived", "value"), root / "derived/value"
            )
            (root / "input/value").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_bundles(catalog, root, "derived")
            catalog["input"]["requires"] = ["derived"]
            with self.assertRaisesRegex(ValueError, "cyclic"):
                verify_bundles(catalog, root, "derived")

    def test_reject_escaping_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "root"
            root.mkdir()
            outside = Path(folder) / "private"
            outside.touch()
            (root / "link").symlink_to(outside)
            for relative in ("../private", "link", str(outside)):
                with self.assertRaises(ValueError):
                    external_file(root, relative)
