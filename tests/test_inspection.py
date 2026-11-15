"""Small synthetic H5AD fixtures validate software only, never scientific claims."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from axolotl.inspect_h5ad import InspectionError, human_summary, inspect_h5ad, write_reports

CLI = str(Path(sys.executable).parent / "axolotl-inspect-h5ad")


def strings(group, key, values):
    ds = group.create_dataset(key, data=values, dtype=h5py.string_dtype("utf-8"))
    ds.attrs.update({"encoding-type": "string-array", "encoding-version": "0.2.0"})
    return ds


def frame(group, names):
    group.attrs.update({"encoding-type": "dataframe", "encoding-version": "0.2.0", "_index": "_index"})
    strings(group, "_index", names)
    return group


def fixture(path, x=None, *, obs_ids=None, var_ids=None):
    """Write an explicitly synthetic AnnData encoding, without importing AnnData."""
    if x is None:
        x = np.array([[0, 2, 0], [3, 0, 4]], dtype=np.float32)
    obs_ids = obs_ids if obs_ids is not None else [f"PRIVATE_SYNTHETIC_CELL_{i}" for i in range(x.shape[0])]
    var_ids = var_ids if var_ids is not None else [f"ENSG{i:011d}.1" for i in range(x.shape[1])]
    with h5py.File(path, "w") as handle:
        handle.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        ds = handle.create_dataset("X", data=x)
        ds.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
        obs = frame(handle.create_group("obs"), obs_ids)
        var = frame(handle.create_group("var"), var_ids)
        obs.create_dataset("numeric", data=np.array([np.nan] + [1.0] * (len(obs_ids) - 1)) if obs_ids else np.array([], dtype=float))
        strings(obs, "donor_id", ["PRIVATE_SYNTHETIC_DONOR"] * len(obs_ids))
        var.create_dataset("feature_flag", data=np.ones(len(var_ids), dtype=bool))


def sparse(group, encoding, shape):
    group.attrs.update({"encoding-type": encoding, "encoding-version": "0.1.0", "shape": shape})
    group.create_dataset("data", data=np.array([1, 0, 2], dtype=np.float32))
    group.create_dataset("indices", data=[0, 1, 2] if encoding == "csr_matrix" else [0, 0, 1])
    group.create_dataset("indptr", data=[0, 2, 3] if encoding == "csr_matrix" else [0, 1, 2, 3])


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.path = self.root / "PRIVATE_SYNTHETIC_FILENAME.h5ad"
        fixture(self.path)

    def tearDown(self):
        self.temporary.cleanup()

    def test_dense_structure_hash_and_original_preservation(self):
        before = self.path.read_bytes()
        stamp = self.path.stat()
        report = inspect_h5ad(self.path, scan_x=True, chunk_bytes=4096)
        self.assertEqual(report["input"]["sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(report["input"]["size_bytes"], len(before))
        self.assertEqual(report["encoding"], {"type": "anndata", "version": "0.1.0"})
        self.assertEqual(report["hdf5"]["access_mode"], "r")
        self.assertEqual((report["n_observations"], report["n_variables"]), (2, 3))
        self.assertEqual(report["X"]["shape"], [2, 3])
        self.assertEqual(report["X"]["dtype"], "float32")
        self.assertEqual(report["X"]["nonzero_count"]["count"], 3)
        self.assertEqual(report["X"]["nonzero_count"]["zero_fraction"], 0.5)
        self.assertEqual(report["obs"]["columns"]["numeric"]["missingness"]["count"], 1)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.path.stat().st_mtime_ns, stamp.st_mtime_ns)
        self.assertEqual(self.path.stat().st_ctime_ns, stamp.st_ctime_ns)

    def test_default_does_not_read_dense_x_payload(self):
        original = h5py.Dataset.__getitem__
        def guarded(ds, selection):
            if ds.name == "/X":
                raise AssertionError("Dense X was read without --scan-x")
            return original(ds, selection)
        with patch.object(h5py.Dataset, "__getitem__", guarded):
            report = inspect_h5ad(self.path)
        self.assertEqual(report["X"]["nonzero_count"]["status"], "not_scanned")

    def test_numeric_scan_uses_bounded_slices(self):
        x = (np.arange(4000).reshape(50, 80) % 3).astype(np.float32)
        fixture(self.path, x)
        original = h5py.Dataset.__getitem__
        reads = []
        def guarded(ds, selection):
            if ds.name == "/X":
                self.assertIsInstance(selection, tuple)
                self.assertTrue(all(isinstance(v, slice) for v in selection))
                result = original(ds, selection)
                self.assertLessEqual(result.nbytes, 4096)
                reads.append(result.size)
                return result
            return original(ds, selection)
        with patch.object(h5py.Dataset, "__getitem__", guarded):
            report = inspect_h5ad(self.path, scan_x=True, chunk_bytes=4096)
        self.assertGreater(len(reads), 1)
        self.assertEqual(report["X"]["nonzero_count"]["count"], int(np.count_nonzero(x)))

    def test_csr_and_csc_distinguish_stored_entries_from_nonzeros(self):
        for encoding in ["csr_matrix", "csc_matrix"]:
            with self.subTest(encoding=encoding):
                fixture(self.path)
                with h5py.File(self.path, "r+") as handle:
                    del handle["X"]
                    sparse(handle.create_group("X"), encoding, [2, 3])
                report = inspect_h5ad(self.path, scan_x=True)
                self.assertEqual(report["X"]["representation"], encoding)
                self.assertEqual(report["X"]["stored_entries"], 3)
                self.assertEqual(report["X"]["stored_nonzero_values"], 2)
                self.assertEqual(report["X"]["nonzero_count"]["status"], "unavailable_without_canonicalization")

    def test_categorical_nullable_missingness_and_label_free_summaries(self):
        with h5py.File(self.path, "r+") as handle:
            category = handle["obs"].create_group("cell_type")
            category.attrs["encoding-type"] = "categorical"
            category.create_dataset("codes", data=[0, -1])
            strings(category, "categories", ["PRIVATE_SYNTHETIC_CATEGORY"])
            nullable = handle["obs"].create_group("nullable_count")
            nullable.attrs["encoding-type"] = "nullable-integer"
            nullable.create_dataset("values", data=[7, 42])
            nullable.create_dataset("mask", data=[False, True])
        report = inspect_h5ad(self.path)
        columns = report["obs"]["columns"]
        self.assertEqual(columns["cell_type"]["missingness"]["count"], 1)
        self.assertEqual(columns["cell_type"]["categorical_summary"]["observed_levels"], 1)
        self.assertEqual(columns["nullable_count"]["missingness"]["count"], 1)
        rendered = json.dumps(report) + human_summary(report)
        self.assertNotIn("PRIVATE_SYNTHETIC", rendered)

    def test_ordered_fingerprint_is_independent_of_chunks_and_order_sensitive(self):
        ids = ["SYNTHETIC_A", "SYNTHETIC_B"]
        fixture(self.path, obs_ids=ids)
        digest = hashlib.sha256(b"axolotl-ordered-identifiers-v1\0")
        digest.update((2).to_bytes(8, "big"))
        for text in ids:
            raw = text.encode()
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        first = inspect_h5ad(self.path, chunk_bytes=4096)
        self.assertEqual(first["obs"]["ordered_identifiers"]["sha256"], digest.hexdigest())
        self.assertEqual(inspect_h5ad(self.path)["obs"]["ordered_identifiers"], first["obs"]["ordered_identifiers"])
        fixture(self.path, obs_ids=list(reversed(ids)))
        self.assertNotEqual(inspect_h5ad(self.path)["obs"]["ordered_identifiers"]["sha256"], digest.hexdigest())
        self.assertEqual(first["var"]["ordered_identifiers"]["lexical_pattern_counts"]["ENSG_pattern"], 3)

    def test_layers_raw_arrays_graphs_and_candidates(self):
        with h5py.File(self.path, "r+") as handle:
            layers = handle.create_group("layers")
            layers.create_dataset("spliced", data=np.zeros((2, 3)))
            layers.create_dataset("unspliced", data=np.ones((2, 3)))
            for slot, key, shape in [("obsm", "z", (2, 2)), ("varm", "loadings", (3, 2)),
                                      ("obsp", "connectivities", (2, 2)), ("varp", "gene_graph", (3, 3))]:
                handle.create_group(slot).create_dataset(key, data=np.ones(shape))
            handle["obsm"].create_dataset("X_umap", data=np.zeros((2, 2)))
            raw = handle.create_group("raw")
            raw.attrs["encoding-type"] = "raw"
            raw.create_dataset("X", data=np.zeros((2, 4)))
            frame(raw.create_group("var"), ["SYNTHETIC_GENE"] * 4)
            uns = handle.create_group("uns")
            edges = uns.create_group("edges")
            edges.create_dataset("PRIVATE_SYNTHETIC_NESTED_KEY", data=[1, 2])
            strings(uns, "donor_metadata", ["PRIVATE_SYNTHETIC_UNS_VALUE"])
        report = inspect_h5ad(self.path)
        self.assertTrue(report["velocity_layer_availability"]["spliced"]["listed"])
        self.assertTrue(report["velocity_layer_availability"]["unspliced"]["listed"])
        self.assertEqual(report["raw"]["X"]["shape"], [2, 4])
        self.assertEqual(report["varp"]["fields"]["gene_graph"]["shape"], [3, 3])
        self.assertTrue(any(c["field"] == "obsm/z" for c in report["candidate_interpretations"]))
        self.assertTrue(all("unverified" in c["semantics"] for c in report["candidate_interpretations"]))
        self.assertNotIn("PRIVATE_SYNTHETIC", json.dumps(report))

    def test_missing_optional_fields_and_x(self):
        with h5py.File(self.path, "r+") as handle:
            del handle["X"]
        report = inspect_h5ad(self.path)
        self.assertEqual(report["X"]["status"], "absent_or_link_not_followed")
        self.assertEqual(report["raw"]["status"], "absent_or_link_not_followed")
        self.assertFalse(report["velocity_layer_availability"]["spliced"]["listed"])

    def test_external_and_soft_links_are_not_followed(self):
        for link in [h5py.ExternalLink("PRIVATE_SYNTHETIC_EXTERNAL.h5", "/X"), h5py.SoftLink("/obs/_index")]:
            with self.subTest(link=type(link).__name__):
                fixture(self.path)
                with h5py.File(self.path, "r+") as handle:
                    del handle["X"]
                    handle["X"] = link
                report = inspect_h5ad(self.path, scan_x=True)
                self.assertEqual(report["X"]["status"], "absent_or_link_not_followed")
                self.assertIn("link_not_followed", [i["code"] for i in report["issues"]])
                self.assertNotIn("PRIVATE_SYNTHETIC", json.dumps(report))

    def test_virtual_and_external_storage_payloads_are_never_read(self):
        fixture(self.path)
        layout = h5py.VirtualLayout(shape=(2, 3), dtype="f4")
        layout[:] = h5py.VirtualSource(str(self.root / "nonexistent.h5"), "X", shape=(2, 3))
        with h5py.File(self.path, "r+") as handle:
            del handle["X"]
            handle.create_virtual_dataset("X", layout)
        report = inspect_h5ad(self.path, scan_x=True)
        self.assertTrue(report["X"]["virtual"])
        self.assertFalse(report["X"]["value_reads_permitted"])
        fixture(self.path)
        with h5py.File(self.path, "r+") as handle:
            del handle["X"]
            handle.create_dataset("X", shape=(2, 3), dtype="f4",
                                  external=[(str(self.root / "not-opened.bin"), 0, h5py.h5f.UNLIMITED)])
        report = inspect_h5ad(self.path, scan_x=True)
        self.assertTrue(report["X"]["external_storage"])
        self.assertFalse((self.root / "not-opened.bin").exists())

    def test_cycle_and_traversal_limits_are_explicit(self):
        with h5py.File(self.path, "r+") as handle:
            uns = handle.create_group("uns")
            uns["cycle"] = uns
        report = inspect_h5ad(self.path)
        self.assertIn("hard_link_cycle_not_followed", [i["code"] for i in report["issues"]])
        report = inspect_h5ad(self.path, max_items=1)
        self.assertEqual(report["status"], "partial")
        self.assertIn("field_listing_truncated", [i["code"] for i in report["issues"]])

    def test_velocity_lookup_is_not_hidden_by_listing_limit(self):
        with h5py.File(self.path, "r+") as handle:
            layers = handle.create_group("layers")
            layers.create_dataset("aaa", data=np.zeros((2, 3)))
            layers.create_dataset("spliced", data=np.zeros((2, 3)))
        report = inspect_h5ad(self.path, max_items=1)
        self.assertTrue(report["velocity_layer_availability"]["spliced"]["listed"])
        self.assertEqual(report["velocity_layer_availability"]["spliced"]["structure"]["shape"], [2, 3])

    def test_invalid_sparse_components_and_axis_mismatch_are_reported(self):
        with h5py.File(self.path, "r+") as handle:
            del handle["X"]
            sparse(handle.create_group("X"), "csr_matrix", [20, 3])
        report = inspect_h5ad(self.path)
        codes = [i["code"] for i in report["issues"]]
        self.assertIn("malformed_sparse_components", codes)
        self.assertIn("matrix_axis_mismatch", codes)

    def test_output_is_new_external_and_original_is_unchanged(self):
        before = self.path.read_bytes()
        report = inspect_h5ad(self.path)
        output = self.root / "reports"
        write_reports(report, output, input_path=self.path)
        self.assertEqual(json.loads((output / "report.json").read_text()), report)
        self.assertEqual((output / "summary.txt").read_text(), human_summary(report))
        with self.assertRaises(InspectionError):
            write_reports(report, output, input_path=self.path)
        with self.assertRaises(InspectionError):
            write_reports(report, self.path, input_path=self.path)
        repo = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(InspectionError, "outside_git"):
            write_reports(report, repo / "should-not-exist", input_path=self.path)
        self.assertFalse((repo / "should-not-exist").exists())
        self.assertEqual(self.path.read_bytes(), before)

    def test_malformed_input_cli_errors_are_redacted(self):
        bad = self.root / "PRIVATE_SYNTHETIC_SECRET.h5ad"
        bad.write_text("Not HDF5; synthetic software fixture")
        result = subprocess.run([CLI, str(bad), "--output-dir", str(self.root / "bad-report")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("PRIVATE_SYNTHETIC", result.stderr)
        self.assertFalse((self.root / "bad-report").exists())
        with h5py.File(bad, "w"):
            pass
        with self.assertRaisesRegex(InspectionError, "obs_var"):
            inspect_h5ad(bad)

    def test_cli_stdout_json_and_external_output(self):
        result = subprocess.run([CLI, str(self.path), "--scan-x"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["X"]["nonzero_count"]["count"], 3)
        self.assertIn("read-only H5AD", result.stderr)
        self.assertNotIn("PRIVATE_SYNTHETIC", result.stdout + result.stderr)
        result = subprocess.run([CLI, str(self.path), "--output-dir", str(self.root / "cli-report")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "cli-report/report.json").is_file())

    def test_empty_git_placeholder_and_output_symlink(self):
        (self.root / ".git").mkdir()
        report = inspect_h5ad(self.path)
        write_reports(report, self.root / "outside-real-repositories", input_path=self.path)
        alias = self.root / "output-alias"
        alias.symlink_to(self.root / "nonexistent", target_is_directory=True)
        with self.assertRaises(InspectionError):
            write_reports(report, alias, input_path=self.path)
        self.assertFalse((self.root / "nonexistent").exists())

    def test_empty_expression_and_explicit_read_only_open(self):
        fixture(self.path, np.zeros((0, 0), dtype=np.float32))
        original_open = h5py.File
        modes = []
        def guarded(path, mode, **kwargs):
            modes.append(mode)
            self.assertEqual(mode, "r")
            return original_open(path, mode, **kwargs)
        with patch.object(h5py, "File", guarded):
            report = inspect_h5ad(self.path, scan_x=True)
        self.assertEqual(modes, ["r"])
        self.assertEqual(report["X"]["nonzero_count"]["count"], 0)
        self.assertIsNone(report["X"]["nonzero_count"]["zero_fraction"])

    def test_changed_input_rejected_before_report_publication(self):
        from axolotl import inspect_h5ad as module
        before = module._stamp(self.path)
        after = (*before[:-1], before[-1] + 1)
        with patch.object(module, "_stamp", side_effect=[before, after]):
            with self.assertRaisesRegex(InspectionError, "input_changed"):
                module.inspect_h5ad(self.path)

    def test_string_missingness_and_high_cardinality_remain_explicit(self):
        with h5py.File(self.path, "r+") as handle:
            strings(handle["obs"], "string_missingness", ["", "NA"])
        column = inspect_h5ad(self.path)["obs"]["columns"]["string_missingness"]
        self.assertEqual(column["missingness"]["count"], 0)
        self.assertEqual(column["empty_strings"], 1)
        fixture(self.path, np.zeros((1030, 1)))
        with h5py.File(self.path, "r+") as handle:
            strings(handle["obs"], "high_cardinality", [f"PRIVATE_SYNTHETIC_VALUE_{i}" for i in range(1030)])
        report = inspect_h5ad(self.path)
        summary = report["obs"]["columns"]["high_cardinality"]["categorical_summary"]
        self.assertEqual(summary["status"], "cardinality_limit_exceeded")
        self.assertIsNone(summary["observed_levels"])
        self.assertNotIn("PRIVATE_SYNTHETIC", json.dumps(report))

    def test_paths_with_spaces(self):
        folder = self.root / "synthetic path with spaces"
        folder.mkdir()
        source = folder / "synthetic input.h5ad"
        fixture(source)
        result = subprocess.run([CLI, str(source), "--output-dir", str(folder / "synthetic report")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((folder / "synthetic report/report.json").is_file())

    def test_index_attribute_cannot_traverse_external_parent_link(self):
        target = self.root / "PRIVATE_SYNTHETIC_TARGET.h5"
        with h5py.File(target, "w") as handle:
            strings(handle, "external_ids", ["PRIVATE_SYNTHETIC_EXTERNAL_ID"] * 2)
        with h5py.File(self.path, "r+") as handle:
            handle["outside"] = h5py.ExternalLink(str(target), "/")
            handle["obs"].attrs["_index"] = "/outside/external_ids"
        report = inspect_h5ad(self.path)
        self.assertEqual(report["obs"]["ordered_identifiers"]["status"], "unavailable")
        self.assertIn("nonlocal_member_path_not_followed", [i["code"] for i in report["issues"]])
        self.assertNotIn("PRIVATE_SYNTHETIC", json.dumps(report))

    def test_unsupported_matrix_group_is_not_reported_as_validated(self):
        with h5py.File(self.path, "r+") as handle:
            del handle["X"]
            handle.create_group("X").attrs["encoding-type"] = "unknown_synthetic_encoding"
        report = inspect_h5ad(self.path)
        self.assertEqual(report["status"], "partial")
        self.assertIn("unsupported_matrix_encoding", [i["code"] for i in report["issues"]])

    def test_feature_fingerprint_preserves_unicode_and_original_order(self):
        features = ["GENE_A", "G\u00c8NE", "GENE_C"]
        fixture(self.path, var_ids=features)
        first = inspect_h5ad(self.path)["var"]["ordered_identifiers"]["sha256"]
        fixture(self.path, var_ids=list(reversed(features)))
        self.assertNotEqual(inspect_h5ad(self.path)["var"]["ordered_identifiers"]["sha256"], first)
        fixture(self.path, var_ids=["GENE_A", "GE\u0300NE", "GENE_C"])
        self.assertNotEqual(inspect_h5ad(self.path)["var"]["ordered_identifiers"]["sha256"], first)

    def test_malformed_raw_is_present_but_unsupported(self):
        with h5py.File(self.path, "r+") as handle:
            handle.create_dataset("raw", data=[1, 2])
        report = inspect_h5ad(self.path)
        self.assertEqual(report["raw"]["status"], "unsupported")
        self.assertIn("unsupported_raw_encoding", [i["code"] for i in report["issues"]])


if __name__ == "__main__":
    unittest.main()
