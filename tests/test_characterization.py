"""Explicitly synthetic fixtures: software validation, never biological evidence."""

import csv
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

from axolotl.characterize_h5ad import (
    InspectionError, characterize_h5ad, human_summary, write_characterization,
)
from test_inspection import frame, strings

CLI = str(Path(sys.executable).parent / "axolotl-characterize-h5ad")
SUBJECTS = ["PRIVATE_SYNTHETIC_SUBJECT_" + x for x in "AABBAC"]
SAMPLES = ["PRIVATE_SYNTHETIC_SAMPLE_" + x for x in ["A0", "A0", "B", "B", "A1", "C"]]
LIBRARIES = [s.replace("SAMPLE", "LIBRARY") for s in SAMPLES]


def categorical(group, key, categories, codes):
    column = group.create_group(key)
    column.attrs.update({"encoding-type": "categorical", "encoding-version": "0.2.0", "ordered": False})
    strings(column, "categories", categories)
    column.create_dataset("codes", data=np.asarray(codes, dtype=np.int8))


def fixture(path):
    """Six wholly synthetic cells; a sparse empty row and explicit stored zero."""
    with h5py.File(path, "w") as f:
        f.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        obs = frame(f.create_group("obs"), [f"PRIVATE_SYNTHETIC_CELL_{i}" for i in range(6)])
        strings(obs, "Subject.ID", SUBJECTS)
        strings(obs, "Sample.ID", SAMPLES)
        strings(obs, "Library.Ident", LIBRARIES)
        categorical(obs, "stage", ["0", "1", "2"], [0, 0, 1, 1, 1, 2])
        categorical(obs, "Disease.Ident", ["Control", "IPF"], [0, 0, 1, 1, 1, 1])
        for key in ["final.ident", "ident", "name.simple"]:
            categorical(obs, key, ["Fib", "Endo"], [0, 0, 0, 1, 1, 1])
        obs.create_dataset("leiden", data=[0, 0, 1, 2, 2, 3])
        var = frame(f.create_group("var"), ["GeneA", "ENSG0001.1", "GeneA", " GeneD"])
        strings(var, "features", ["genea", "ENSG0001", "GeneA", "GeneD"])
        x = f.create_group("X")
        x.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": [6, 4]})
        x.create_dataset("data", data=np.array([0, 1.25, -1, 2, 3, 4, 5, 6], dtype=np.float32))
        x.create_dataset("indices", data=[0, 1, 2, 0, 2, 1, 0, 3])
        x.create_dataset("indptr", data=[0, 3, 3, 5, 6, 7, 8])
        obsm = f.create_group("obsm")
        obsm.create_dataset("z", data=np.arange(18, dtype=float).reshape(6, 3))
        for key in ["X_umap", "umap"]:
            obsm.create_dataset(key, data=np.arange(12, dtype=float).reshape(6, 2))


class CharacterizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "PRIVATE_SYNTHETIC_INPUT.h5ad"
        fixture(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def run_report(self, **kwargs):
        return characterize_h5ad(self.path, cell_type_column="final.ident", chunk_bytes=4096, **kwargs)

    def test_aggregate_counts_cross_tables_and_replication(self):
        report, _ = self.run_report()
        self.assertEqual(report["status"], "complete_within_declared_scope")
        replication = report["replication"]
        self.assertEqual([v["unique_nonmissing_values"] for v in replication["identifier_counts"].values()], [3, 4, 4])
        self.assertEqual(replication["subjects_in_multiple_observed_stages"], 1)
        self.assertTrue(replication["samples_to_subjects"]["complete_single_parent_association"])
        self.assertEqual([row["represented_subjects"] for row in replication["subjects_per_stage"]], [1, 2, 1])
        cells = report["cell_type_by_stage"]
        self.assertEqual(sum(row["cell_count"] for row in cells), 6)
        self.assertEqual([(r["left"]["value"], r["right"]["value"], r["cell_count"]) for r in cells],
                         [("Fib", "0", 2), ("Fib", "1", 1), ("Endo", "1", 2), ("Endo", "2", 1)])
        self.assertEqual(sum(row["cell_count"] for row in report["disease_status_by_stage"]), 6)
        self.assertEqual(set(report["annotations"]), {"stage", "Disease.Ident", "final.ident", "ident", "name.simple", "leiden"})

    def test_read_only_identity_fingerprints_and_reference_discrepancy(self):
        before, stat = self.path.read_bytes(), self.path.stat()
        opened = []
        original = h5py.File
        def read_only(*args, **kwargs):
            opened.append(args[1])
            return original(*args, **kwargs)
        with patch("h5py.File", side_effect=read_only):
            report, _ = self.run_report(reference_artifact_cells=231423, manuscript_cells=231477)
        self.assertEqual(opened, ["r"])
        self.assertEqual(report["input"]["sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(report["input"]["size_bytes"], len(before))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual((self.path.stat().st_mtime_ns, self.path.stat().st_ctime_ns), (stat.st_mtime_ns, stat.st_ctime_ns))
        self.assertEqual(report["reference_context"]["reference_difference"], 54)
        self.assertEqual(report["reference_context"]["actual_input_observations"], 6)
        digest = report["ordered_observations"]
        with h5py.File(self.path, "r+") as f:
            f["obs/_index"][...] = f["obs/_index"][...][::-1]
        changed, _ = self.run_report()
        self.assertNotEqual(digest, changed["ordered_observations"])

    def test_aggregate_outputs_and_ordered_gene_export(self):
        report, genes = self.run_report()
        destination = self.root / "external output"
        write_characterization(report, genes, destination, input_path=self.path)
        text = "".join(p.read_text() for p in destination.iterdir()) + human_summary(report)
        for value in [*SUBJECTS, *SAMPLES, *LIBRARIES, "PRIVATE_SYNTHETIC_CELL_0", self.path.name]:
            self.assertNotIn(value, text)
        with (destination / "gene_inventory.tsv").open(newline="") as stream:
            rows = list(csv.reader(stream, delimiter="\t"))
        self.assertEqual([r[1] for r in rows[1:]], ["GeneA", "ENSG0001.1", "GeneA", " GeneD"])
        self.assertEqual([r[2] for r in rows[1:]], ["genea", "ENSG0001", "GeneA", "GeneD"])

    def test_biological_labels_preserved_exactly_without_pooling(self):
        labels = [SUBJECTS[0], " category / Mixed;Case ", SUBJECTS[2]]
        with h5py.File(self.path, "r+") as f:
            del f["obs/stage"]
            strings(f["obs"], "stage", [labels[0], labels[0], labels[1], labels[1], labels[1], labels[2]])
        report, _ = self.run_report()
        counts = report["annotations"]["stage"]["counts"]
        self.assertEqual([row["label"]["value"] for row in counts], labels)
        self.assertEqual([row["cell_count"] for row in counts], [2, 3, 1])
        self.assertEqual(report["replication"]["subjects_in_multiple_observed_stages"], 1)

    def test_missing_ids_and_inconsistent_associations(self):
        with h5py.File(self.path, "r+") as f:
            del f["obs/Subject.ID"]
            categorical(f["obs"], "Subject.ID", sorted(set(SUBJECTS)), [0, 1, 1, -1, 0, 2])
        report, _ = self.run_report()
        rep = report["replication"]
        self.assertEqual(rep["identifier_counts"]["subjects"]["encoded_missing_rows"], 1)
        self.assertEqual(rep["samples_to_subjects"]["children_with_multiple_parents"], 1)
        self.assertFalse(rep["samples_to_subjects"]["complete_single_parent_association"])
        self.assertEqual(rep["samples_to_subjects"]["rows_with_known_child_missing_parent"], 1)
        self.assertEqual(sum(r["cells_missing_subject"] for r in rep["subjects_per_stage"]), 1)

    def test_encoded_missing_and_empty_literal_annotations(self):
        with h5py.File(self.path, "r+") as f:
            del f["obs/final.ident"]
            categorical(f["obs"], "final.ident", ["", "NA"], [0, 1, -1, 1, 1, 0])
        report, _ = self.run_report()
        column = report["annotations"]["final.ident"]
        self.assertEqual((column["missing_rows"], column["literal_empty_rows"]), (1, 2))
        self.assertIn("NA", json.dumps(column))
        self.assertEqual(sum(r["cell_count"] for r in report["cell_type_by_stage"]), 6)

    def test_numerical_csr_descriptors_against_dense_reference(self):
        report, _ = self.run_report()
        x = report["numerical"]["X"]
        self.assertEqual(x["finite_stored_value_range"], [-1, 6])
        self.assertEqual(x["stored_value_counts"]["zero"], 1)
        self.assertEqual(x["stored_value_counts"]["negative"], 1)
        self.assertFalse(x["integer_like"]["all_finite_stored_values_exact_integer"])
        expected = np.array([.25, 0, 5, 4, 5, 6])
        self.assertEqual(x["per_cell_sums"]["quantiles"], np.quantile(expected, [0, .25, .5, .75, 1]).tolist())
        self.assertEqual(x["per_cell_sums"]["mean"], float(expected.mean()))
        np.testing.assert_allclose(report["numerical"]["z"]["population_variance_per_dimension"],
                                   np.var(np.arange(18).reshape(6, 3), axis=0))
        self.assertTrue(report["numerical"]["umap_comparison"]["dtype_and_bytes_equal"])

    def test_nonfinite_values_are_counted_not_replaced(self):
        with h5py.File(self.path, "r+") as f:
            f["X/data"][0:3] = [np.nan, np.inf, -np.inf]
            f["obsm/z"][0, 0] = np.nan
            f["obsm/z"][1, 1] = np.inf
        report, _ = self.run_report()
        x = report["numerical"]["X"]
        self.assertEqual([x["stored_value_counts"][k] for k in ["nan", "positive_infinity", "negative_infinity"]], [1, 1, 1])
        self.assertEqual(x["per_cell_sums"]["nonfinite_cells"], 1)
        self.assertEqual(report["numerical"]["z"]["nonfinite_elements"], 2)
        json.dumps(report, allow_nan=False)

    def test_invalid_csr_components_do_not_produce_row_sums(self):
        for key, values in [("indices", [0, -1, 4, 0, 2, 1, 0, 3]),
                            ("indptr", [0, 3, 2, 5, 6, 7, 8]),
                            ("indptr", [1, 3, 3, 5, 6, 7, 8]),
                            ("indptr", [0, 3])]:
            with self.subTest(key=key, values=values):
                fixture(self.path)
                with h5py.File(self.path, "r+") as f:
                    del f["X/" + key]
                    f["X"].create_dataset(key, data=values)
                report, _ = self.run_report()
                self.assertEqual(report["numerical"]["X"]["status"], "invalid_csr")
                self.assertEqual(report["numerical"]["X"]["per_cell_sums"]["status"], "unavailable_invalid_csr")

    def test_oversized_row_and_duplicate_indices_stream_with_bounded_reads(self):
        with h5py.File(self.path, "r+") as f:
            for key in ["data", "indices", "indptr"]:
                del f["X/" + key]
            f["X"].create_dataset("data", data=np.ones(2000))
            f["X"].create_dataset("indices", data=np.zeros(2000, dtype=int))
            f["X"].create_dataset("indptr", data=[0, 2000, 2000, 2000, 2000, 2000, 2000])
        original = h5py.Dataset.__getitem__
        reads = []
        def bounded(ds, selection):
            if ds.name.startswith("/X/"):
                self.assertIsInstance(selection, slice)
                result = original(ds, selection)
                self.assertLessEqual(result.nbytes, 4096)
                reads.append(result.nbytes)
                return result
            return original(ds, selection)
        with patch.object(h5py.Dataset, "__getitem__", bounded):
            report, _ = self.run_report()
        self.assertGreater(len(reads), 4)
        self.assertEqual(report["numerical"]["X"]["per_cell_sums"]["quantiles"], [0, 0, 0, 0, 2000])
        self.assertEqual(report["numerical"]["X"]["per_cell_sums"]["mean"], 2000 / 6)

    def test_genes_exact_order_duplicates_and_format_diagnostics(self):
        report, genes = self.run_report()
        g = report["gene_inventory"]
        self.assertFalse(g["feature_identifiers_unique"])
        self.assertFalse(g["all_positions_exactly_equal"])
        self.assertEqual(g["correspondence_counts"], {"case_only": 1, "version_suffix_only": 1, "exact_matches": 1, "whitespace_only": 1})
        self.assertEqual([r[0] for r in genes], list(range(4)))

    def test_missing_features_does_not_fabricate_inventory(self):
        with h5py.File(self.path, "r+") as f:
            del f["var/features"]
        report, genes = self.run_report()
        self.assertIsNone(genes)
        self.assertEqual(report["status"], "partial")
        destination = self.root / "missing features output"
        write_characterization(report, genes, destination, input_path=self.path)
        self.assertFalse((destination / "gene_inventory.tsv").exists())

    def test_categorical_features_preserve_missing_and_empty(self):
        with h5py.File(self.path, "r+") as f:
            del f["var/features"]
            categorical(f["var"], "features", ["GeneA", ""], [0, 1, -1, 0])
        report, genes = self.run_report()
        self.assertEqual(genes[1][2:], ("", False))
        self.assertEqual(genes[2][2:], ("", True))
        self.assertEqual(report["gene_inventory"]["correspondence_counts"]["missing_features"], 1)

    def test_umap_exact_coordinates_signed_zero_and_nonfinite(self):
        with h5py.File(self.path, "r+") as f:
            f["obsm/umap"][0, 0] = -0.0
            f["obsm/umap"][1, 0] = np.nan
            f["obsm/X_umap"][1, 0] = np.nan
        report, _ = self.run_report()
        u = report["numerical"]["umap_comparison"]
        self.assertTrue(u["numerically_equal"])
        self.assertFalse(u["dtype_and_bytes_equal"])
        with h5py.File(self.path, "r+") as f:
            f["obsm/umap"][2, 0] += 1
        report, _ = self.run_report()
        self.assertEqual(report["numerical"]["umap_comparison"]["unequal_elements"], 1)

    def test_missing_optional_annotations_and_latent_misalignment(self):
        with h5py.File(self.path, "r+") as f:
            del f["obs/ident"]
            del f["obs/Disease.Ident"]
            del f["obsm/z"]
            f["obsm"].create_dataset("z", data=np.ones((5, 3)))
        report, _ = self.run_report()
        self.assertEqual(report["numerical"]["z"]["status"], "unavailable")
        self.assertEqual(report["disease_status_by_stage"]["status"], "unavailable")
        self.assertEqual(report["status"], "partial")

    def test_external_and_soft_links_never_followed(self):
        for link in [h5py.ExternalLink("DO_NOT_OPEN.h5ad", "/payload"), h5py.SoftLink("/obs/Subject.ID")]:
            with h5py.File(self.path, "r+") as f:
                del f["var/features"]
                f["var/features"] = link
            report, genes = self.run_report()
            self.assertIsNone(genes)
            self.assertIn("link_not_followed", [issue["code"] for issue in report["issues"]])

    def test_required_roles_and_malformed_columns_fail_explicitly(self):
        with self.assertRaises(TypeError):
            characterize_h5ad(self.path)
        with self.assertRaises(InspectionError):
            characterize_h5ad(self.path, cell_type_column="not_approved")
        with self.assertRaises(InspectionError):
            self.run_report(subject_column="stage")
        with h5py.File(self.path, "r+") as f:
            f["obs/stage/codes"][0] = 100
        with self.assertRaisesRegex(InspectionError, "invalid_categorical_codes"):
            self.run_report()

    def test_missing_required_identifiers_are_not_inferred(self):
        with h5py.File(self.path, "r+") as f:
            del f["obs/Subject.ID"]
        with self.assertRaisesRegex(InspectionError, "unavailable_or_misaligned_column"):
            self.run_report()

    def test_virtual_latent_payload_is_not_read(self):
        with h5py.File(self.path, "r+") as f:
            del f["obsm/z"]
            layout = h5py.VirtualLayout(shape=(6, 3), dtype=float)
            layout[:] = h5py.VirtualSource("DO_NOT_OPEN.h5ad", "payload", shape=(6, 3))
            f["obsm"].create_virtual_dataset("z", layout)
        original = h5py.Dataset.__getitem__
        def reject_virtual(ds, selection):
            if ds.is_virtual:
                raise AssertionError("Virtual payload read")
            return original(ds, selection)
        with patch.object(h5py.Dataset, "__getitem__", reject_virtual):
            report, _ = self.run_report()
        self.assertEqual(report["numerical"]["z"]["status"], "unavailable")

    def test_latent_streaming_variance_matches_reference_across_blocks(self):
        from axolotl.characterize_h5ad import _latent
        from axolotl.inspect_h5ad import _Inspector
        values = np.arange(1800, dtype=float).reshape(600, 3)
        with h5py.File(self.path, "r+") as f:
            del f["obsm/z"]
            f["obsm"].create_dataset("z", data=values)
        with h5py.File(self.path, "r") as f:
            reader = _Inspector(f, chunk_bytes=4096, max_items=256, max_depth=5)
            result = _latent(reader, f["obsm/z"], 600)
        np.testing.assert_array_equal(result["population_variance_per_dimension"], np.var(values, axis=0))

    def test_dense_x_is_explicitly_unsupported_without_payload_read(self):
        with h5py.File(self.path, "r+") as f:
            del f["X"]
            f.create_dataset("X", data=np.ones((6, 4)))
        original = h5py.Dataset.__getitem__
        def reject_dense(ds, selection):
            if ds.name == "/X":
                raise AssertionError("Unsupported dense X payload read")
            return original(ds, selection)
        with patch.object(h5py.Dataset, "__getitem__", reject_dense):
            report, _ = self.run_report()
        self.assertEqual(report["numerical"]["X"]["status"], "unsupported_representation")
        self.assertEqual(report["status"], "partial")

    def test_output_isolation_and_no_overwrite(self):
        report, genes = self.run_report()
        output = self.root / "new output"
        write_characterization(report, genes, output, input_path=self.path)
        with self.assertRaises(InspectionError):
            write_characterization(report, genes, output, input_path=self.path)
        with self.assertRaises(InspectionError):
            write_characterization(report, genes, self.path, input_path=self.path)
        checkout = self.root / "checkout"
        (checkout / ".git").mkdir(parents=True)
        (checkout / ".git/HEAD").write_text("ref: refs/heads/main\n")
        with self.assertRaises(InspectionError):
            write_characterization(report, genes, checkout / "report", input_path=self.path)
        self.assertFalse((checkout / "report").exists())

    def test_cli_requires_mapping_reports_errors_and_handles_spaces(self):
        result = subprocess.run([CLI, str(self.path), "--output-dir", str(self.root / "result")], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--cell-type-column", result.stderr)
        result = subprocess.run([CLI, str(self.path), "--cell-type-column", "final.ident", "--output-dir", str(self.root / "output with spaces")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("PRIVATE_SYNTHETIC", result.stdout + result.stderr)
        self.path.write_text("not HDF5")
        result = subprocess.run([CLI, str(self.path), "--cell-type-column", "final.ident", "--output-dir", str(self.root / "failed")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("file signature not found", result.stderr)
        self.assertFalse((self.root / "failed").exists())


if __name__ == "__main__":
    unittest.main()
