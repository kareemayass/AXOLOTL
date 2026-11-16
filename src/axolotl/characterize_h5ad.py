"""Read-only nominal biological aggregates and numerical H5AD characterization.

Reports contain biological category aggregates and a separate gene inventory,
without individual subject/sample/library/cell records.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from dataclasses import dataclass
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import sys

from .inspect_h5ad import InspectionError, _Inspector, _output_path, _sha256, _stamp


ANNOTATIONS = ("stage", "Disease.Ident", "final.ident", "ident", "name.simple", "leiden")


@dataclass
class _Column:
    codes: object
    levels: list
    missing: int
    empty: int


def _scalar(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    if hasattr(value, "item"):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isfinite(value):
            return value
    raise InspectionError("unsupported_annotation_scalar")


def _values(reader, obj, rows):
    """Yield scalar lists from safe aligned array/categorical/nullable storage."""
    h5py, np = reader.h5py, reader.np
    kind = reader.encoding(obj)["type"] if obj is not None else None
    data, categories, mask = obj, None, None
    if isinstance(obj, h5py.Group):
        if kind == "categorical":
            data = reader.child(obj, "codes", "column/codes")
            cats = reader.child(obj, "categories", "column/categories")
            if (not isinstance(cats, h5py.Dataset) or cats.ndim != 1 or not reader.readable(cats)):
                raise InspectionError("unavailable_category_storage")
            categories = [_scalar(value) for block in reader.vector(cats) for value in block]
        elif kind in {"nullable-integer", "nullable-boolean", "nullable-string-array"}:
            data = reader.child(obj, "values", "column/values")
            mask = reader.child(obj, "mask", "column/mask")
            if not isinstance(mask, h5py.Dataset) or mask.dtype.kind != "b":
                raise InspectionError("invalid_nullable_mask")
        else:
            raise InspectionError("unsupported_annotation_encoding")
    if (not isinstance(data, h5py.Dataset) or data.shape != (rows,) or not reader.readable(data)
            or (h5py.check_string_dtype(data.dtype) is None and data.dtype.kind not in "biuf")):
        raise InspectionError("unavailable_or_misaligned_column")
    if mask is not None and (mask.shape != data.shape or not reader.readable(mask)):
        raise InspectionError("unavailable_or_misaligned_mask")
    if categories is not None and data.dtype.kind not in "iu":
        raise InspectionError("invalid_categorical_codes")
    offset = 0
    for block in reader.vector(data):
        absent = mask[offset:offset + len(block)] if mask is not None else np.zeros(len(block), dtype=bool)
        result = []
        for index, value in enumerate(block):
            if absent[index]:
                result.append(None)
            elif categories is not None:
                code = int(value)
                if code < -1 or code >= len(categories):
                    raise InspectionError("invalid_categorical_codes")
                result.append(None if code == -1 else categories[code])
            else:
                result.append(_scalar(value))
        yield result
        offset += len(block)


def _factor(reader, obj, rows) -> _Column:
    """Factorize original values for compact, exact grouping without modifying labels."""
    np = reader.np
    codes = np.full(rows, -1, dtype=np.int32)
    levels, lookup, missing, empty, offset = [], {}, 0, 0, 0
    for block in _values(reader, obj, rows):
        for value in block:
            if value is None:
                missing += 1
            else:
                empty += int(value == "")
                key = (type(value), value)
                if key not in lookup:
                    lookup[key] = len(levels)
                    levels.append(value)
                codes[offset] = lookup[key]
            offset += 1
    return _Column(codes, levels, missing, empty)


def _label(column, code):
    if code < 0:
        return {"kind": "encoded_missing"}
    value = column.levels[int(code)]
    return {"kind": "observed_label", "value": value, "type": type(value).__name__}


def _cross(left, right, *, subjects=None):
    cells, represented, missing = Counter(), defaultdict(set), Counter()
    for index, (a, b) in enumerate(zip(left.codes, right.codes)):
        key = (int(a), int(b))
        cells[key] += 1
        if subjects is not None:
            code = int(subjects.codes[index])
            if code < 0:
                missing[key] += 1
            else:
                represented[key].add(code)
    result = []
    for (a, b), count in cells.items():
        row = {"left": _label(left, a), "right": _label(right, b), "cell_count": count}
        if subjects is not None:
            row.update({"represented_subjects": len(represented[a, b]),
                        "cells_missing_subject": missing[a, b]})
        result.append(row)
    return result


def _association(child, parent):
    links = {number: set() for number in range(len(child.levels))}
    missing_parent = 0
    for a, b in zip(child.codes, parent.codes):
        if a >= 0:
            if b < 0:
                missing_parent += 1
            else:
                links[int(a)].add(int(b))
    sizes = Counter(len(values) for values in links.values())
    return {"unique_children": len(links), "children_without_known_parent": sizes[0],
            "children_with_one_parent": sizes[1],
            "children_with_multiple_parents": sum(count for n, count in sizes.items() if n > 1),
            "rows_with_known_child_missing_parent": missing_parent,
            "rows_missing_child": child.missing,
            "complete_single_parent_association": (sizes[1] == len(links) and missing_parent == 0 and child.missing == 0) if links else None}


def _replication(subject, sample, library, stage, cell_type):
    memberships = {number: set() for number in range(len(subject.levels))}
    for a, b in zip(subject.codes, stage.codes):
        if a >= 0 and b >= 0:
            memberships[int(a)].add(int(b))
    histogram = Counter(len(stages) for stages in memberships.values())
    # Reuse pair aggregation with a single reporting category for stage marginals.
    single = _Column(stage.codes * 0, ["all_observations"], 0, 0)
    return {"identifier_counts": {role: {"unique_nonmissing_values": len(col.levels),
                                         "encoded_missing_rows": col.missing, "literal_empty_string_rows": col.empty}
                                  for role, col in [("subjects", subject), ("samples", sample), ("libraries", library)]},
            "samples_to_subjects": _association(sample, subject),
            "libraries_to_subjects": _association(library, subject),
            "libraries_to_samples": _association(library, sample),
            "subjects_per_stage": _cross(stage, single, subjects=subject),
            "subjects_per_cell_type_stage": _cross(cell_type, stage, subjects=subject),
            "subjects_in_multiple_observed_stages": sum(count for n, count in histogram.items() if n > 1),
            "subject_stage_count_distribution": [{"number_of_stages": n, "subject_count": count}
                                                   for n, count in sorted(histogram.items())],
            "missingness_rule": "Only encoded masks, categorical -1 and NaN are missing; empty strings remain literal values and are flagged.",
            "interpretation": "Counts use explicitly declared column roles, not independently verified biological entities."}


def _finite_number(value):
    return float(value) if math.isfinite(float(value)) else None


def _distribution(values, np):
    finite = values[np.isfinite(values)]
    return {"total_cells": int(len(values)), "finite_cells": int(len(finite)),
            "nonfinite_cells": int(len(values) - len(finite)),
            "quantile_probabilities": [0, .25, .5, .75, 1], "quantile_method": "linear",
            "quantiles": [_finite_number(v) for v in np.quantile(finite, [0, .25, .5, .75, 1], method="linear")] if len(finite) else None,
            "mean": _finite_number(np.mean(finite)) if len(finite) else None,
            "population_std": _finite_number(np.std(finite, ddof=0)) if len(finite) else None,
            "scope": "Finite per-cell float64 sums of stored CSR entries, including implicit-zero rows; nonfinite sums counted separately."}


def _expression(reader, x, rows, columns):
    np, h5py = reader.np, reader.h5py
    if not isinstance(x, h5py.Group) or reader.encoding(x)["type"] != "csr_matrix":
        reader.issue("csr_expression_required", "X")
        return {"status": "unsupported_representation"}
    shape = reader.attr(x, "shape")
    if (shape is None or np.ndim(shape) != 1 or any(not isinstance(v, (int, np.integer)) for v in shape)
            or list(shape) != [rows, columns]):
        reader.issue("matrix_axis_mismatch", "X")
        return {"status": "misaligned"}
    arrays = [reader.child(x, name, "X/" + name) for name in ["data", "indices", "indptr"]]
    if any(not isinstance(ds, h5py.Dataset) or ds.ndim != 1 or not reader.readable(ds) for ds in arrays):
        reader.issue("csr_components_unavailable", "X")
        return {"status": "unavailable"}
    data, indices, indptr = arrays
    if data.dtype.kind not in "fiu" or indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu":
        reader.issue("csr_component_dtype_invalid", "X")
        return {"status": "invalid_component_dtype"}
    count = data.shape[0]
    pointer_length_ok = indptr.shape == (rows + 1,)
    ptr = np.empty(rows + 1, dtype=np.int64) if pointer_length_ok else None
    negative_ptr, decreases, offset, previous = 0, 0, 0, None
    if ptr is not None:
        for block in reader.vector(indptr):
            negative_ptr += int(np.count_nonzero((block < 0) | (block > count)))
            decreases += int(np.count_nonzero(block[1:] < block[:-1]))
            if previous is not None:
                decreases += int(block[0] < previous)
            ptr[offset:offset + len(block)] = block
            previous, offset = block[-1], offset + len(block)
    out_of_bounds = sum(int(np.count_nonzero((block < 0) | (block >= columns))) for block in reader.vector(indices))
    endpoints_ok = bool(ptr is not None and ptr[0] == 0 and ptr[-1] == count)
    valid = bool(pointer_length_ok and data.shape == indices.shape and endpoints_ok
                 and not negative_ptr and not decreases and not out_of_bounds)
    stats = Counter({name: 0 for name in ["finite", "nan", "positive_infinity", "negative_infinity",
                                         "positive", "negative", "zero", "exact_integer_valued_finite"]})
    low, high = None, None
    for block in reader.vector(data):
        finite = np.isfinite(block)
        stats["finite"] += int(np.count_nonzero(finite))
        stats["nan"] += int(np.count_nonzero(np.isnan(block)))
        stats["positive_infinity"] += int(np.count_nonzero(np.isposinf(block)))
        stats["negative_infinity"] += int(np.count_nonzero(np.isneginf(block)))
        stats["positive"] += int(np.count_nonzero(block > 0))
        stats["negative"] += int(np.count_nonzero(block < 0))
        stats["zero"] += int(np.count_nonzero(block == 0))
        values = block[finite]
        stats["exact_integer_valued_finite"] += int(np.count_nonzero(values == np.rint(values)))
        if len(values):
            low = float(np.min(values)) if low is None else min(low, float(np.min(values)))
            high = float(np.max(values)) if high is None else max(high, float(np.max(values)))
    result = {"status": "complete" if valid else "invalid_csr", "shape": [rows, columns], "dtype": str(data.dtype),
              "stored_entries": count, "stored_value_counts": dict(stats),
              "finite_stored_value_range": [low, high],
              "integer_like": {"criterion": "finite value equals rint(value), exactly; no tolerance and no rounding applied to inputs",
                               "all_finite_stored_values_exact_integer": stats["exact_integer_valued_finite"] == stats["finite"] if stats["finite"] else None},
              "csr_checks": {"pointer_length_correct": pointer_length_ok, "component_lengths_equal": data.shape == indices.shape,
                             "pointer_endpoints_correct": endpoints_ok, "invalid_pointers": negative_ptr,
                             "pointer_decreases": decreases, "indices_out_of_bounds": out_of_bounds,
                             "sortedness_and_duplicate_canonicality": "not inferred; duplicate indices are legal CSR"},
              "preprocessing": "not inferred from numerical values"}
    if not valid:
        reader.issue("invalid_csr", "X")
        result["per_cell_sums"] = {"status": "unavailable_invalid_csr"}
        return result
    sums = np.zeros(rows, dtype=np.float64)
    capacity = max(1, reader.chunk_bytes // max(8, data.dtype.itemsize))
    row = 0
    while row < rows:
        start = int(ptr[row])
        end_row = min(rows, max(row + 1, int(np.searchsorted(ptr, start + capacity, side="right") - 1)))
        end = int(ptr[end_row])
        if end - start > capacity:
            # A single unusually long row is also streamed, never densified.
            for begin in range(start, end, capacity):
                sums[row] += np.sum(data[begin:min(end, begin + capacity)], dtype=np.float64)
        elif end > start:
            block = np.asarray(data[start:end], dtype=np.float64)
            nonempty = np.flatnonzero(ptr[row + 1:end_row + 1] > ptr[row:end_row])
            starts = ptr[row:end_row][nonempty] - start
            sums[row + nonempty] = np.add.reduceat(block, starts)
        row = end_row
    result["per_cell_sums"] = _distribution(sums, np)
    return result


def _latent(reader, ds, rows):
    np, h5py = reader.np, reader.h5py
    if not isinstance(ds, h5py.Dataset) or ds.ndim != 2 or ds.shape[0] != rows or ds.dtype.kind not in "fiu" or not reader.readable(ds):
        reader.issue("latent_array_unavailable_or_misaligned", "obsm/z")
        return {"status": "unavailable"}
    dimensions = ds.shape[1]
    count, mean, m2 = np.zeros(dimensions, dtype=np.int64), np.zeros(dimensions), np.zeros(dimensions)
    step = max(1, reader.chunk_bytes // max(1, dimensions * max(8, ds.dtype.itemsize)))
    if dimensions * max(8, ds.dtype.itemsize) > reader.chunk_bytes:
        reader.issue("latent_row_exceeds_budget", "obsm/z")
        return {"status": "unavailable"}
    for start in range(0, rows, step):
        block = np.asarray(ds[start:start + step], dtype=np.float64)
        for dim in range(dimensions):
            values = block[:, dim][np.isfinite(block[:, dim])]
            n = len(values)
            if not n:
                continue
            local_mean = np.mean(values)
            local_m2 = np.sum((values - local_mean) ** 2)
            total = count[dim] + n
            delta = local_mean - mean[dim]
            m2[dim] += local_m2 + delta ** 2 * count[dim] * n / total
            mean[dim] += delta * n / total
            count[dim] = total
    variance = [_finite_number(m2[i] / count[i]) if count[i] else None for i in range(dimensions)]
    if any(count[i] and variance[i] is None for i in range(dimensions)):
        reader.issue("nonfinite_latent_moment", "obsm/z")
    return {"status": "complete", "shape": list(ds.shape), "dtype": str(ds.dtype),
            "finite_per_dimension": [int(v) for v in count],
            "nonfinite_elements": int(rows * dimensions - np.sum(count)),
            "population_variance_per_dimension": variance,
            "variance_scope": "finite values per coordinate; ddof=0; streaming Chan moments; no coordinate replacement",
            "nonfinite_variance_dimensions": sum(v is None for v in variance),
            "semantics": "Stored obsm/z only; mathematical meaning unverified and no new representation selected."}


def _umap(reader, first, second, rows):
    np, h5py = reader.np, reader.h5py
    if not all(isinstance(ds, h5py.Dataset) and ds.ndim == 2 and ds.dtype.kind in "fiu" and reader.readable(ds) for ds in [first, second]):
        reader.issue("umap_comparison_unavailable", "obsm")
        return {"status": "unavailable"}
    result = {"shapes": [list(first.shape), list(second.shape)], "dtypes": [str(first.dtype), str(second.dtype)]}
    if first.shape != second.shape or first.shape[0] != rows:
        result.update({"status": "shape_mismatch", "numerically_equal": False})
        reader.issue("umap_shape_mismatch", "obsm")
        return result
    width = first.shape[1]
    if width * max(first.dtype.itemsize, second.dtype.itemsize) * 2 > reader.chunk_bytes:
        reader.issue("umap_row_exceeds_budget", "obsm")
        return {"status": "unavailable"}
    step = max(1, reader.chunk_bytes // max(1, width * max(first.dtype.itemsize, second.dtype.itemsize) * 2))
    unequal, finite_a, finite_b = 0, 0, 0
    bytewise = first.dtype == second.dtype
    for start in range(0, rows, step):
        a, b = first[start:start + step], second[start:start + step]
        equal = (a == b) | (np.isnan(a) & np.isnan(b))
        unequal += int(np.count_nonzero(~equal))
        finite_a += int(np.count_nonzero(np.isfinite(a)))
        finite_b += int(np.count_nonzero(np.isfinite(b)))
        bytewise &= a.tobytes() == b.tobytes()
    result.update({"status": "complete", "numerically_equal": unequal == 0, "unequal_elements": unequal,
                   "equality_definition": "exact equality with paired NaNs treated equal; no alignment or tolerance",
                   "dtype_and_bytes_equal": bool(bytewise), "finite_elements": [finite_a, finite_b]})
    return result


def _gene_inventory(reader, var, index, rows):
    features = reader.child(var, "features", "var/features")
    if features is None:
        reader.issue("features_column_missing", "var/features")
        return {"status": "unavailable_missing_features"}, None
    identifiers = [v for block in _values(reader, index, rows) for v in block]
    values = [v for block in _values(reader, features, rows) for v in block]
    if any(not isinstance(v, str) for v in identifiers) or any(v is not None and not isinstance(v, str) for v in values):
        raise InspectionError("gene_inventory_requires_string_identifiers")
    present = [v for v in values if v is not None]
    differences = Counter()
    for a, b in zip(identifiers, values):
        if b is None:
            differences["missing_features"] += 1
        elif a == b:
            differences["exact_matches"] += 1
        elif a.casefold() == b.casefold():
            differences["case_only"] += 1
        elif a.strip() == b.strip():
            differences["whitespace_only"] += 1
        elif re.sub(r"\.\d+$", "", a) == re.sub(r"\.\d+$", "", b):
            differences["version_suffix_only"] += 1
        else:
            differences["other"] += 1
    inventory = [(i, a, b if b is not None else "", b is None) for i, (a, b) in enumerate(zip(identifiers, values))]
    return {"status": "complete", "rows": rows, "unique_feature_identifiers": len(set(identifiers)),
            "unique_nonmissing_features_values": len(set(present)),
            "feature_identifiers_unique": len(set(identifiers)) == rows,
            "nonmissing_features_values_unique": len(set(present)) == len(present),
            "all_positions_exactly_equal": differences["exact_matches"] == rows,
            "correspondence_counts": dict(differences),
            "format_diagnostics": "Comparison only; no remapping, deduplication, case conversion, whitespace removal, Unicode normalization or reordering applied to export.",
            "file": "gene_inventory.tsv"}, inventory


def characterize_h5ad(input_path: str | Path, *, cell_type_column: str,
                       subject_column: str = "Subject.ID", sample_column: str = "Sample.ID",
                       library_column: str = "Library.Ident", chunk_bytes: int = 4 * 1024 * 1024,
                       reference_artifact_cells: int | None = None,
                       manuscript_cells: int | None = None) -> tuple[dict, list | None]:
    """Return aggregate report and separate ordered gene rows, without individual records.

    Cell type is an explicit researcher mapping among the six approved fields.
    Numeric blocks are bounded; exact categorical/replication and quantile checks
    retain O(observations + identifier cardinality) metadata, not a dense X.
    """
    import h5py

    if cell_type_column not in ANNOTATIONS or not 4096 <= chunk_bytes <= 64 * 1024 * 1024:
        raise InspectionError("invalid_mapping_or_read_budget")
    id_fields = [subject_column, sample_column, library_column]
    if len(set(id_fields)) != 3 or any(name in ANNOTATIONS for name in id_fields):
        raise InspectionError("identifier_roles_must_be_distinct_from_biological_fields")
    if any(value is not None and (not isinstance(value, int) or value < 0) for value in [reference_artifact_cells, manuscript_cells]):
        raise InspectionError("invalid_reference_cell_count")
    path = Path(input_path).expanduser().resolve(strict=True)
    before, digest = _stamp(path), _sha256(path)
    with h5py.File(path, "r", rdcc_nbytes=chunk_bytes) as handle:
        reader = _Inspector(handle, chunk_bytes=chunk_bytes, max_items=256, max_depth=5)
        obs, var = reader.child(handle, "obs", "obs"), reader.child(handle, "var", "var")
        if not isinstance(obs, h5py.Group) or not isinstance(var, h5py.Group):
            raise InspectionError("obs_var_groups_required")
        def index_of(group, location):
            key = reader.attr(group, "_index") or "_index"
            ds = reader.child(group, key, location)
            if not isinstance(ds, h5py.Dataset) or ds.ndim != 1:
                raise InspectionError("dataframe_index_required")
            return ds
        obs_index, var_index = index_of(obs, "obs/index"), index_of(var, "var/index")
        rows, columns = obs_index.shape[0], var_index.shape[0]
        ids = [_factor(reader, reader.child(obs, field, "obs/identifier"), rows)
               for field in id_fields]
        annotations = {}
        for field in ANNOTATIONS:
            obj = reader.child(obs, field, "obs/annotation")
            if obj is None:
                reader.issue("approved_annotation_missing", "obs/" + field)
                continue
            annotations[field] = _factor(reader, obj, rows)
        if "stage" not in annotations or cell_type_column not in annotations:
            raise InspectionError("declared_stage_or_cell_type_unavailable")
        stage, cell_type = annotations["stage"], annotations[cell_type_column]
        counts = {}
        for field, col in annotations.items():
            histogram = Counter(int(code) for code in col.codes)
            counts[field] = {"missing_rows": col.missing, "literal_empty_rows": col.empty,
                             "counts": [{"label": _label(col, code), "cell_count": count}
                                        for code, count in histogram.items()]}
        genes, inventory = _gene_inventory(reader, var, var_index, columns)
        obsm = reader.child(handle, "obsm", "obsm")
        def embedding(name):
            return reader.child(obsm, name, "obsm/" + name) if isinstance(obsm, h5py.Group) else None
        numerical = {"X": _expression(reader, reader.child(handle, "X", "X"), rows, columns),
                     "z": _latent(reader, embedding("z"), rows),
                     "umap_comparison": _umap(reader, embedding("X_umap"), embedding("umap"), rows)}
        context = {"source": "researcher-supplied reference counts, not independently verified manuscript methods",
                   "reference_artifact_observations": reference_artifact_cells, "manuscript_reported_observations": manuscript_cells,
                   "reference_difference": manuscript_cells - reference_artifact_cells if manuscript_cells is not None and reference_artifact_cells is not None else None,
                   "actual_input_observations": rows, "explanation": "unresolved; no cause inferred"}
        report = {"report_schema_version": 1, "operation": "read_only_biological_characterization",
                  "created_utc": datetime.now(timezone.utc).isoformat(),
                  "input": {"sha256": digest, "size_bytes": before[2]},
                  "hdf5": {"access_mode": "r", "encoding": reader.encoding(handle)},
                  "n_observations": rows, "n_variables": columns,
                  "ordered_observations": reader.identifiers(obs_index, "obs/index"),
                  "ordered_features": reader.identifiers(var_index, "var/index", features=True),
                  "declared_roles": {"stage": "stage", "disease_status_table": "Disease.Ident", "cell_type": cell_type_column,
                                     "subject": subject_column, "sample": sample_column, "library": library_column,
                                     "semantics": "explicit roles/nominal labels, not independently verified biological definitions"},
                  "annotations": counts, "cell_type_by_stage": _cross(cell_type, stage),
                  "disease_status_by_stage": _cross(annotations["Disease.Ident"], stage) if "Disease.Ident" in annotations else {"status": "unavailable"},
                  "replication": _replication(*ids, stage, cell_type), "gene_inventory": genes,
                  "numerical": numerical, "reference_context": context,
                  "scope": {"chunk_bytes": chunk_bytes,
                            "memory": "Bounded numeric reads plus O(observations/identifier cardinality) metadata and cell-sum vectors",
                            "preprocessing": "not inferred", "scientific_method_selection": "none"},
                  "software": {"python": platform.python_version(), "platform": platform.system(), "architecture": platform.machine(),
                               "h5py": h5py.__version__, "HDF5": h5py.version.hdf5_version, "numpy": reader.np.__version__,
                               "axolotl_research": importlib.metadata.version("axolotl-research"),
                               "characterizer_source_sha256": _sha256(Path(__file__)),
                               "inspector_source_sha256": _sha256(Path(sys.modules[_Inspector.__module__].__file__)),
                               "reviewed_unagi_commit": "ebea44a519adf24c8c243cbb6487373f1cb4d60d", "unagi_execution": "none"},
                  "issues": reader.issues}
        report["status"] = "partial" if reader.issues else "complete_within_declared_scope"
    if _stamp(path) != before:
        raise InspectionError("input_changed_during_characterization")
    return report, inventory


def human_summary(report: dict) -> str:
    counts = report["replication"]["identifier_counts"]
    context = report["reference_context"]
    return "\n".join(["AXOLOTL read-only biological characterization", "Status: " + report["status"],
                       f"Observations: {report['n_observations']}; variables: {report['n_variables']}",
                       "Unique nonmissing declared identifiers: " + ", ".join(f"{role}={value['unique_nonmissing_values']}" for role, value in counts.items()),
                       "Cell-type mapping is explicit; annotation meanings remain unverified.",
                       f"Subjects represented in multiple observed stages: {report['replication']['subjects_in_multiple_observed_stages']}",
                       "Gene inventory: " + report["gene_inventory"]["status"],
                       "CSR checks: " + report["numerical"]["X"]["status"],
                       f"Reference artifact/manuscript cells: {context['reference_artifact_observations']}/{context['manuscript_reported_observations']}; difference: {context['reference_difference']} (unresolved).",
                       "No preprocessing inference, latent replacement or scientific methodology selection."]) + "\n"


def write_characterization(report: dict, genes: list | None, output_dir: str | Path,
                           *, input_path: str | Path) -> None:
    """Write aggregate JSON/tables and ordered genes to a new external directory."""
    destination = _output_path(output_dir, input_path)
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    destination.mkdir()
    with (destination / "characterization.json").open("x", encoding="utf-8") as stream:
        stream.write(body)
    with (destination / "summary.txt").open("x", encoding="utf-8") as stream:
        stream.write(human_summary(report))
    if genes is not None:
        with (destination / "gene_inventory.tsv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["position_zero_based", "feature_identifier", "features", "features_is_missing"])
            writer.writerows(genes)
    for filename, table in [("cell_type_by_stage.json", report["cell_type_by_stage"]),
                            ("disease_status_by_stage.json", report["disease_status_by_stage"]),
                            ("subjects_per_cell_type_stage.json", report["replication"]["subjects_per_cell_type_stage"])]:
        with (destination / filename).open("x", encoding="utf-8") as stream:
            json.dump(table, stream, indent=2, allow_nan=False)
            stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cell-type-column", required=True, choices=ANNOTATIONS,
                        help="Explicit researcher mapping; final.ident is not selected automatically")
    parser.add_argument("--subject-column", default="Subject.ID")
    parser.add_argument("--sample-column", default="Sample.ID")
    parser.add_argument("--library-column", default="Library.Ident")
    parser.add_argument("--chunk-mib", default=4, type=int)
    parser.add_argument("--reference-artifact-cells", type=int)
    parser.add_argument("--manuscript-cells", type=int)
    args = parser.parse_args()
    try:
        _output_path(args.output_dir, args.input)
        report, genes = characterize_h5ad(args.input, cell_type_column=args.cell_type_column,
                                          subject_column=args.subject_column, sample_column=args.sample_column,
                                          library_column=args.library_column, chunk_bytes=args.chunk_mib * 1024 * 1024,
                                          reference_artifact_cells=args.reference_artifact_cells, manuscript_cells=args.manuscript_cells)
        write_characterization(report, genes, args.output_dir, input_path=args.input)
        print(human_summary(report), end="")
    except (InspectionError, OSError, ValueError) as error:
        parser.exit(1, f"Characterization failed: {error}. No successful characterization is claimed.\n")


if __name__ == "__main__":
    main()
