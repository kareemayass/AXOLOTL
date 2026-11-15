"""Read-only, label-free structural inspection of AnnData's HDF5 representation.

No AnnData object, checkpoint, pickle or model is loaded. Requested expression
reads use bounded blocks; sparse matrices are never densified. Field names are
schema metadata; annotation values and nested uns keys are omitted.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from itertools import islice
import json
import math
from pathlib import Path
import platform
import re
import sys


class InspectionError(ValueError):
    """An inspection cannot safely produce a report; messages contain no input values."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stamp(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _Inspector:
    def __init__(self, handle, *, chunk_bytes: int, max_items: int, max_depth: int):
        import h5py
        import numpy as np

        self.h5py, self.np, self.handle = h5py, np, handle
        self.chunk_bytes, self.max_items, self.max_depth = chunk_bytes, max_items, max_depth
        self.nodes_left = 2000
        self.issues = []

    def issue(self, code: str, location: str) -> None:
        entry = {"code": code, "location": location}
        if entry not in self.issues and len(self.issues) < 100:
            self.issues.append(entry)

    def attr(self, obj, key):
        if key not in obj.attrs:
            return None
        if obj.attrs.get_id(key).get_storage_size() > self.chunk_bytes:
            return None
        value = obj.attrs[key]
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="strict")
        return value

    def encoding(self, obj) -> dict:
        kind, version = self.attr(obj, "encoding-type"), self.attr(obj, "encoding-version")
        known = {"anndata", "raw", "dataframe", "dict", "array", "string-array", "categorical",
                 "numeric-scalar", "string", "csr_matrix", "csc_matrix", "nullable-integer",
                 "nullable-boolean", "nullable-string-array"}
        return {"type": kind if isinstance(kind, str) and kind in known else
                (None if kind is None else "unrecognized"),
                "version": version if isinstance(version, str) and
                re.fullmatch(r"\d+\.\d+\.\d+", version) else None}

    def child(self, group, key: str, location: str):
        # getlink=True does not protect against traversing an external link in
        # an intermediate path component. Only direct members are admissible.
        if not isinstance(key, str) or "/" in key or key in {"", ".", ".."}:
            self.issue("nonlocal_member_path_not_followed", location)
            return None
        link = group.get(key, getlink=True)
        if link is None:
            return None
        if not isinstance(link, self.h5py.HardLink):
            self.issue("link_not_followed", location)
            return None
        return group[key]

    def keys(self, group, location: str) -> list:
        names = list(islice(group.keys(), self.max_items))
        if len(group) > len(names):
            self.issue("field_listing_truncated", location)
        return names

    def dtype(self, ds) -> str:
        return "compound" if ds.dtype.names else str(ds.dtype)

    def readable(self, ds) -> bool:
        if ds.shape is None or ds.is_virtual or ds.external:
            return False
        # Do not trigger dynamically loaded custom HDF5 filters.
        properties = ds.id.get_create_plist()
        if any(properties.get_filter(i)[0] not in {1, 2, 3, 4, 5, 6, 32000}
               for i in range(properties.get_nfilters())):
            return False
        if ds.chunks and math.prod(ds.chunks) * max(1, ds.dtype.itemsize) > self.chunk_bytes:
            return False
        return True

    def dataset(self, ds) -> dict:
        properties = ds.id.get_create_plist()
        return {"kind": "dataset", "encoding": self.encoding(ds),
                "shape": list(ds.shape) if ds.shape is not None else None,
                "dtype": self.dtype(ds), "chunks": list(ds.chunks) if ds.chunks else None,
                "virtual": bool(ds.is_virtual), "external_storage": bool(ds.external),
                "filter_ids": [int(properties.get_filter(i)[0]) for i in range(properties.get_nfilters())],
                "value_reads_permitted": self.readable(ds)}

    def vector(self, ds):
        step = max(1, min(4096, self.chunk_bytes // max(1, ds.dtype.itemsize)))
        for start in range(0, ds.shape[0], step):
            yield ds[start:start + step]

    def identifiers(self, ds, location: str, *, features: bool = False) -> dict:
        if (not isinstance(ds, self.h5py.Dataset) or ds.ndim != 1 or not self.readable(ds)
                or self.h5py.check_string_dtype(ds.dtype) is None):
            self.issue("identifier_fingerprint_unavailable", location)
            return {"status": "unavailable"}
        digest = hashlib.sha256(b"axolotl-ordered-identifiers-v1\0")
        digest.update(int(ds.shape[0]).to_bytes(8, "big"))
        counts = Counter()
        for block in self.vector(ds):
            for value in block:
                raw = value if isinstance(value, bytes) else str(value).encode("utf-8")
                text = raw.decode("utf-8", errors="strict")
                digest.update(len(raw).to_bytes(8, "big"))
                digest.update(raw)
                if features:
                    counts["empty"] += int(text == "")
                    counts["ENSG_pattern"] += int(bool(re.fullmatch(r"ENSG\d+(?:\.\d+)?", text)))
                    counts["ENSMUSG_pattern"] += int(bool(re.fullmatch(r"ENSMUSG\d+(?:\.\d+)?", text)))
                    counts["version_suffix"] += int(bool(re.search(r"\.\d+$", text)))
                    counts["contains_whitespace"] += int(bool(re.search(r"\s", text)))
                    counts["uppercase_symbol_like"] += int(bool(re.fullmatch(r"[A-Z][A-Z0-9_-]*", text)))
        result = {"status": "complete", "count": int(ds.shape[0]), "sha256": digest.hexdigest(),
                  "serialization": "axolotl-ordered-identifiers-v1: prefix, uint64be count, then uint64be UTF8 byte length and bytes per identifier; no sorting or normalization"}
        if features:
            result["lexical_pattern_counts"] = dict(counts)
            result["interpretation"] = "Lexical matches only; not gene annotation or preprocessing evidence."
        return result

    def column(self, obj, location: str, rows: int | None) -> dict:
        description = self.structure(obj, location, depth=0, ancestors=set(), redact_keys=True)
        kind = self.encoding(obj)["type"]
        values, mask, categories = obj, None, None
        if isinstance(obj, self.h5py.Group):
            if kind == "categorical":
                values = self.child(obj, "codes", location + "/codes")
                categories = self.child(obj, "categories", location + "/categories")
            elif kind in {"nullable-integer", "nullable-boolean", "nullable-string-array"}:
                values = self.child(obj, "values", location + "/values")
                mask = self.child(obj, "mask", location + "/mask")
            else:
                self.issue("unsupported_column_encoding", location)
                description["missingness"] = {"status": "unavailable"}
                return description
        required = [values] + ([mask] if mask is not None else [])
        if (not isinstance(values, self.h5py.Dataset) or any(
                not isinstance(ds, self.h5py.Dataset) or ds.ndim != 1 or not self.readable(ds)
                or ds.shape != values.shape for ds in required)
                or (rows is not None and values.shape[0] != rows)):
            self.issue("column_values_unavailable_or_misaligned", location)
            description["missingness"] = {"status": "unavailable"}
            return description
        categorical = kind == "categorical"
        if categorical and (not isinstance(categories, self.h5py.Dataset) or categories.ndim != 1
                            or values.dtype.kind not in "iu"):
            self.issue("malformed_categorical", location)
            description["missingness"] = {"status": "unavailable"}
            return description
        if kind and kind.startswith("nullable-") and (mask is None or mask.dtype.kind != "b"):
            self.issue("malformed_nullable_column", location)
            description["missingness"] = {"status": "unavailable"}
            return description
        string_values = self.h5py.check_string_dtype(values.dtype) is not None
        description["logical_dtype"] = ("categorical[" + self.dtype(categories) + "]" if categorical
                                        else "string" if string_values else self.dtype(values))
        if not (string_values or values.dtype.kind in "biufc"):
            self.issue("unsupported_column_dtype", location)
            description["missingness"] = {"status": "unavailable"}
            return description
        missing, empty, invalid = 0, 0, 0
        histogram = Counter()
        limited = False
        offset = 0
        for block in self.vector(values):
            absent = self.np.zeros(len(block), dtype=bool)
            if mask is not None:
                absent |= mask[offset:offset + len(block)]
            if categorical:
                absent |= block == -1
                invalid += int(self.np.count_nonzero((block < -1) | (block >= categories.shape[0])))
            elif values.dtype.kind in "fc":
                absent |= self.np.isnan(block)
            missing += int(self.np.count_nonzero(absent))
            if string_values:
                empty += sum(value == b"" or value == "" for value in block[~absent])
            if (categorical or string_values or values.dtype.kind == "b") and not limited:
                for value in block[~absent]:
                    if len(histogram) >= 1024 and value not in histogram:
                        histogram.clear()
                        limited = True
                        break
                    histogram[value] += 1
            offset += len(block)
        description["missingness"] = {"status": "complete", "count": missing,
                                      "basis": "mask/categorical -1/floating NaN; empty strings and literal NA strings are not assumed missing"}
        if string_values:
            description["empty_strings"] = int(empty)
        if categorical or string_values or values.dtype.kind == "b":
            description["categorical_summary"] = {
                "status": "cardinality_limit_exceeded" if limited else "complete",
                "level_limit": 1024,
                "observed_levels": None if limited else len(histogram),
                "largest_level_counts_without_labels": None if limited else sorted(histogram.values(), reverse=True)[:20],
                "labels": "omitted_for_privacy",
            }
        if categorical:
            description["stored_categories"] = int(categories.shape[0])
            description["invalid_codes"] = invalid
            if invalid:
                self.issue("invalid_categorical_codes", location)
        return description

    def frame(self, group, location: str, *, features=False) -> dict:
        if not isinstance(group, self.h5py.Group):
            self.issue("dataframe_group_missing_or_unsupported", location)
            return {"status": "unavailable", "rows": None}
        index_key = self.attr(group, "_index")
        if not isinstance(index_key, str):
            index_key = "_index" if "_index" in group else None
        index = self.child(group, index_key, location + "/index") if index_key else None
        rows = int(index.shape[0]) if isinstance(index, self.h5py.Dataset) and index.ndim == 1 else None
        result = {"encoding": self.encoding(group), "rows": rows,
                  "ordered_identifiers": self.identifiers(index, location + "/index", features=features),
                  "columns": {}}
        for name in self.keys(group, location):
            if name == index_key:
                continue
            obj = self.child(group, name, location + "/column")
            result["columns"][name] = (self.column(obj, location + "/" + name, rows)
                                       if obj is not None else {"status": "link_not_followed"})
        return result

    def matrix(self, obj, location: str, *, scan=False) -> dict:
        if obj is None:
            return {"status": "absent_or_link_not_followed"}
        if isinstance(obj, self.h5py.Dataset):
            result = self.dataset(obj)
            result["representation"] = "dense"
            result["nonzero_count"] = {"status": "not_scanned"}
            if scan and obj.ndim == 2 and obj.dtype.kind in "biufc" and self.readable(obj):
                width = min(obj.shape[1], max(1, self.chunk_bytes // max(1, obj.dtype.itemsize)))
                height = max(1, self.chunk_bytes // max(1, width * obj.dtype.itemsize))
                count = 0
                if width:
                    for start in range(0, obj.shape[0], height):
                        for col in range(0, obj.shape[1], width):
                            count += int(self.np.count_nonzero(obj[start:start + height, col:col + width]))
                total = math.prod(obj.shape)
                result["nonzero_count"] = {"status": "complete", "count": count,
                                          "zero_fraction": (total - count) / total if total else None,
                                          "nan_is_nonzero": True}
            elif scan:
                self.issue("matrix_value_scan_unavailable", location)
            return result
        encoding = self.encoding(obj)
        if encoding["type"] not in {"csr_matrix", "csc_matrix"}:
            self.issue("unsupported_matrix_encoding", location)
            return self.structure(obj, location, depth=0, ancestors=set(), redact_keys=True)
        shape = self.attr(obj, "shape")
        if (shape is None or self.np.ndim(shape) != 1 or len(shape) != 2
                or any(not isinstance(v, (int, self.np.integer)) or v < 0 for v in shape)):
            self.issue("malformed_sparse_shape", location)
            return {"status": "malformed_sparse_shape", "encoding": encoding}
        shape = [int(v) for v in shape]
        data = self.child(obj, "data", location + "/data")
        indices = self.child(obj, "indices", location + "/indices")
        indptr = self.child(obj, "indptr", location + "/indptr")
        components = {name: self.dataset(value) if isinstance(value, self.h5py.Dataset) else {"status": "unavailable"}
                      for name, value in [("data", data), ("indices", indices), ("indptr", indptr)]}
        valid = (all(isinstance(v, self.h5py.Dataset) and v.ndim == 1 for v in [data, indices, indptr])
                 and indices.dtype.kind in "iu" and indptr.dtype.kind in "iu"
                 and data.shape == indices.shape
                 and indptr.shape[0] == shape[0 if encoding["type"] == "csr_matrix" else 1] + 1)
        if not valid:
            self.issue("malformed_sparse_components", location)
        result = {"representation": encoding["type"], "encoding": encoding, "shape": shape,
                  "dtype": self.dtype(data) if isinstance(data, self.h5py.Dataset) else None,
                  "components": components, "structure_check": "shape_only" if valid else "failed",
                  "stored_entries": int(data.shape[0]) if valid else None,
                  "nonzero_count": {"status": "unavailable_without_canonicalization",
                                    "reason": "Stored entries may include zeros, duplicate indices or cancelling duplicates; no canonicalization is performed."}}
        if valid and scan and self.readable(data) and data.dtype.kind in "biufc":
            result["stored_nonzero_values"] = sum(int(self.np.count_nonzero(block)) for block in self.vector(data))
        elif scan:
            self.issue("matrix_value_scan_unavailable", location)
        return result

    def structure(self, obj, location: str, *, depth: int, ancestors: set, redact_keys: bool) -> dict:
        if self.nodes_left <= 0:
            self.issue("node_budget_exhausted", "metadata")
            return {"status": "node_budget_exhausted"}
        self.nodes_left -= 1
        if isinstance(obj, self.h5py.Dataset):
            return self.dataset(obj)
        if not isinstance(obj, self.h5py.Group):
            return {"status": "unavailable"}
        address = self.h5py.h5o.get_info(obj.id).addr
        result = {"kind": "group", "encoding": self.encoding(obj), "field_count": len(obj)}
        if address in ancestors:
            result["status"] = "hard_link_cycle_not_followed"
            self.issue("hard_link_cycle_not_followed", location)
            return result
        if depth >= self.max_depth:
            result["status"] = "depth_limit"
            self.issue("structure_depth_limit", location)
            return result
        result["children"] = {}
        for number, name in enumerate(self.keys(obj, location)):
            label = f"item_{number}" if redact_keys else name
            child = self.child(obj, name, location + "/" + label)
            result["children"][label] = (self.structure(child, location + "/" + label, depth=depth + 1,
                                                       ancestors=ancestors | {address}, redact_keys=True)
                                          if child is not None else {"status": "link_not_followed"})
        if redact_keys:
            result["nested_keys"] = "redacted_for_privacy"
        return result

    def slot(self, name: str, expected_first=None, expected_shape=None) -> dict:
        group = self.child(self.handle, name, name)
        if group is None:
            return {"status": "absent_or_link_not_followed", "fields": {}}
        if not isinstance(group, self.h5py.Group):
            self.issue("expected_mapping_group", name)
            return {"status": "unsupported", "fields": {}}
        fields = {}
        for key in self.keys(group, name):
            value = self.matrix(self.child(group, key, name + "/" + key), name + "/" + key)
            shape = value.get("shape")
            if shape and ((expected_shape is not None and all(v is not None for v in expected_shape)
                           and shape != expected_shape) or (expected_first is not None and shape[0] != expected_first)):
                self.issue("matrix_axis_mismatch", name + "/" + key)
            fields[key] = value
        return {"status": "present", "field_count": len(group), "fields": fields}


def inspect_h5ad(input_path, *, scan_x: bool = False, chunk_bytes: int = 4 * 1024 * 1024,
                 max_items: int = 256, max_depth: int = 5) -> dict:
    """Inspect a local file without mutations, model loading or annotation values.

    Parameters
    ----------
    input_path : path-like
        Explicit original H5AD input. Its path/name is omitted from the report.
    scan_x : bool
        Count dense numerical nonzeros or sparse stored nonzero values in bounded
        slices of X only. No matrix canonicalization or preprocessing inference.
    chunk_bytes : int
        Numeric read/cache budget, 4 KiB to 64 MiB. Variable-length strings can
        exceed their on-disk itemsize; identifier reads are also capped at 4096 rows.
    max_items, max_depth : int
        Bounds for field listings and nested structural traversal.
    """
    import h5py
    import numpy as np

    if not 4096 <= chunk_bytes <= 64 * 1024 * 1024 or not 1 <= max_items <= 4096 or not 1 <= max_depth <= 10:
        raise InspectionError("invalid_inspection_limits")
    path = Path(input_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise InspectionError("input_must_be_a_regular_file")
    before = _stamp(path)
    digest = _sha256(path)
    with h5py.File(path, "r", rdcc_nbytes=chunk_bytes) as handle:
        reader = _Inspector(handle, chunk_bytes=chunk_bytes, max_items=max_items, max_depth=max_depth)
        obs = reader.child(handle, "obs", "obs")
        var = reader.child(handle, "var", "var")
        if not isinstance(obs, h5py.Group) or not isinstance(var, h5py.Group):
            raise InspectionError("missing_or_unsupported_obs_var_dataframes")
        observations = reader.frame(obs, "obs")
        variables = reader.frame(var, "var", features=True)
        n_obs, n_vars = observations["rows"], variables["rows"]
        x = reader.matrix(reader.child(handle, "X", "X"), "X", scan=scan_x)
        if x.get("shape") is not None and all(v is not None for v in [n_obs, n_vars]) and x["shape"] != [n_obs, n_vars]:
            reader.issue("matrix_axis_mismatch", "X")
        slots = {name: reader.slot(name, expected_first=first, expected_shape=shape) for name, first, shape in [
            ("layers", None, [n_obs, n_vars]), ("obsm", n_obs, None), ("varm", n_vars, None),
            ("obsp", None, [n_obs, n_obs]), ("varp", None, [n_vars, n_vars]),
        ]}
        raw_obj = reader.child(handle, "raw", "raw")
        raw = {"status": "absent_or_link_not_followed"}
        if isinstance(raw_obj, h5py.Group):
            raw = {"status": "present", "encoding": reader.encoding(raw_obj),
                   "var": reader.frame(reader.child(raw_obj, "var", "raw/var"), "raw/var", features=True),
                   "X": reader.matrix(reader.child(raw_obj, "X", "raw/X"), "raw/X")}
            raw_varm = reader.child(raw_obj, "varm", "raw/varm")
            raw["varm"] = reader.structure(raw_varm, "raw/varm", depth=0, ancestors=set(), redact_keys=False)
            if (raw["X"].get("shape") and n_obs is not None and raw["var"]["rows"] is not None
                    and raw["X"]["shape"] != [n_obs, raw["var"]["rows"]]):
                reader.issue("matrix_axis_mismatch", "raw/X")
        elif raw_obj is not None:
            reader.issue("unsupported_raw_encoding", "raw")
            raw = {"status": "unsupported", "structure": reader.structure(
                raw_obj, "raw", depth=0, ancestors=set(), redact_keys=True)}
        uns = reader.child(handle, "uns", "uns")
        uns_info = reader.structure(uns, "uns", depth=0, ancestors=set(), redact_keys=False)
        candidates = []
        patterns = [("stored_latent_name_candidate", r"(?:latent|embedding|^z$|x_scvi|x_pca)"),
                    ("posterior_parameter_name_candidate", r"(?:^|[_-])(?:mu|mean|locs?|logvar|variance|sigma|std|scales?|posterior|qzm|qzv)(?:$|[_-])"),
                    ("umap_name_candidate", r"umap"),
                    ("progression_metadata_name_candidate", r"(?:edge|track|trajectory|progression|idrem|cluster)" )]
        for slot_name in ["obsm", "varm", "obsp", "varp"]:
            for key in slots[slot_name]["fields"]:
                for label, pattern in patterns:
                    if re.search(pattern, key, re.IGNORECASE):
                        candidates.append({"field": f"{slot_name}/{key}", "interpretation": label,
                                           "semantics": "unverified; name matching only"})
        for key in uns_info.get("children", {}):
            for label, pattern in patterns:
                if re.search(pattern, key, re.IGNORECASE):
                    candidates.append({"field": "uns/" + key, "interpretation": label,
                                       "semantics": "unverified; structure only"})
        layers = slots["layers"]
        layer_group = reader.child(handle, "layers", "layers")
        velocity = {}
        for name in ["spliced", "unspliced"]:
            listed = name in layer_group if isinstance(layer_group, h5py.Group) else (False if "layers" not in handle else None)
            description = layers["fields"].get(name)
            if listed and description is None:
                description = reader.matrix(reader.child(layer_group, name, "layers/" + name), "layers/" + name)
            velocity[name] = {"listed": listed, "structure": description,
                              "interpretation": "Name does not establish raw counts or RNA velocity suitability."}
        report = {"report_schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "input": {"size_bytes": before[2], "sha256": digest, "path_and_filename": "omitted_for_privacy",
                            "modified_time_ns": before[3]},
                  "encoding": reader.encoding(handle), "n_observations": n_obs, "n_variables": n_vars,
                  "hdf5": {"access_mode": handle.mode, "driver": handle.driver,
                           "userblock_bytes": int(handle.userblock_size)},
                  "X": x, "obs": observations, "var": variables, **slots,
                  "raw": raw, "uns": uns_info, "velocity_layer_availability": velocity,
                  "candidate_interpretations": candidates, "issues": reader.issues,
                  "status": "partial" if reader.issues else "complete_within_declared_scope",
                  "scope": {"scan_x": scan_x, "chunk_bytes": chunk_bytes, "max_items": max_items,
                            "max_depth": max_depth, "nested_structure_node_budget": 2000,
                            "preprocessing": "not inferred", "scientific_methods": "none"},
                  "privacy": {"individual_identifier_values": "not emitted", "annotation_values": "not emitted",
                              "nested_uns_keys": "redacted", "schema_names": "retained; locally review field names before sharing",
                              "fingerprints": "whole ordered sequences, not per-person hashes; not an anonymization guarantee"},
                  "software": {"python": platform.python_version(), "platform": platform.system(),
                               "architecture": platform.machine(), "numpy": np.__version__, "h5py": h5py.__version__,
                               "HDF5": h5py.version.hdf5_version,
                               "axolotl_research": importlib.metadata.version("axolotl-research"),
                               "axolotl_git_commit": None,
                               "git_state": "not inferred from caller cwd; installed inspector source is fingerprinted",
                               "upstream_unagi": "not used",
                               "inspector_source_sha256": _sha256(Path(__file__))}}
    if _stamp(path) != before:
        raise InspectionError("input_changed_during_inspection")
    return report


def human_summary(report: dict) -> str:
    """Produce a short value-free companion to the full machine report."""
    return "\n".join([
        "AXOLOTL read-only H5AD inspection", f"Status: {report['status']}",
        f"Input: {report['input']['size_bytes']} bytes; SHA256 {report['input']['sha256']}",
        f"Observations: {report['n_observations']}; variables: {report['n_variables']}",
        f"X: {report['X'].get('representation', 'unavailable')}; shape {report['X'].get('shape')}; dtype {report['X'].get('dtype')}",
        "obs columns: " + ", ".join(report["obs"].get("columns", {})),
        "var columns: " + ", ".join(report["var"].get("columns", {})),
        *[f"{name}: " + ", ".join(report[name]["fields"]) for name in ["layers", "obsm", "varm", "obsp", "varp"]],
        "raw: " + report["raw"]["status"],
        "uns fields: " + ", ".join(report["uns"].get("children", {})),
        f"Issues/limits: {len(report['issues'])}; consult JSON for details.",
        "Names do not establish latent semantics, count provenance or preprocessing.",
        "Annotation values and individual identifier values are omitted; review schema names before sharing.",
    ]) + "\n"


def _output_path(output_dir, input_path) -> Path:
    requested = Path(output_dir).expanduser()
    if requested.is_symlink():
        raise InspectionError("output_must_be_a_new_isolated_directory")
    destination = requested.resolve()
    source = Path(input_path).expanduser().resolve()
    if destination.exists() or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise InspectionError("output_must_be_a_new_isolated_directory")
    if not destination.parent.is_dir():
        raise InspectionError("output_parent_must_already_exist")
    # A bare directory named .git is not sufficient (managed sandboxes can have
    # empty protective placeholders). Recognize real repositories/worktree files.
    if any((parent / ".git").is_file() or (parent / ".git/HEAD").is_file()
           for parent in [destination.parent, *destination.parent.parents]):
        raise InspectionError("reports_must_be_outside_git_checkouts")
    return destination


def write_reports(report: dict, output_dir, *, input_path) -> None:
    """Write a new external result directory exclusively, never overwriting files."""
    destination = _output_path(output_dir, input_path)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    destination.mkdir()  # Exclusive reservation, including protection against a racing writer.
    with (destination / "report.json").open("x", encoding="utf-8") as handle:
        handle.write(text)
    with (destination / "summary.txt").open("x", encoding="utf-8") as handle:
        handle.write(human_summary(report))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Explicit local H5AD file; never downloaded")
    parser.add_argument("--output-dir", type=Path, help="New external directory for report.json and summary.txt")
    parser.add_argument("--scan-x", action="store_true", help="Stream X values to count numerical nonzeros (extra I/O)")
    parser.add_argument("--chunk-mib", type=int, default=4)
    parser.add_argument("--max-items", type=int, default=256)
    parser.add_argument("--max-depth", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.output_dir:
            _output_path(args.output_dir, args.input)
        report = inspect_h5ad(args.input, scan_x=args.scan_x, chunk_bytes=args.chunk_mib * 1024 * 1024,
                             max_items=args.max_items, max_depth=args.max_depth)
        if args.output_dir:
            write_reports(report, args.output_dir, input_path=args.input)
            print(human_summary(report), end="")
        else:
            print(json.dumps(report, indent=2, allow_nan=False))
            print(human_summary(report), file=sys.stderr, end="")
    except ModuleNotFoundError as error:
        if error.name in {"h5py", "numpy"}:
            parser.exit(1, "Inspection dependencies missing: install the [inspect] extra with environment/inspection.txt constraints.\n")
        parser.exit(1, "Inspection failed: missing_runtime_component.\n")
    except Exception as error:
        # HDF5/OSError text can contain private paths or annotation values. Never echo it.
        code = str(error) if isinstance(error, InspectionError) else "unreadable_or_unsupported_input"
        parser.exit(1, f"Inspection failed: {code}. No successful inspection is claimed.\n")


if __name__ == "__main__":
    main()
