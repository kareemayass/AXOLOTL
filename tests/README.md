# Technical test boundaries

Run after installing the approved environment and package:

```bash
/external/environment/venv/bin/python -m unittest discover -s /path/to/AXOLOTL/tests -v
```

The standard-library suite tests specification drift, manifest parsing and source
hash failures, path/symlink isolation, environment ownership, dependency version
drift, command failure behavior, installed lightweight package ownership/imports
and Gitignore protections. Any generated content is explicitly synthetic
software-test input in temporary directories, never experimental evidence.
Remote reads are mocked; tests do not need internet, research data, GPUs or
training. The repository must be a Git checkout for the Gitignore test.

The separate `scripts/check_environment.py` command performs the real 48
upstream/dependency imports, dependency check and installed-source verification.
Neither suite restores models or establishes scientific validity. Future
asset-backed integration and approved scientific validation must remain opt-in,
outside ordinary test discovery, and must report missing assets as unrun rather
than passing.

The read-only H5AD inspector's tests additionally require the lightweight
`[inspect]` extra with `environment/inspection.txt` constraints. They construct
small, explicitly synthetic dense/sparse/nullable/raw/link fixtures in temporary
directories. They test hashes, ordered fingerprints, privacy, bounded reads,
output isolation, malformed inputs and original byte/mtime preservation. No
manuscript file is accessed. The same complete unittest command works in the
separate inspection environment; UNAGI and its legacy dependencies are not needed.

`test_characterization.py` adds explicitly synthetic six-cell CSR/annotation
fixtures. Tests cover aggregate replication/cross-tab counts, missing and
conflicting identifier associations, required cell-type mappings, exact
biological category preservation, unchanged input bytes/timestamps, ordered fingerprints,
exact gene exports and missingness, CSR validity and numerical descriptors,
bounded oversized-row reads, latent variance, exact UMAP comparisons, unsafe
links, malformed inputs and exclusive external outputs. No real manuscript
annotations, identifiers, expression values or experimental results are used.
