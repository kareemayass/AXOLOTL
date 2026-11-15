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
than passing. Do not add the next AnnData-inspection milestone here.
