# AXOLOTL contributor and agent instructions

This contract applies to AXOLOTL. Change established conventions only through
explicitly approved scientific or engineering decisions.

## Scientific authority

- Implement the researcher's approved methods, hypotheses, assumptions,
  objectives, constraints, representations, preprocessing, populations,
  comparisons, evaluation criteria, statistical tests, corrections and
  tolerances. [Module specifications](docs/specifications/) define computational
  behavior. The [research design](docs/specifications/research_design.md) records
  experimental decisions.
- Distinguish the approved mathematical object, its representation and its
  numerical approximation. Obtain approval for choices that materially change
  scientific behavior, feasible transformations, objective fidelity or scaling.
  Implementation convenience does not authorize a methodological change.
- Escalate gaps or conflicts that affect scientific meaning before dependent
  work. Present the evidence and a reviewable proposal. Proceed with ordinary
  engineering choices and independent work that preserves approved semantics.
- Obtain explicit authorization for research training and fine-tuning, model
  replacement, scientific data transformations, experimental checkpoint
  deserialization, substantial asset transfers, and research-scale, expensive
  or asset-backed runs. Existing authorization applies within its approved scope.
- Preserve discovery, validation and evaluation boundaries. Any use of held-out
  treatment responses, donor information or benchmark outcomes for tuning
  objectives, signatures, hyperparameters or criteria must be approved in the
  experiment design. Reject silent substitutions, fallback methods and fabricated
  evidence. Keep synthetic fixtures explicitly labeled as software-test inputs.

## Numerical and data integrity

- Specify axes, shapes, dtype and precision, parameterization, coordinates,
  units and stochastic behavior where they affect correctness. Distinguish
  log variance, variance and standard deviation, and distinguish distribution
  parameters, samples and expectations. Validate dimensions, ordered identifiers,
  finite values and domains at boundaries. Use established numerical primitives
  and preserve required differentiability. Changes such as clipping, imputation,
  filtering, reordering or stabilizers require approval when they alter the method.
- Preserve ordered cell and feature identifiers, exact annotations and stages,
  and graph alignment. When using AnnData, validate the required fields
  (`X`, `obs`, `var`, `layers`, `obsm`, `obsp`, `uns`). Preserve the distinct
  semantics of cell adjacency, cluster progression, latent states and UMAP.
  Use original subject, sample, library and annotation values for grouping.
  Hashed grouping, collision-based suppression and label transformations require
  approval. Keep characterization aggregate and omit unnecessary individual exports.
- Preserve sparsity where practical and estimate memory before densifying or
  copying full matrices. Backed or batched operations must preserve graph context
  and approved semantics. Record approved transformations in derived manifests
  with input and output hashes and ordered-identifier checks.
- For research using UNAGI, use the approved latent definition and record
  its exact upstream path and formula. Distinguish trainer, posterior-mean, mean-plus-standard-deviation
  and sampled representations, and distinguish stored manuscript coordinates
  from recomputed coordinates.
- Verify that objectives evaluate the stated quantities. Under nonlinear maps,
  distinguish actual transformed states and instantaneous velocities from chords
  and finite differences. Independently evaluate the intended objective on
  representative optimized solutions, including relevant extreme cases. Check
  convergence and whether optimization exploits approximation error before
  reporting improvement or scaling up.
- Do not change test expectations or numerical acceptance thresholds merely to make an implementation pass.

## Architecture and engineering

- Develop foundational modules against approved specifications before integrating
  downstream consumers. Use PyTorch tensors and automatic differentiation, public
  interfaces with explicit contracts, and independent tests. Use composition and
  interchangeable dependencies where they support a concrete comparison. Keep
  dependencies acyclic and core methods independent of models, dataset dimensions
  and biological annotations. Isolate adapters, I/O, configuration and experiment
  execution. Develop asset-independent modules without requiring research assets.
- Keep implementation proportional to current requirements. Use readable typed
  Python in `src/axolotl`, established naming conventions and NumPy-style public
  docstrings. Use explicit imports, lightweight package imports free of side
  effects, and lazy upstream imports at integration boundaries. Avoid hidden
  state, `sys.path` edits, hardcoded machine paths and speculative modules.
  Keep package metadata and Ruff rules in [`pyproject.toml`](pyproject.toml).
- Use profiling evidence for performance-motivated optimizations. Routine
  implementation changes can proceed without benchmarking. Changes that could
  affect scientific results require appropriate equivalence testing against an
  approved comparison contract. Avoid redundant large copies, transfers and model
  evaluations. Reuse verified cached results only when input and configuration
  identities match.

## Research artifacts and reproducibility

- Keep datasets, checkpoints, original upstream sources, actual asset manifests,
  generated outputs, research notes, literature reviews and brainstorming outside
  Git on authorized storage. Private exploratory notebooks are permitted.
  Committing notebooks requires approval.
- Resolve locations from explicit arguments or documented root variables.
  Preserve required filenames and layout. Use distinct locations for immutable
  inputs, durable derived outputs and disposable scratch. Clean up only
  task-created scratch. Preserve original artifacts and prior results. Document
  corrections and their consequences. Retain failure diagnostics and status.
- Verify human-data permissions, confidentiality, sharing rights and asset
  licenses before access or redistribution. Obtain explicit authorization for
  external transfers. Keep credentials and sensitive identifiers out of chat,
  configurations, exposed logs, committed manifests and review examples.
  Preserve upstream notices, attribution and citations. Dataset and weight rights
  require separate verification, and rights holders determine the release license.
- Never deserialize unverified checkpoints, including in any legacy UNAGI
  environment used for research.
  Authorized inspection requires a separately reviewed, maintained, patched
  environment with restricted tensor-only loading. Never fall back automatically
  to `weights_only=False` or `allow_pickle=True`. Prefer verified non-executable
  tensor formats for derived artifacts, with tensor identities and provenance.
- For authorized runs, record in the external run directory the AXOLOTL commit
  and dirty state, UNAGI commit if used, environment and lock hashes, input identifiers
  and checksums, ordered cell and feature fingerprints, approved versioned
  configuration and resolved values, seeds and generator details, device,
  precision, model mode, batching, threads, determinism settings, command,
  timestamps and outcome. A seed alone does not establish reproducibility
  or equivalence across devices.

## Environment management

- Use the [reviewed CPU environment](environment/README.md) first. Preserve the
  approved Python 3.10 lock and hash verification. Review compatibility explicitly
  before changing dependencies. For research using UNAGI, also review any
  change to its external pin and record the upstream commit as well as any
  package version. Keep CUDA and iDREM configurations separate until needed
  and validated.
- When using UNAGI, keep it external and unmodified. Investigate supported interfaces,
  configuration and isolated environment corrections first. Report needed upstream
  changes separately with justification. Use the separately pinned Ruff version
  and review fixes for behavioral and numerical equivalence.
- Make device, worker and thread counts, scratch and output roots configurable.
  Before substantial authorized runs, identify the target, allocated resources,
  expected cost, retained outputs and restart behavior. Stay within allocations
  and avoid nested parallelism. Verify scheduler, device, network and working
  directory assumptions. Resource constraints alone do not authorize changing
  the method, precision, population or graph neighborhoods.

## Validation and review

- Use proportionate tests for relevant alignment, shape and domain errors, sparse
  behavior, configuration, input immutability, provenance and upstream interface
  compatibility. Fast unit tests may fit small labeled synthetic CPU fixtures.
  They must run without research assets, internet or GPUs. Scientific validation
  and asset-backed integration are opt-in and require separate authorization.
- Label exploratory methods, numerical references, validated reusable components
  and superseded methods. Historical replay establishes reproducibility.
  Promotion to primary methodology or defaults requires separate approval.
- Respect experimental stopping criteria. Unexpected findings do not authorize
  further runs, searches, refactoring or redesign. Report substantive blockers
  with evidence and a concrete proposal; keep verification and reporting focused.
- Retain environment import, dependency consistency and source identity checks.
  Report their results separately from checkpoint compatibility and scientific
  validation. Test numerical behavior against approved references and tolerances.
  Preserve expectations, warnings and contradictory evidence. Report pass, fail,
  skip and unrun status separately, including missing assets.
- Keep commands and API examples executable. Distinguish observed results,
  source findings, assumptions, proposals and untested behavior. Base publication
  claims on authorized runs and retained evidence. Keep changes reviewable,
  separate engineering work from scientific and baseline changes, and document
  changes, scientific impact, evidence, limitations and blockers in reviews.

## Git ownership

- The user personally manages Git operations. Run Git commands only when
  explicitly instructed. Do not stage, commit, push, merge, rebase, reset,
  clean or switch branches without explicit instruction.
- Preserve user changes and shared history. Use the existing checkout unless the
  user explicitly requests a worktree. Keep private assets, credentials and
  generated research outputs out of Git.
