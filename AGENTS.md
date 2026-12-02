# AXOLOTL contributor and agent instructions

AXOLOTL (Anchored Exploration of Latent Trajectories for Therapeutic Learning) is a publication-oriented computational biology framework for learning continuous trajectories between cellular populations and using the associated transcriptional changes to guide inverse therapeutic discovery.

The initial application uses UNAGI's latent representations and perturbation framework, but AXOLOTL is developed as an independent, modular research software package. These instructions govern work in this repository and are AXOLOTL-specific requirements, not a statement of Ding Lab-wide policy.

## Scientific authority and scope

- Implement the researcher's approved specification. Do not independently select or change scientific methodology, hypotheses, biological assumptions, objectives, constraints, latent representations, preprocessing, experimental populations, comparison groups, evaluation criteria, statistical tests, multiple-testing corrections, thresholds or scientific acceptance tolerances.
- When a missing or contradictory specification changes scientific meaning, identify the question and obtain researcher approval before dependent work. Continue independent engineering work that preserves approved semantics.
- Ordinary implementation choices may proceed without repeated approval: naming, typing, error handling, packaging, documentation, logging, path handling and refactoring that preserves specified behavior. An optimization is ordinary engineering only when its numerical/scientific equivalence is established within an approved comparison contract.
- Training, fine-tuning, model replacement, experimental checkpoint deserialization, scientific data transformations, substantial asset transfers and expensive research runs require explicit authorization for the relevant scope. Existing authorization persists; do not repeatedly ask about the same approved operation.
- No silent substitutes, fallback algorithms, fabricated results or invented experimental evidence. Small synthetic fixtures are permitted only for clearly labeled software unit tests, never as experimental data or publication evidence.

- Treat AGENTS.md as a version-controlled contributor contract. Update it when explicitly approved scientific or engineering decisions change established conventions. Do not autonomously weaken its requirements.

## Scientific integrity and numerical correctness

- Distinguish verified observations, source-code findings, assumptions, proposed behavior and untested functionality in code review and reporting. Preserve contradictory evidence rather than explaining it away.
- State array axes, shapes, dtypes, mathematical parameterization, coordinate conventions and units where they affect correctness. Distinguish log variance, variance and standard deviation; distinguish distribution parameters, samples and distribution expectations.
- Validate dimensions, ordered identifiers, finite values and required domains at boundaries. Prefer established numerical primitives. Do not silently clip values, discard observations, impute missingness, reorder coordinates or add stabilizing constants that alter the scientific specification.
- Document precision and stochastic behavior. Record seeds, generators, device, model mode, batching and determinism settings; a fixed seed alone does not establish reproducibility or CPU/GPU equivalence. Do not suppress numerical warnings to make a check pass.
- Keep prior results immutable. Describe corrections and their consequences explicitly; do not overwrite evidence or retrospectively change evaluation rules to obtain a desired result.

- Preserve differentiability when required by the approved mathematical specification.

## Single-cell data integrity

- Treat cell identifiers, ordered genes/features, annotations, stage definitions and graph alignment as part of the scientific input, not incidental metadata.
- Validate AnnData `X`, `obs`, `var`, `layers`, `obsm`, `obsp` and `uns` according to the approved operation. A cell adjacency matrix, a cluster progression graph, a latent embedding and UMAP coordinates are different objects.
- Preserve sparse representations where practical. Estimate memory before densifying or duplicating full matrices. Backed or chunked access must preserve graph context and approved mathematical behavior; batching is not automatically equivalent for a graph encoder.
- Do not normalize, filter, deduplicate, uppercase gene symbols, reorder cells/genes, alter categories or remap disease stages without an approved transformation. Never mutate an original research artifact in place. Record transformations in derived manifests with input/output hashes and ordered-identifier checks.

## External UNAGI dependency

- Keep UNAGI external. Do not vendor its source or modify installed/upstream source. Investigate configuration, supported interfaces and isolated environment corrections first; report a required upstream change separately with justification.
- The provisional development pin is `ebea44a519adf24c8c243cbb6487373f1cb4d60d`. It is not a finalized publication baseline. Any change requires an explicit compatibility review; a `scUNAGI` version string is insufficient provenance.
- Preserve the approved Python 3.10 CPU dependency lock and hash verification. Do not upgrade or regenerate it incidentally. Keep CUDA and iDREM configurations separate until needed and validated.
- Do not choose among UNAGI's trainer, posterior-mean, mean-plus-standard-deviation or sampled latent representations. Record the exact upstream path/formula used by an approved experiment and keep stored manuscript coordinates distinct from recomputed coordinates.
- Keep package imports lightweight and free of data loading, model construction, training, filesystem writes, network access and global random-seed changes. Import upstream modules only where the implemented operation needs them.

## Framework architecture and modular development

- Develop AXOLOTL as a modular, API-driven research software package rather than a collection of experiment-specific scripts or an extension of UNAGI.
- Each computational module must have a defined responsibility, explicit input and output contracts, a standardized public interface, encapsulated implementation details and independently testable functionality.
- Modules must communicate through public interfaces rather than relying on one another's internal implementations. Use dependency injection and composition where they enable interchangeable computational methods and controlled experimental comparisons.
- Standardize the computational operations exposed by a module rather than prescribing its internal representation or implementation.
- Keep core computational modules independent of representation-learning architectures, latent dimensionality, population sizes, gene counts, biological annotations and dataset-specific assumptions. Isolate model-specific functionality at integration boundaries.
- Standardize on PyTorch for core tensor operations and automatic differentiation. Computational-backend independence is not a requirement.
- Maintain unidirectional dependencies between foundational computational modules and their downstream consumers. Avoid circular dependencies.
- Separate core numerical implementations from model adapters, experimental configurations and experiment execution logic.

### Intended computational modules

| Module | Responsibility |
|---|---|
| Geometry | Define and evaluate geometric measurements in latent space |
| Optimal Transport | Construct population couplings and sample endpoint pairs |
| Trajectory Learning | Learn conditional interpolants and population-level vector fields |
| Transcriptional Transition | Segment trajectories, decode intermediate states and characterize transcriptional changes |
| Inverse Intervention | Infer gene modulations and nominate candidate interventions |
| Evaluation | Validate individual components and experimental pipelines |

These are intended architectural boundaries, not finalized implementation specifications.

### Incremental development

Develop foundational modules independently before integrating their downstream consumers.

For each module:

1. Establish the mathematical and functional specification.
2. Define its public interface and dependencies.
3. Implement the approved computational methods.
4. Validate mathematical correctness and interface compatibility.
5. Document usage and limitations.
6. Integrate downstream consumers when their specifications are established.

Store approved module specifications under `docs/specifications/`. Treat them as authoritative for the relevant implementation.

The absence of biological datasets or pretrained checkpoints must not prevent development of modules that do not mathematically depend on them.

Do not create empty scientific modules, speculative interfaces or implementations for future components whose requirements have not been established.
## Coding and configuration

- Apply proportional engineering: prefer conventional, readable scientific Python and add complexity only when it directly supports scientific correctness, reproducibility, computational efficiency, maintainability or a concrete data-use obligation. Do not build speculative infrastructure or defensive abstractions for hypothetical requirements.
- Use original subject, sample, library and biological annotation values internally when grouping research data. Preserve biological categories exactly; do not add per-identifier hashing for grouping, collision-based suppression or privacy-specific label transformations without an explicit requirement. Characterization reports should remain aggregate, without unnecessary individual-level exports. Read-only asset handling, external data/output storage, confidentiality and applicable access/sharing permissions remain mandatory.

- Use the separately pinned Ruff version for Python linting and formatting. Keep its rules in `pyproject.toml` and review fixes for numerical and behavioral equivalence.

- Use the `src/axolotl` package and the approved `pyproject.toml`. Use snake_case for new modules/functions/variables, PascalCase for classes, UPPER_SNAKE_CASE for constants, four-space indentation and explicit imports. Preserve upstream names only when necessary at an integration boundary.
- Prefer small functions, explicit inputs/outputs, type hints at public boundaries and concise NumPy-style docstrings describing shapes, mutations, errors and mathematical semantics. Avoid wildcard imports, hidden global state, `sys.path` modification and speculative frameworks or empty scientific modules.
- Separate I/O/configuration from numerical operations when actual functionality requires it. Avoid import-time side effects and hardcoded machine, developer, Codex, GPU or scratch paths.
- Keep one source of package metadata and one reviewed source of environment constraints. Build lightweight helpers using the existing standard library/dependencies when sufficient; additions require a concrete purpose and compatibility validation.
- Runtime device, worker/thread counts, scratch and output roots must be explicit/configurable. Scientific parameters must come from approved, versioned configurations. Record resolved values rather than relying on evolving defaults. Do not embed credentials in configuration.

## Secure artifact handling

- Never deserialize unverified checkpoints using the legacy UNAGI PyTorch environment. Use a separately reviewed, maintained and patched inspection environment with restricted tensor-only loading when authorized.
- Never automatically fall back to `weights_only=False` or `allow_pickle=True`. Prefer verified, non-executable tensor formats for derived checkpoint artifacts, preserving original files, tensor identities and provenance.

## Experiments, artifacts and provenance

- Keep datasets, checkpoints, original upstream sources, generated experimental outputs, research notes, literature reviews and qualitative brainstorming outside Git. Do not create Jupyter notebooks.
- Resolve external assets and outputs from explicit arguments or documented root variables. Never silently search author-local directories or fall back to example/synthetic data. Preserve original filenames and directory relationships where upstream consumers require them.
- Preserve approved discovery, validation and evaluation boundaries. Do not use held-out treatment responses, donor information or benchmark outcomes to tune objectives, functional signatures, hyperparameters or evaluation criteria unless explicitly permitted by the approved experimental design.
- For an authorized run, record the AXOLOTL commit and dirty state, UNAGI commit, environment/lock hashes, input artifact identifiers and checksums, ordered feature/cell fingerprints, resolved configuration, seeds, runtime/device details, command, timestamps and outcome in the external run directory.
- Use distinct immutable input and derived-output locations. Never overwrite originals or previous results without specific authorization. A failed run must retain its failure status and diagnostic evidence; do not present partial output as completed evidence.
- Human-data use, confidentiality, sharing rights and asset-specific licenses must be checked before access or redistribution. Do not transfer research data to another service, cloud or recipient without explicit authorization. Do not request credentials in chat or expose sensitive identifiers in logs, manifests committed to Git or review examples.
- Preserve upstream licenses, attribution and citation. Do not assume that code licensing covers datasets or weights, or choose AXOLOTL's release license on behalf of its rights holders.

## Efficient computation and HPC portability

- Start with the approved CPU development workflow. Never launch training or GPU/HPC jobs as an incidental test. Use existing checkouts; do not create worktrees unless the user explicitly requests one.
- Before a substantial approved run, identify the target, resources, expected cost, retained outputs and restart behavior. Stay within allocated memory, CPUs, GPUs and storage; avoid nested parallelism and full-matrix copies. Do not change the method, precision, sample population or graph neighborhood merely to fit a budget.
- Separate durable outputs from disposable scratch. Respect configured scratch roots and scheduler allocations; clean up only files created by the current task. No assumptions about Slurm, CUDA availability, internet access on compute nodes or working-directory location.
- Avoid unnecessary NumPy/PyTorch conversions, CPU/GPU transfers, repeated model initialization and redundant encoder or decoder evaluations. Profile computational bottlenecks before optimizing. Establish numerical equivalence according to the approved specification before replacing an existing computation.
- Reuse verified artifacts and cache results only when their input/configuration identities match. Portable paths must not weaken provenance or silently reuse stale outputs.

## Testing and publication readiness

- Use proportionate software tests that exercise real failure modes: identifier ordering/alignment, shape/domain checks, sparse behavior, configuration resolution, immutable inputs, provenance and upstream interface compatibility as those features are introduced.
- Keep fast unit tests independent of research assets, internet, GPUs and training. Mark synthetic fixtures explicitly. Asset-backed integration and scientific validation checks are separate, opt-in and use approved real data.
- Retain the environment import smoke check, dependency consistency check and upstream source identity verification. A successful import is not a checkpoint-compatibility test or scientific validation.
- For approved numerical functionality, test against the approved mathematical/reference specification and explicit tolerances. Do not change expected values to fit the implementation. Report passed, failed, skipped and unrun checks separately; missing assets are not a passing integration test.
- Keep README/setup/API instructions executable and consistent with actual behavior. Publication claims must trace to authorized runs and retained evidence; do not imply that proposed or untested operations work.

## Git and review

- Inspect status before and after work; preserve existing user changes. Do not commit or push unless requested, rewrite shared history, discard user work or include private assets, credentials or generated research output.
- Keep changes small and reviewable. Separate engineering fixes from scientific changes and dependency/baseline updates. PR descriptions must state changed behavior, scientific impact if any, validation evidence and unresolved limitations.
- Finish with concrete results, assumptions, failed commands/tests and blockers. Ask for scientific decisions only after presenting the relevant evidence and a reviewable proposal; do not block routine authorized engineering on unnecessary confirmation.
