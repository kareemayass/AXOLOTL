# AXOLOTL contributor and agent instructions

AXOLOTL is a publication-oriented computational biology project for biologically constrained therapeutic trajectory optimization and perturbation discovery in single-cell latent spaces. These instructions govern work in this repository. They are AXOLOTL-specific requirements, not a statement of Ding Lab-wide policy.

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

## Coding and configuration

- Apply proportional engineering: prefer conventional, readable scientific Python and add complexity only when it directly supports scientific correctness, reproducibility, computational efficiency, maintainability or a concrete data-use obligation. Do not build speculative infrastructure or defensive abstractions for hypothetical requirements.
- Use original subject, sample, library and biological annotation values internally when grouping research data. Preserve biological categories exactly; do not add per-identifier hashing for grouping, collision-based suppression or privacy-specific label transformations without an explicit requirement. Characterization reports should remain aggregate, without unnecessary individual-level exports. Read-only asset handling, external data/output storage, confidentiality and applicable access/sharing permissions remain mandatory.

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
