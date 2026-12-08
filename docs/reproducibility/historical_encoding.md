# Historical aggregate encoding and external replay

The [bundle catalog](../../replay/bundles.json) pins the identity of original private inventories. Supply a relocated results root with the original bundle names. Each catalog entry identifies an external inventory and dependencies within the retained replay set. The verifier reads the selected closure, including the original pilot's JSON inventory, and streams every listed file through SHA-256. It never executes producer commands. Research archives, original source, package environments, weights, private identifiers and the inventories themselves stay on authorized external storage.

Using the installed core wheel and the repository scripts:

```sh
"$core" -B scripts/verify_replay_manifest.py --results "$results" ipf-molecular-optimization-transport-recovery-20261207-01
```

## Producer records

The following paths are relative to their named external bundles. Run historical producers only in private fresh output directories under the original authorization. Archived runbooks retain their original local paths. Verification accepts relocated roots; those archived scripts still require their documented input layouts. Hash verification does not install an environment or establish that a raw-to-result regeneration succeeded.

| Bundle under the results root | Configuration, commands and evidence |
|---|---|
| ipf-trajectory-20261203-01 | `aggregate/reproduce.md` pins the split and fitting commands. The partition contains ordered cell and feature IDs. `aggregate/independent_checks.json` records independent MMD and disjointness checks. |
| ipf-external-trajectory-comparison-20261203-01 | `reproduce.md` defines the fixed external comparison, with interpolant and velocity-validation bundles supplying geometry and selected fields. |
| ipf-continuous-landscape-20261207-01 | `REPRODUCE.md` and `scripts/readouts.py` preserve the provisional decoder-based focal construction. |
| ipf-generated-response-fidelity-20261207-01 | `REPORT.md` specifies producer order and interpreters. `binding.json`, `cluster_input_checks.json` and `cluster_parity.json` retain encoder identities, induced-subgraph checks and reference comparisons. |
| ipf-encoder-consistent-populations-20261207-01 | `REPRODUCE.md` gives the exact preparation, pairing and original raw-coordinate solver commands. `inputs.npz` contains ordered rows, genes, reference positions and released coordinates. `pairs.npz` fixes endpoint correspondence. |
| ipf-molecular-optimization-transport-recovery-20261207-01 | `REPRODUCE.md` specifies multi-environment execution order. `iterations.csv`, `geometry.csv`, `archive_parity.csv` and per-path arrays are the external numerical references. |

## Model binding and graph inputs

The [historical adapter](../../src/axolotl/adapters/historical_unagi.py) binds the exact reviewed loader, compatible source file, checkpoint, tensor inventory and external inference lock by SHA-256. It checks the audited interpreter, architecture and locked distribution versions before invoking the reviewed strict, CPU, tensor-only loader. The historical source file is identified by its content. A compatible source revision alone does not establish the training revision. The [public UNAGI development baseline](../../environment/unagi-provenance.json) serves a separate environment. Core imports require no upstream source or weights.

For original ordered observations and genes, a focal aggregate is the corresponding row of `A @ X`. Use the recorded graph weights, including the actual self entry. Row selection must preserve all incident contributors. The adapter accepts CPU CSR tensors and computes in float64. It checks graph and expression IDs in order before multiplying. The producer remains responsible for verifying the supplied row/column and feature identities against original storage. From a molecular aggregate, the historical bypass computes softplus of the encoder input projection and returns the posterior mean plus the exponential of the second head clamped to [−5,5]. The output is deterministic and differentiable with respect to the aggregate.

The paired population constructor stores molecular coordinates, recomputed coordinates and ordered axes. Stored manuscript coordinates retain their separate identity, including for reproducing the original endpoint assignment. Historical cluster perturbations use an induced stage–cluster aggregate, focal perturbations modify only focal expression, and common-contributor perturbations apply a common change across the graph contributors. This adapter supplies unperturbed encodings.

## Bounded opt-in acceptance

Use the reviewed inference interpreter separately from the core Python 3.10 environment. Source checkout access here bridges the original Python 3.11 inference environment; do not install the core wheel into that interpreter.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH="$PWD/src" "$inference" -B scripts/check_historical_encoding.py \
  --results "$results" --reports "$reports" --assets "$manuscript_assets"
```

The check verifies release and input bytes, matches ordered identities, reads only the expression rows and graph context needed by the original 12-pair pilot, and compares reconstructed aggregates and encodings. Acceptance uses maximum aggregate component error below 1e-10 and maximum released-coordinate Euclidean discrepancy below 1e-4. Neither check uses a decoder or changes an archive.
