# Historical molecular landscape and recovery workflows

The optimized workflow and geometric-progress readout use the superseded latent-chord approximation. Replay verifies archived computations. For current energy evaluation use the [continuous molecular path specification](../specifications/molecular_paths.md).

Use three fresh private output directories. The historical configuration reconstructs the first optimized 60-pair landscape panel and the 12 previously selected midpoint-start modal recovery paths. Other historical variants remain in the [pilot record](../../replay/molecular_pilot.json). The configuration files describe this feasibility experiment.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
common=(--results "$results" --reports "$reports" --assets "$manuscript_assets")
"$inference" -B scripts/run_molecular_workflow.py landscape "${common[@]}" \
  --config replay/workflows/landscape.json --out "$out/landscape"
"$core" -B scripts/run_molecular_workflow.py evaluate "${common[@]}" \
  --config replay/workflows/evaluate.json --previous "$out/landscape" --out "$out/evaluate"
"$inference" -B scripts/run_molecular_workflow.py recovery "${common[@]}" \
  --config replay/workflows/recovery.json --previous "$out/evaluate" --out "$out/recovery"
"$core" -B scripts/check_workflow_outputs.py --results "$results" \
  --landscape "$out/landscape" --evaluate "$out/evaluate" --recovery "$out/recovery"
```

The [encoding runbook](historical_encoding.md) defines the separate inference and core environments. Each successful stage records its resolved experiment configuration, input and output hashes, command, package source hashes and runtime. Consumers verify all previous-stage products before reading them. Retain all three directories and original external inputs together. Failed runs lack a completion manifest. Retry in a fresh directory.

Population inputs retain ordered observations, genes, molecular aggregates, signature names and signed vectors, and reference row sets. Configure logical files by bundle/member or relative file and SHA-256. Select an archived endpoint pairing by panel key or supply explicitly ordered paired row lists from a separate coupling. Select the healthy and scale reference groups independently. Supply log-fold strengths and select signatures by name. Both path stages call the same [molecular path solver](../specifications/molecular_paths.md) with a supplied Euclidean or saved RBF metric, straight or optimized construction, and parameter, molecular or geometric progress. The optimized workflow uses the historical endpoint box, with explicit scale, weight, nodes, budget and tolerance. The pure package optimizer also accepts user-supplied bounds.

Evaluation fits an independent exact healthy coupling at every position. Configure the fixed-initial, entropic and nearest controls in the evaluation JSON. Recovery selects a position, source rows, law and destination rule. Choices include first modal, a PCG64 draw with an explicit seed, and explicit positive-support target positions. A verified selection archive can supply source rows and check exact historical destination identities. The archived destination rule reads the exact previously selected healthy row from that archive, including a historical alternative draw, and checks its support under the chosen law. Supply named lists of represented genes for equal-weight programme profiles or use the verified historical membership archive. Profiles have aggregate-input units.

Path files store source/endpoint identities, molecular and latent knots and snapshots, levels, times and healthy references. Per-frame response keys index dose then signature in the recorded axes. Evaluation files retain conditional probabilities, row masses, target identities, objectives and per-source metrics; balanced rematching gives one common benchmark per response. Reconstruct any full molecular residual from the saved objective and molecular response. Recovery stores per-cell programme trajectories, signed increments, net change, total variation and endpoint/local residual norms scaled by the recorded feature scales. The last position has no subsequent increment. See [diagnostic definitions](../specifications/aggregate_perturbation.md).
