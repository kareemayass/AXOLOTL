# Shared molecular interpolation feasibility record

The [versioned configuration](../../replay/shared_molecular_interpolant.json)
identifies the external inventories, original split and matched training budget.
The archived recipe, script versions, resolved configurations, ordered identities,
pair masses, actual draws and times, molecular scale, final NPZ parameters and
independent readouts remain in private research storage. The original
`provenance.json` records encoder, geometry, environment and source identities.

The experiment sampled equal numbers per adjacent interval and sampled donor
transport mass within each interval after reserving the stress and held-out
pairs. Source cells and donors may occur across splits. For both learned
metrics, instantaneous velocities were obtained by automatic differentiation
through the shared path and frozen encoder. Independent quadrature cross-checks
left individual integration discrepancies: 16 Euclidean and 10 Riemannian
paths missed the stricter local target. Replacing flagged estimates changed
the interval mean normalized energy by at most 0.000002. Inspect the original
per-path evidence before making individual-path claims.

For authorized bounded read-only verification in the reviewed historical
inference environment, run the following from the checkout. It loads numeric
NPZ tensors only after checking their archive fingerprints. It compares the
current model with saved configurations and normalized instantaneous loss on
the same held-out pair for both trained models. No optimizer is invoked.

```sh
PYTHONPATH="$PWD/src" "$inference" -B scripts/check_shared_molecular_interpolant.py \
  --results "$results" --reports "$reports" --assets "$manuscript_assets"
```

The [historical workflow](molecular_workflows.md) retains the earlier chord
approximation. Full external experiment replay requires separate authorization.
