# Experiment 3. Molecular dependency reorganization and state-dependent change

## Scientific scope

**RQ1.** How does joint molecular variability reorganize along the modelled continuum?
Preserve raw, joint 2,484-feature configurations for every one of the 15,050 weighted
edges at 25 positions. This supports downstream covariance, correlation, dynamic associations
and gene-group analyses on identical features, weights and identities. Under the copulas,
population marginal means, variance and zero probabilities largely follow the prescribed
one-dimensional marginal functions. Finite persistent draws need not reproduce them exactly.
Which features vary together and which molecular paths individual configurations follow are
properties of the joint construction. OT-Linear provides a conventional comparison.

**RQ2.** How does molecular change vary with both progress and current configuration?
The continuum preserves edge-matched states, progression, source and target identities, raw
molecular endpoints and frozen feature scales. It supports gene-level full velocities,
transverse components, velocity correlations and comparisons among configurations at the same
progress. These are descriptive model-implied changes per unit dimensionless progress.
Causal dynamics, biological time and independent patient replication are outside this design.
No predefined programmes, memberships, pathway scores or discovery algorithms enter the core.

## Frozen representation and gates

Reuse the [Experiment 2](copula_mechanisms_experiment.md) OT-Linear, Block A Mol-Copula and
selected Block B Dep-Copula, including both Block B time modes, all historical endpoint
assignments, the original edge-feature auxiliary draws and all ten panels of 2,048 draws.
The coarse knots are 0, ⅛, ¼, ½, ¾, ⅞, 1. Two midpoint bisections give the nested 13-
and 25-knot grids. The population is evaluated once per method, gene and finest-grid position
using the complete weighted CDF, before indexing any sampling panel. Raw configurations
are stored in gene × original coupling-edge order. The two copulas share their evaluated
endpoint states. OT-Linear is defined by its exact endpoint chord.

Verify the two historical parent bindings and consumed file hashes. Check every generated
endpoint against its assigned aggregate on every edge. Replay the midpoint against all ten
matched historical panels. Stop if a maximum gene discrepancy exceeds 1e-6 endpoint-scale
units. Retain per-gene and overall gate errors. Each core stage writes a completion receipt
with configuration, source fingerprints, command, dependency versions, threads, timestamps,
upstream receipt hashes and output hashes. An incomplete directory must be preserved for
diagnosis before retry. Later consumers can verify the bytes from an earlier producer without
requiring identical downstream analysis source.

## Core data products

1. **validate** retains the configuration, ordered features and scales, all edge masses,
   original endpoint row indices, observation IDs, compact endpoint indices, raw expression
   of every distinct endpoint and each seed's ordered edge draws. Multiplicity is represented
   by repeated ordinals in these arrays. A unique edge is not a unique source cell.
2. **generate** evaluates frozen raw copula states into memory-mapped NPY files, rebuilds the
   packaged native CDF, and checks endpoints and midpoint. It accumulates full-population marginal
   diagnostics while each generated column is resident. It neither recomputes a CDF for each
   panel nor repeats generation on coarser grids.
3. **profiles** publishes full-edge marginal diagnostics and gene statistics on each original
   panel. Full-edge arrays have axes method × fine knot × gene (method order in config).
   Report weighted mean, population variance, zero probability, target zero probability and
   signed zero error. For W1, invert the sorted weighted empirical column and compare it to
   the hurdle/positive-quantile target on 256 and 512 midpoint probability levels. Average
   absolute differences in endpoint-scale units. Both resolutions are approximations. The
   target is shared across methods and is an external comparator for OT-Linear. Per-knot
   NPZs store seed order and arrays seed × statistic (raw mean, population variance, exact-zero
   fraction) × gene. Configuration-level sparsity can be calculated from the raw states.
4. **dynamics** computes supporting numerical diagnostics over the union of sampled edges in
   bounded blocks. Output vectors index dynamics/edges.npy; use validate/axes.npz to restore
   each panel's multiplicities. Differentiate the quadratically interpolated scaled states
   on each nonuniform three-point stencil, one-sided at endpoints. At matching knots record
   differences and signed direction cosines across adjacent resolutions. Save roundoff scales,
   speeds, chord alignment, transverse norms, left/right slopes and zero-status switches.
   Roundoff floor is epsilon times Σ|bᵢ|‖Xᵢ‖ for derivative coefficients b and scaled states X.
   Directions at or below this floor are undefined. An undefined chord direction propagates to
   transverse components. Left/right disagreement can reflect curvature, a short event or a
   nonsmooth point. Finite differences across these grids cannot resolve every instantaneous
   derivative. OT-Linear has an analytical velocity; the numerical stage also measures its
   finite-difference error as a control.

The optional **coherence** command uses exact 15-neighbour search for one specified seed and
knot across the three methods. It retains the previous distinct-edge, query-matched random
controls, stable edge-ordinal tie breaking, and separate full and transverse cosines. A NaN
means the direction comparison is undefined. No neighbourhood search is required for a core
receipt. Discovery, clustering, enrichment, covariance trajectory analysis and downstream
biological interpretation are deferred.

## Reading the artifact independently

After checking the receipts, the reader needs only the validate and generate directories.
For example, with the checkout package on PYTHONPATH:

```python
from pathlib import Path
import numpy as np
from axolotl.experiments.molecular_dynamics.artifact import Continuum

d = Continuum(Path.home() / "axolotl-results/experiment-3-molecular-continuum-v2")
edges = d.axes["draw_521209"][:128]
raw = d.state("Dep-Copula", 12, edges)        # edge draw × gene, midpoint
v, transverse, floor = d.velocity("Dep-Copula", 12, edges, stride=1)
weights = d.axes["mass"]                      # full population in original edge order
```

Full and transverse components are defined in q/S coordinates. v times S gives the derivative
in raw molecular units. The transverse component subtracts projection onto the assigned
endpoint displacement in scaled space. For raw components of that same decomposition multiply
by S. For OT-Linear the reader returns the exact scaled chord and zero transverse velocity
where a chord direction exists. Use stride 1, 2 or 4 at knots shared with the corresponding
grid. All-edge joint estimates should use mass; resampled-panel estimates use equal draw
weights. A downstream consumer can be changed independently of the saved continuum.

## Work and storage

Let E=15,050 edges, G=2,484 genes, K=25 positions, U≤E distinct sampled edges, D=2,048
draws, P=10 panels, and B the configured edge block (128). Costs are implementation estimates.

| Stage | Principal work | Retained storage |
|---|---|---|
| Validation | Stream hashes; copy distinct raw endpoint rows in blocks; verify panel bindings | One float64 matrix of unique endpoint observations × G (about 299 MB for 15,051 rows), plus axes |
| Generation | Two full-edge native CDF evaluations per interior gene/knot; each compact spatial sweep sorts boundaries and evaluates queries. Sorting for weighted marginal quantiles costs O(KGE log E) per method. Native CDF runtime should be measured. | 48 gene × edge float64 matrices, 14,355,532,800 bytes approximately; gate/marginal arrays and build evidence |
| Profiles | O(3KGP D) sample moment work, bounded feature blocks (64). Shared full-edge marginal statistics copied from generation. | About 45 MB panel gene statistics plus full-edge marginal arrays |
| Dynamics | O(3KUG) feature arithmetic times bounded stencil/refinement factors. Each distinct sampled edge is processed once per knot and method across panels; state cache is local to an edge block and knot. | Scalar/vector diagnostics indexed by edge, compressed; no dense gene velocity cubes |
| Optional coherence | For a selected panel/knot, O(3D²G) worst-case exact pair-distance work; 64 query rows per distance block | Neighbour/control ordinals, counts and cosines for that panel |

Allow at least 25 GB free, plus existing input storage. Output hashing entails additional
sequential I/O. The unavoidable bottlenecks include native full-edge CDF sweeps and repeatedly
reading the retained configurations for derivative stencils. Storing full-edge states costs
more than saving just sampled rows but makes RQ1 accessible under exact transport weights.
The full-scale runtime and peak resident memory have not been measured.

The optional **profile** stage uses three deterministic, evenly spaced real features with all
edges and all retained positions. It times feature preparation, generation, time inside the
native CDF and marginal statistics separately (CDF time is included in generation). It also
measures all nested derivative stencils on one real full-feature endpoint block using the
analytical linear path in memory. Its extrapolation scales three-gene timings to G; it excludes
asset verification, output I/O, archived replay and downstream work. Actual derivative I/O on
copula files may dominate this in-memory timing. Compare timestamps and profile fields under
the intended hardware allocation. A single process runs the native sweeps; BLAS threads are
configurable for matrix operations. More BLAS threads need not accelerate native CDF or disk
reads. Use only the allocated CPU count, avoiding worker × BLAS oversubscription.

## Execution and review

From the checkout root in Bash or zsh. Use a fresh output root for version 2.

```bash
export AXOLOTL_REVISION="$(git rev-parse HEAD)"
if test -n "$(git status --porcelain)"; then export AXOLOTL_DIRTY=dirty; else export AXOLOTL_DIRTY=clean; fi
export PYTHONPATH="$PWD/src"
threads="${AXOLOTL_THREADS:-1}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" VECLIB_MAXIMUM_THREADS="$threads"
py="$HOME/.local/share/axolotl/macos-arm64-core/venv/bin/python"
root="$HOME/axolotl-results"
out="$root/experiment-3-molecular-continuum-v2"
mod=axolotl.experiments.molecular_dynamics.pipeline
args=(--config "$PWD/experiments/molecular_dynamics/development.json" --parent-config "$PWD/experiments/copula_mechanisms/development.json" --root "$root" --first "$root/experiment-1-molecular-fidelity-dev-01" --second "$root/experiment-2-copula-mechanisms-dev-01" --output "$out")
```

Run each command separately. Inspect the cost profile before authorizing the full run.

```bash
"$py" -B -m "$mod" validate "${args[@]}" && test -s "$out/validate/complete.json"
"$py" -B -m "$mod" profile "${args[@]}" && cat "$out/profile/cost.json"
```

After review:

```bash
"$py" -B -m "$mod" generate "${args[@]}" && test -s "$out/generate/complete.json"
"$py" -c 'import numpy as np,sys;print(np.load(sys.argv[1]))' "$out/generate/endpoint-midpoint-max-errors.npy"
"$py" -B -m "$mod" profiles "${args[@]}" && test -s "$out/profiles/complete.json"
"$py" -B -m "$mod" dynamics "${args[@]}" && test -s "$out/dynamics/complete.json"
"$py" -B -m "$mod" check "${args[@]}"
```

The replay matrix has method rows in config order and columns at 0, 0.5 and 1. Stop on any
failed gate, missing receipt or checksum mismatch. Optional downstream execution example:

```bash
"$py" -B -m "$mod" coherence "${args[@]}" --seed 521209 --knot 12
```
