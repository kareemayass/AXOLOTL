# Experiment 2. Contributions to molecular transport at the development midpoint

## Frozen comparisons

Use the [Experiment 1](molecular_fidelity_experiment.md) ten matched 2,048-configuration
development panels, original donor-balanced B2 edge draws, reference draws and 2,484-feature
endpoint scale. The method labels have the following experiment-specific meanings.

| Construction | Midpoint artifact or forward reconstruction |
|---|---|
| OT-Linear | Verified Experiment 1 OT-Linear matrix |
| Rank-Copula | Compact triangular smoothing with zero shared centre coefficients |
| Rank-Copula-KE | Experiment 1 **Dep-Copula** matrix, frozen rank-energy update 8 |
| Mol-Copula | Molecularly anchored Block A, deterministic given the persistent auxiliary draws |
| Dep-Copula | Selected Block B, three accepted updates; the selected and candidate NPZ files have identical SHA-256 c917de378f2f2fad3f2fe26cffc32bf1dcdc83a90761ff0dbf672170d6ad96c2 |

The two rank models share the fixed noise, weighted empirical endpoint rank intervals, positive
quantile splines, zero-mass trajectory and normalization convention. Their contrast measures
the molecular consequences of the fitted rank-centre corrections. Relative to OT-Linear,
Rank-Copula changes the marginal map **and** the path through the rank population.
Finite draws can differ from theoretical marginals. Moving from Rank-Copula to Mol-Copula
changes the auxiliary coordinates to scaled expression plus 0.01 times the endpoint rank
interval. The same numerical smoothing half-width now has scaled molecular units. The affine
interpolation of anchored intervals also replaces the rank-coordinate normalization. Interpret
this as a comparison of the complete anchoring construction.

Block B uses the Block A marginal map and draws. The selected translations combine 36 spline
features with 16 frozen endpoint context features and two time modes. Only the constant mode
enters the midpoint shift. The fit included dependence loss, motion and excursion penalties,
and variance guards. Block B versus Block A estimates the incremental effect of this selected
constrained fit. It cannot identify the effect of the dependence loss in isolation. The first
sampling seed (521209) contributed to that fit. The other nine use the same coefficients and
cells drawn from the same underlying development populations. Intermediate expression did not
enter the archived Block B fit or refinement gate. The pretrained representation included all
grades and development outcomes were inspected previously.

## Quantities and retained statistics

Rows are equally weighted Monte Carlo draws with replacement from the original weighted edge
or donor-balanced observed law. Reuse the parent per-gene standardized W1 and variance ratios
where available. For a new population compute W1 by separately sorting each standardized
column in the generated and observed sample, averaging absolute differences over rows, then
over genes. Total variance recovery is the generated/reference ratio of covariance traces.

For scaled configurations X=q/S, pooled C is the centered cross-product divided by N.
Conditional C subtracts the sample mean within each group and still divides by total N.
Consequently groups contribute in proportion to their draw counts. Within each seed, report
||C−Cobs||F / ||Cobs||F across all 2,484 features. Compute Pearson MAE over unique off-diagonal
pairs whose SD product exceeds the archived 1e-24 cutoff for the reference and **all** methods
in that seed and mode. Exactly constant columns within centering groups contribute zero
residual. Store the common mask. There is no fitted PCA projection in these metrics.

Primary comparisons pool both samples. The two proxy comparisons center generated configurations
by the source or destination endpoint donor and observed configurations by their actual
intermediate donor. Endpoint donor groups are not observed intermediate donor identities.
For calibration, replay 100 pooled, focal-disjoint observed draws and compute pooled and
actual-donor-centred discrepancies on the query/reference common mask. This supplies empirical
scale; pair availability can differ between calibration and method panels. Previously used
historical full-population observed references and method-specific correlation masks answer
different questions. Their scalar discrepancies are not equivalence targets for these estimates.

For edge i the endpoint chord at 0.5 is bᵢ=(qsource+qtarget)/2. Store each configuration's
root mean squared feature deviation (qᵢ−bᵢ)/S and take the square root of its mean square
over draws. The result is a midpoint statistic. A path can remain within each gene's endpoint
range and still have nonzero chord excursion. The older archived range-overshoot measure,
maximum along a path, and time-integrated excursion are distinct. Observed intermediate draws
have no assigned endpoint chord.

For each predefined represented programme with k>1 members, use its equal-weight raw
aggregate-expression mean. Convert its scaled covariance block to raw covariance H by
multiplying entry ij by SᵢSⱼ. Its variance equals trace(H)/k² + 2Σᵢ<ⱼ Hᵢⱼ/k². Store the
diagonal, signed cross-gene component and total for query and reference. These are measures of
coexpression. They cannot by themselves establish pathway activation.

All summaries retain individual seeds, mean, sample SD and Monte Carlo SE. The four planned
paired contrasts use first method minus comparator in original metric units, and 100 times
that change divided by the signed comparator. Undefined percentages (including chord RMS
against OT-Linear) are omitted only from that percentage summary, with defined and total counts
reported. Near-zero signed cross-gene components can produce unstable percentages. Sampling SE
describes panel resampling conditional on fixed fits and cohorts; it is not uncertainty across
biological replicates or training seeds.

## Local execution

Use the reviewed CPU environment and a C++17 compiler. Set roots to the corresponding private
storage on other machines. Run one stage at a time from the checkout root.

```bash
export AXOLOTL_REVISION="$(git rev-parse HEAD)"
if test -n "$(git status --porcelain)"; then export AXOLOTL_DIRTY=dirty; else export AXOLOTL_DIRTY=clean; fi
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py="$HOME/.local/share/axolotl/macos-arm64-core/venv/bin/python"
root="$HOME/axolotl-results"
parent="$root/experiment-1-molecular-fidelity-dev-01"
out="$root/experiment-2-copula-mechanisms-dev-01"
mod=axolotl.experiments.copula_mechanisms.pipeline
args=(--root "$root" --parent "$parent" --output "$out" --config "$PWD/experiments/copula_mechanisms/development.json")
"$py" -B -m "$mod" validate "${args[@]}"
"$py" -B -m "$mod" generate "${args[@]}"
"$py" -B -m "$mod" metrics "${args[@]}"
"$py" -B -m "$mod" calibrate "${args[@]}"
"$py" -B -m "$mod" aggregate "${args[@]}"
```

Each stage needs a fresh stage directory. Success requires exit code zero and complete.json.
Keep receipts and the referenced parent artifacts. Stop on any hash, identity, CDF-domain,
checkpoint, historical replay or numerical failure. Preserve partial output for diagnosis.
The sibling package leaves the frozen Experiment 1 source directory and receipts intact.

- **validate** checks external development inputs, selected checkpoint, parent bindings,
  reused populations, molecular identities and draws. It writes the gene order and programme indices.
- **generate** writes raw float64 matrices for the three missing constructions, compiler provenance
  and replay maxima. The first three archived panels must agree feature-wise within 1e-5
  endpoint-scaled units for Rank-Copula and 1e-6 for the anchored models. Rank CDFs use all
  15,050 weighted edges before sampling. Frozen native source is compiled locally. Two reusable
  populations remain in their original Experiment 1 paths.
- **metrics** writes scalar and programme tables, per-gene W1, per-configuration RMS and
  gene-pair statistics. The original three panels also check available archived pooled midpoint
  marginal W1 for OT-Linear, update 8 and both anchored methods (absolute tolerance 1e-8).
- **calibrate** preserves the original scalar W1 and variance measurements and adds covariance,
  correlation and programme measurements. Calibration has no synthetic edge assignments.
- **aggregate** writes summary.csv, paired.csv (by seed) and paired-summary.csv. Reading these
  tables or producing figures later requires no model execution.

The seed–mode covariance NPY files store the **upper triangle including the diagonal**, in
NumPy triu_indices order along validate/genes.npy. The Boolean pair masks use the same packing
and exclude the diagonal. Covariances and their diagonals suffice to regenerate Pearson
coefficients, signed pair residuals and their MAE. Keep parent draws to recover edge IDs,
donors, reference membership and weighting.

**Resources.** Thirty new molecular panels require about 1.22 GB. Each packed float64 covariance
requires about 24.7 MB. The 180 method/reference and 400 calibration query/reference matrices
require about 14.3 GB combined, plus masks, summaries and provenance. Allow at least 20 GB free.
A dense 2,484-square work matrix occupies about 49 MB; several coexist in the method comparison.
Full-scale peak memory and elapsed time are unmeasured. The 100-panel full-feature covariance
calibration and all-edge native CDFs can be substantial CPU workloads. Stage receipts record
actual elapsed time. No figure or training stage is provided.
