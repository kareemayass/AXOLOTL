# Experiment 1. Molecular fidelity at the development midpoint

## Question and comparison

Compare cross-sectional molecular populations at local interpolation parameter 0.5 between mild
and advanced IPF alveolar fibroblasts. The reference contains 7,363 eligible intermediate cells
from five donors. The endpoint pools contain 8,632 mild and 6,419 advanced cells. Eligibility
requires the archived intact contributor convention (degree 25). Each endpoint gives equal mass to
each donor and divides that mass equally among its cells. The positive entries of the balanced
squared-Euclidean OT coupling in recomputed encoder coordinates give 15,050 weighted edges.

| Figure label | Frozen construction |
|---|---|
| Mixture | Equal-probability choice between independent donor-balanced endpoint draws |
| OT-Linear | Arithmetic midpoint of each sampled B2 molecular edge |
| OT-Euclidean | Development M1, selected training step 8,192 |
| OT-Riemannian | Development M2, selected training step 8,192 |
| Dep-Copula | Update 8 of the frozen compact triangular, shared-centre production fit |

M1 and M2 use the same conditional molecular network. Their training objectives combine
standardized molecular squared speed with encoder-induced latent squared speed, using Euclidean
and fitted RBF geometry respectively. Each term uses its own straight-path normalization.
The RBF fit used the mild and advanced endpoint coordinates. Checkpoint selection used reserved
B2 endpoint pairs. Both fits used a single training seed. The earlier adjacent-grade shared
RBF network had intermediate endpoints in training and selection and is ineligible here.

Dep-Copula uses the same endpoints, edges, weights, ordering and progress, with its own frozen
endpoint quantiles and fixed edge-by-gene auxiliary draws. Quantile interpolation and the induced
rank dependence are evaluated together. An observed difference between constructions cannot
isolate the causal effect of dependence regularization. The historical encoder saw all grades,
and development observations informed earlier method appraisal. This benchmark describes fidelity
conditional on that representation and development history. All estimates use the original
2,484 graph-aggregate features. Totals have aggregate-expression units.

## Draws and measurements

Ten seeds 521209–521218 each draw 2,048 configurations with replacement. Coupled methods share
edge ordinals. Mixture keeps its archived independent endpoint draw sequence. Each method shares
the same donor-balanced reference draw (seed plus 100). The first three seeds replay historical
panels. New copula draws index the same fixed molecular field. The empirical CDF and smoothing
operate across **all** edges before selecting observations. No new fit or auxiliary realization
is required. Local progress is an interpolation coordinate.

Let X and Y be equally sampled generated and observed matrices (configuration by gene), and S
the frozen endpoint scale. S is the reliability-corrected donor-balanced endpoint SD with the
historical lower-median positive SD floor. For A=X/S and B=Y/S:

- Gene W1 is the mean absolute difference between separately sorted columns of A and B, averaged
  equally over genes. Each gene's value is retained.
- Variance recovery is the sum of per-gene population variances of A divided by that of B. A
  constant feature contributes zero. Zero reference total variance is an error.
- Total-expression W1 uses the raw row sums of X and Y. Sparsity W1 uses each row's fraction of
  exactly zero raw features. Both use the equal-sample sorted empirical estimator.
- Energy is twice the mean cross-sample Euclidean distance minus both within-sample means.
  The V-statistic includes zero diagonal distances and uses the square of each sample size as
  its within-sample denominator. No square root is applied to the resulting statistic.

The table gives seed means, sample SDs and Monte Carlo standard errors. Paired differences use
the same seeds for both methods and are signed first method minus comparator. Interpret variance
ratios relative to one. Seed variation describes population resampling conditional on fixed
cohorts, coupling, coefficients and auxiliary draws. It does not estimate donor or training uncertainty.

Primary calibration uses 100 pooled intermediate comparisons (query seeds 524000–524099).
Each reference draw excludes its focal observations from the query pool, which is then rebalanced
by donor. Distinct focal cells may share graph contributors. The historical graph-overlap table
covers the historical panels only. Donor sensitivity uses the five focal-donor reference panels
with disjoint-donor queries, each at the original three seeds. Pooled and donor-held-out estimates
are reported separately. Calibration quantiles are descriptive.

Contraction reuses the historical disjoint draws, fixed reference and donor-weighted mean of the
entire admissible query pool. The transformation is μ + α(X−μ), for α in
{1, 0.9, √0.4988, 0.5}. The retained variance is α². The forward and reverse 15-neighbour mean
Euclidean distances in standardized molecular space give support and coverage P50/P90.
An improvement in support under contraction alone does not establish molecular fidelity.

## Execution

From the checkout root in Bash or zsh, use the reviewed CPU interpreter and a C++17 compiler.
The macOS core profile uses a separate existing Matplotlib environment for figures. On Linux
with the reviewed scientific and plotting dependencies, set PLOT_PY to the same interpreter as PY.

```bash
export AXOLOTL_RESULTS="$HOME/axolotl-results"
export AXOLOTL_REVISION="$(git rev-parse HEAD)"
if test -n "$(git status --porcelain)"; then export AXOLOTL_DIRTY=dirty; else export AXOLOTL_DIRTY=clean; fi
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="$HOME/.local/share/axolotl/macos-arm64-core/venv/bin/python"
PLOT_PY="$HOME/.venvs/axolotl-feasibility-20261120/bin/python"
cfg="$PWD/experiments/molecular_fidelity/development.json"
out="$AXOLOTL_RESULTS/experiment-1-molecular-fidelity-dev-01"
args=(--config "$cfg" --root "$AXOLOTL_RESULTS" --output "$out")
module=axolotl.experiments.molecular_fidelity.pipeline
"$PY" -B -m "$module" validate "${args[@]}"
"$PY" -B -m "$module" generate "${args[@]}"
"$PY" -B -m "$module" metrics "${args[@]}"
"$PY" -B -m "$module" calibrate "${args[@]}"
"$PY" -B -m "$module" contraction "${args[@]}"
"$PY" -B -m "$module" aggregate "${args[@]}"
"$PLOT_PY" -B -m "$module" figures "${args[@]}"
```

Each stage creates a new subdirectory. Its completion receipt identifies source and configuration,
inputs or prior-stage outputs, platform, versions, thread settings, command and timestamps.
A failed stage has no completion receipt. Preserve its directory under a different name before
retrying that stage. Replotting uses the completed tables and per-feature arrays. Preserve the exact
checkout and environment lock used along with the private output directory.

The configuration pins the weighted-landscape, withheld-development, contraction-control and
copula-production inputs. Population generation loads numeric NPZ arrays with pickle disabled.
It builds the packaged forward CDF for the host and records the source, compiler and library
fingerprint. Replaying the first three copula panels must satisfy the historical 1e-5
endpoint-scaled, per-feature bound. Historical energy and variance checks for the first four
comparators and the archived contraction controls use absolute tolerance 1e-8.

| Output directory | Contents |
|---|---|
| validate | Frozen configuration, ordered genes, archived graph-overlap evidence |
| generate | Five raw float64 populations per seed, matched draws, native build record |
| metrics | Seed scores, ordered gene W1 and variances, raw cell totals and sparsities |
| calibrate | Pooled real-versus-real scores and exact query/reference draws |
| contraction | Per-panel scores across the four fixed contractions |
| aggregate | Benchmark, paired effect sizes, pooled and donor calibration tables |
| figures | Six SVG figures and corresponding PNG previews |

Generated molecular matrices require 2,034,892,800 bytes (50 × 2,048 × 2,484 float64 values).
Allow at least 3 GB of **additional** disk space for outputs. A 2,048-square float64 distance
matrix occupies 32 MiB. Validation streams the pre-existing aggregate file, and contraction
temporarily gathers the admissible intermediate query pool. Generation processes one feature over
the edge population at a time for the copula. Runtime depends on native BLAS and CDF performance.
The user-run stages record actual timings. Full-scale runtime and peak memory are unmeasured.

Commit the experiment package, development configuration, tests, this specification and its
README link. Keep molecular arrays, observation mappings, fitted weights, compiled libraries
and output receipts in private external storage.

## Post hoc five-gene total-expression diagnostic

The primary benchmark retains all 2,484 features. A separate diagnostic drops ZG16B, PRH2,
BPIFB2, PRB3 and PRB4 together, following their earlier identification from squared gene-wise
variance error. Each saved query and observed reference draw retains its original multiplicity.
Use all ten method panels and the 100 pooled real-versus-real panels. The diagnostic verifies
parent receipts, consumed artifacts, feature identities and reference eligibility, and must
reproduce every archived full-feature total W1 before issuing a completion receipt.

For each matched draw, the signed gap is mean query total minus mean reference total, in raw
aggregate units. Each omitted gene contributes its query-minus-reference mean. Their sum plus
the retained-feature gap equals the full gap up to floating-point arithmetic. The percentage
of the signed gap can be negative, exceed 100%, or be unstable near cancellation. W1 is
recomputed from sorted row totals on each feature set. Its signed change is reduced minus full.
The absolute change and the percentage relative to full W1 are also retained. These W1 changes
measure sensitivity to joint exclusion; they do not decompose additively by gene. Zero
denominators give undefined percentages. The summary reports defined counts, replicate means,
sample SDs and Monte Carlo standard errors. Percent summaries average defined replicate
percentages. Calibration variability describes repeated sampling of the same observed cohort.

From the same shell setup as Experiment 1, run:

```bash
diag="$AXOLOTL_RESULTS/experiment-1-total-expression-five-gene-diagnostic-01"
mod=axolotl.experiments.total_expression_exclusion
"$PY" -B -m "$mod" compute --config "$cfg" --root "$AXOLOTL_RESULTS" --run "$out" --output "$diag"
"$PLOT_PY" -B -m "$mod" plot --output "$diag"
```

Use the original numerical environment for computation. Keep the new directory outside the
parent run. Retain paired.csv, summary.csv, totals.npz (seed by configuration, seed order from
the parent config), complete.json and figures/. Each plot panel pools equally sized replicates
into query and reference empirical CDFs with shared axes. These repeated draws provide no new
independent donors. Stop on a fingerprint or full-W1 replay failure and preserve the partial
directory. Plotting uses only the verified diagnostic totals.
