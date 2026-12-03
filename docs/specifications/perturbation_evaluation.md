# Perturbation evaluation specification

Module 8 separates response agreement, intervention distinguishability and
target recovery. The routines accept caller-supplied forward and inverse
methods, ordered tensors and independent reference annotations. The same
tools apply to synthetic, pharmacological and genetic perturbation benchmarks.
The [research design](research_design.md) records the experimental scope.

## Tensor interfaces

Import the interfaces from `axolotl.perturbation_evaluation`. Use dense, finite
float32 or float64 tensors. Expression and model expression outputs are
nonnegative. Preserve ordered identifiers exactly, including case.

| Input | Axes and order |
| --- | --- |
| `ExpressionPopulation(values, gene_ids, cell_ids=None)` | `X` of shape `(N, G)`, genes and optional cell IDs |
| `ResponseVector(values, gene_ids)` | Signed `d` of shape `(G,)` |
| `Intervention(values, target_ids)` | Signed `u` of shape `(K,)` |
| `TargetUniverse(target_ids, gene_ids=None)` | Eligible targets in canonical order, with optional target-to-gene positions specified by gene ID |
| `ResponseMatrix(values, gene_ids, target_ids)` | Signed `R` of shape `(G, K)`, one column per candidate |
| `RankedTargets(target_ids, scores=None)` | An ordered list or scored candidates, possibly a subset of the eligible universe |

`TargetUniverse` defaults to exact target-name matches in the expression
panel. An explicit mapping may include `None` for targets without a modeled
gene. This affects gene-linked diagnostics, while coverage and target
rankings supplied by an inverse method operate on the eligible target axis.
Labeled callback results are checked against the expected axes. Bare tensor
results use the input positional order and require caller verification when
integrating an external model. Treat tensors and identifiers as read-only.

## Forward response and scope

`evaluate_forward(F, population, intervention, recipient_mask=...,
evaluation_mask=...)` evaluates both `F(X, 0)` and `F(X, u)`. Inputs to F
share X's device and dtype. F receives copies of the entire X and u, and
returns full expression with matching shape, dtype and device. Bind any
adjacency, encoders, decoders or network resources to the callable. When
supplying a recipient mask, implement `F(X, u, *, recipient_mask)` and
apply that mask in the intervention. A missing recipient mask means all
rows are eligible. The evaluation mask selects only rows to aggregate.
Context rows remain in both model calls and may influence evaluated rows.

`ForwardResult` retains the absolute predictions, both masks and the
population response. For the evaluation set I, the response is the float64
mean of the paired changes `F(X, u)[i] - F(X, 0)[i]` over `i ∈ I`. An empty
cell evaluation set is an input error. The input X and `F(X, 0)` can also
be compared separately to study baseline reconstruction. The zero-vector
case calls F once and yields exact zero intervention-induced change.

Forward calls use no gradients and restore the training modes of directly
supplied PyTorch modules. A wrapper is responsible for the evaluation mode
and state of any models it binds. For stochastic forward methods, define
the stochastic comparison and RNG handling externally. Repeated intervention
comparisons reuse one baseline for each supplied method and condition.

## Response fidelity

`response_fidelity(predicted, observed, change_threshold=..., ...)` evaluates
the following quantities, with float64 arithmetic and matched ordered genes.

| Metric | Definition on a selected subset |
| --- | --- |
| Pearson | Cosine of mean-centered response vectors |
| Spearman | Pearson on ascending average ranks, with exact ties |
| Cosine | Dot product divided by the product of L2 norms |
| RMSE | L2 norm of the error divided by the square root of the gene count |
| Relative L2 error | `‖predicted − observed‖₂ / ‖observed‖₂` |
| Response magnitude ratio | `‖predicted‖₂ / ‖observed‖₂` |
| Directional agreement | Fraction with equal exact signs (−1, 0 or +1) |

The result always includes all modeled genes. `shared_mask` adds a common
comparison panel and restricts the other subsets when supplied. A separate
`intervened_mask` identifies direct edits for the specific intervention.
`intervened_gene_mask` uses every actually nonzero target, independently of
an inverse model's support threshold. It reports unavailable full mapping as
`None`. An explicit gene mask can be supplied for other model contracts.
The responsive subset has `abs(observed) > change_threshold`, and equality
belongs to the small-change subset. The threshold is finite and nonnegative.
Changes on small-observed-response genes have limited experimental support.
Their fidelity metrics alone do not establish biological error or harm.

An empty gene subset returns a count of zero and `None` with a reason for
every metric. An unavailable intervention mask gives both intervention subsets
an unknown count and metrics with the corresponding reason. Pearson and
Spearman are undefined for constant vectors or fewer than two genes. Cosine
is undefined for either zero norm. Relative L2 error and magnitude ratio
are undefined for zero observed norm. Exact zero agrees with zero in the
sign metric. Relative metrics use no epsilon or fallback. A result outside
the float64 range has its own undefined reason.

## Intervention distinguishability

`signature_diagnostics(R)` reports cosine and absolute cosine matrices over
target columns, plus `defined_pairs` and identities of exact zero columns.
Invalid pairs carry NaN. Mutual coherence is the maximum absolute cosine
over distinct nonzero pairs. Fewer than two nonzero columns leaves it
undefined. Compute descending singular values in the original response units.
Numerical rank counts singular values strictly greater than
`max(rank_atol, rank_rtol * largest_singular_value)`. Default `rank_atol` is
zero and default `rank_rtol` is `max(G, K) * eps(input_dtype)`. The condition
number uses largest over smallest singular value for full column rank. A
nonzero matrix with numerical rank below K has infinite condition number on
the full target space, including wide matrices. The all-zero matrix has
undefined condition number.

`probe_signatures` supplies one signed level per target, sets all other
targets to zero, and uses the same F and zero-intervention output across
probes. It records the levels and realized means. An externally supplied
matrix or a probe matrix diagnoses distinguishability at those conditions.
Nonlinear response signatures, small singular values and high coherence
are evidence about those responses. Global identifiability requires a
separate analysis.

## Target recovery

`evaluate_inverse(H, population, desired, universe=..., reference_targets=...)`
passes only copies of X and d to H. H can return a positional intervention
tensor, a labeled `Intervention`, or `RankedTargets`. Inverse-specific
configuration and differentiation are controlled by H. The evaluator checks
labeled target order. The vector case requires a finite nonnegative
`support_threshold` and uses `abs(u) > support_threshold` for recovery.
Rankings are evaluated directly, without forward predictions.

Report the total known reference count, the represented subset, missing
annotations and coverage. Precision divides hits by recovered count.
Recall divides hits by represented reference count. F1 is twice the hits
divided by the sum of those counts. Any zero denominator gives `None`,
including coverage with no known targets. Predictions must come from the
eligible universe. For real experiments, these metrics describe agreement
with supplied reference annotations. The complement may contain useful
interventions whose biological effects have yet to be established.

Unscored ranking lists have strict supplied order. For a scored list, exact
equal scores share an inclusive rank interval. Eligible target order breaks
tied cutoffs deterministically. Reference targets absent from the list have
no rank. Precision@k uses k slots even when fewer were returned. Recall@k
uses the represented reference count. Enrichment@k divides Precision@k by
the represented-reference fraction in the eligible universe, which is the
expected Precision@k of uniform random selection. Average precision sums
precision at each score threshold times the corresponding recall increment.
Missing positives contribute zero recall. AUROC uses positive/negative rank
comparisons, gives ties half credit and requires a complete ranking and both
classes. Recall, AP and enrichment are undefined without eligible positives.

`synthetic_recovery` compares support and direction independently from
the response. It reports RMSE between absolute intervention magnitudes and
relative L2 error on signed interventions. Direction recovery counts exact
sign matches among true active targets, including missed targets in the
denominator. The shared-support variant uses only overlapping active targets.
A zero denominator is undefined. Optional predicted and observed response
vectors measure separate forward reconstruction. Use the realized response
after effects such as clipping, and record any intentional noise separately.

## Comparison interventions and baselines

`sample_matched_interventions` matches every nonzero source intervention slot
to a distinct eligible alternative. Exclude supplied known target IDs and
active source IDs. Apply absolute tolerances to baseline mean expression and
detection frequency (fraction with `X > 0`) on the supplied population. When
an aligned nonnegative degree vector is supplied, also apply its degree
tolerance. Missing mapped expression for an active or eligible alternative is
an input error. Cardinality and slot magnitudes are exact. Fixed direction
preserves each source sign. Randomized direction samples fair independent
signs from a separate private CPU stream. `reverse_directions` preserves all
target IDs and magnitudes and negates the signed vector.

The sampler uses randomized augmenting-path order over feasible matches.
This is reproducible at fixed configuration and computational environment.
It does not claim uniformity over complete matchings. If no complete
assignment exists, return no samples and report the pool, per-source
candidate counts, maximum matched size and unmatched sources. The sampler
keeps the observed matching differences and every sampled vector.
`evaluate_comparisons` reuses those vectors across the supplied forward
methods, including shared masks, and keeps each response and its metrics.
These are randomized comparison interventions.

`rank_by_expression_change` scores eligible targets using absolute measured
change on their mapped gene. It requires complete feature mapping.
`rank_by_network_degree` uses an aligned externally supplied degree vector.
This exercise identifies those variables as separate baselines. The
expression-change baseline depends on the response supplied to it.
`no_intervention` provides the zero vector for assessing baseline
reconstruction and a zero intervention-induced response.

## Sensitivity and stability

`run_sensitivity` evaluates an external callback once per configuration.
`summarize_stability` also accepts results from an external experiment loop.
Both retain configurations, selected target IDs and per-run results.
Specify the response noise, parameters, population and any intervention
changes externally. No configuration is selected based on scores.
Selection frequency is the count of runs selecting a target divided by
number of runs. Jaccard is the intersection count divided by union count.
Two empty supports have undefined Jaccard, represented as `None` by
`target_jaccard` and NaN with an explicit validity mask in the matrix.

## Synthetic example

The two targets below have identical response signatures. The chosen target
is B and the known synthetic target is A. Their responses agree exactly.

```python
import torch

from axolotl.perturbation_evaluation import (
    ExpressionPopulation,
    Intervention,
    ResponseVector,
    evaluate_forward,
    probe_signatures,
    signature_diagnostics,
    synthetic_recovery,
)

genes = ("gene_a", "gene_b")
population = ExpressionPopulation(torch.tensor([[0.5, 1.0]]), genes)
true = Intervention(torch.tensor([1.0, 0.0]), genes)
recovered = Intervention(torch.tensor([0.0, 1.0]), genes)


def forward(x, u):
    return x + torch.stack((u.new_zeros(()), u.sum()))


prediction = evaluate_forward(forward, population, recovered)
diagnostics = signature_diagnostics(
    probe_signatures(forward, population, Intervention(torch.ones(2), genes))
)
result = synthetic_recovery(
    true,
    recovered,
    support_threshold=0.0,
    observed_response=ResponseVector(torch.tensor([0.0, 1.0]), genes),
    predicted_response=prediction.response,
    change_threshold=0.0,
)
assert result.response.all_genes.relative_l2_error == 0.0
assert result.support.f1 == 0.0
assert diagnostics.mutual_coherence == 1.0 and diagnostics.rank_deficient
```

See the [validation report](../../tests/perturbation_evaluation_validation.md)
for analytical and representative-size software evidence. Experimental
fidelity requires separately authorized, data-specific evaluation.
