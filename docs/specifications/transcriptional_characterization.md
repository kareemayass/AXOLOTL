# Transcriptional characterization specification

Summarize expected expression along ordered cellular trajectories. Supply
`SegmentationResult.boundary_states` from [trajectory segmentation](trajectory_segmentation.md)
or an equivalent tensor. The [research design](research_design.md) uses the
mean signed change as the target for future unweighted sparse inverse
intervention optimization.

## Public interface and tensor contract

`axolotl.transcriptional_characterization.characterize_transcription` accepts
`boundary_states` and keyword arguments `decoder`, `pseudocount`,
`change_threshold`, `batch_size=256` and `retain_individual=False`. It returns a
`CharacterizationResult` that also records `pseudocount` and `change_threshold`.

Boundary states have shape `(S+1, N, D)` for `S >= 1` segments, `N >= 1` cells
and `D >= 1` latent coordinates. At every boundary, a population index must
refer to the same cellular trajectory. Inputs are finite, dense tensors in
`float32` or `float64`. The caller establishes cell identities and order.

The decoder is a deterministic, row-wise callable or PyTorch module. It maps
each latent batch `(B, D)` to a dense batch `(B, G)` of finite, nonnegative
conditional expected gene expression with the same dtype and device.
Keep `G >= 1` and gene order fixed across calls. The decoder determines the
expression scale and is responsible for converting any model output heads or
distribution parameters to expected expression before returning. The return
value represents a conditional expectation. It cannot be a sampled observation
or a latent sample.

Decode individual cells before aggregation. For a nonlinear decoder the
expected expression of the mean latent state generally differs from the
mean of the individually decoded expected expressions. The module preserves
the supplied scale and applies no normalization or standardization.

## Statistics

Let `x[i,s,g]` be the expected expression for cell `i`, boundary `s` and
gene `g`. Let `μ[s,g] = sum_i x[i,s,g] / N` and, for `s = 1,…,S`,
`δ[i,s,g] = x[i,s,g] - x[i,s-1,g]` and `d[s,g] = sum_i δ[i,s,g] / N`.
The result uses segment index `s-1` for the change ending at boundary `s`.

| Result field | Shape | Definition |
| --- | --- | --- |
| `mean_boundary_expression` | `(S+1, G)` | `μ[s,g]` |
| `boundary_expression_std` | `(S+1, G)` | `sqrt(sum_i (x[i,s,g] - μ[s,g])² / N)` |
| `mean_expression_change` | `(S, G)` | `d[s,g]`, the signed additive target in decoder units |
| `expression_change_std` | `(S, G)` | `sqrt(sum_i (δ[i,s,g] - d[s,g])² / N)` |
| `log2_fold_change` | `(S, G)` | `log₂(μ[s,g] + ε) - log₂(μ[s-1,g] + ε)` |
| `increased_fraction` | `(S, G)` | Fraction of cells with `δ[i,s,g] > τ` |
| `decreased_fraction` | `(S, G)` | Fraction of cells with `δ[i,s,g] < -τ` |
| `negligible_fraction` | `(S, G)` | Fraction of cells with `abs(δ[i,s,g]) <= τ` |
| `directional_agreement` | `(S, G)` | Increased fraction if `d[s,g] > τ`, decreased fraction if `d[s,g] < -τ`, negligible fraction otherwise |
| `individual_expression` | Optional `(S+1, N, G)` | `x[i,s,g]` in `(boundary, cell, gene)` order |

Both standard deviations use the population denominator `N` and are zero
for a single cell. They describe heterogeneity of expected expression or its
paired changes across cells. Uncertainty in the decoder's observation
distribution is a separate quantity. The change standard deviation depends
on pairing even when the boundary means and standard deviations remain equal.

Supply a finite positive pseudocount `ε` and a finite nonnegative threshold
`τ`, both in decoder expression units. Use `ε` only for the fold change of
population means. Use `τ` only for fractions and agreement, with equality
in the negligible category for both individual and mean changes. Fractions sum
to one to numerical precision. The signed target retains increases and
decreases without thresholding, clipping or gene weighting. No biological
defaults are specified for `ε` or `τ`.

## Computation and validation

Process up to `batch_size` cells at once, including a shorter final batch.
Set `batch_size=None` to use all cells in each call. Visit all boundaries
for the same cell batch before advancing to the next batch. Decode each cell
once at each boundary and reuse the previous decoded batch for paired changes.
The working storage for expression and aggregation is `O(BG + SG)` beyond
the supplied trajectory states and the decoder's own workspace. Latent
input copies cost `O(BD)`. Optional profile retention adds `O((S+1)NG)`.
Individual changes can be reconstructed with `individual_expression.diff(dim=0)`.

Compute paired changes and sums in float64. Use centered offsets and Chan's
formula to combine population variances. Power-of-two scaling keeps the squared
offsets within range across expression magnitudes. Count directional categories
as integers and classify mean change at accumulation precision. Compute fold
change using a difference of stable pseudocount-adjusted logarithms and use
`log1p` for close ratios. Return summary tensors in the input dtype and
on the input device. Batch equivalence is numerical, with rounding possible
at floating-point precision and in comparisons near the threshold. Reject
nonfinite summaries if arithmetic exceeds the supported numerical range.

Run with gradients disabled and temporarily put PyTorch decoders in evaluation
mode, restoring each submodule's original mode even on failure. Decoders must
treat their parameters, buffers and gradients as read-only. Reject invalid
states, configuration, decoded shapes, dtype, device and expression values.
CPU float32 and float64 are covered by synthetic tests. Biological use requires
a separately validated decoder and experimental configuration.

## Synthetic example

```python
import torch

from axolotl.transcriptional_characterization import characterize_transcription

states = torch.tensor([[[0.0], [2.0]], [[1.0], [3.0]]])
result = characterize_transcription(
    states,
    decoder=torch.square,
    pseudocount=1.0,
    change_threshold=1.0,
    batch_size=1,
)
print(result.mean_expression_change)  # tensor([[3.]]) from paired changes 1 and 5.
print(result.directional_agreement)   # tensor([[0.5000]]) at the synthetic threshold.
```
