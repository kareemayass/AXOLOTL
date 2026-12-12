# AXOLOTL research design

AXOLOTL investigates whether continuous cellular trajectories can guide
inverse therapeutic discovery in single-cell latent spaces.

## Approved initial comparison

- Fit RBF geometry to all observed cell types across all four fibrosis grades
  in UNAGI's modeled population.
- Use advanced-IPF alveolar fibroblasts as source endpoints and
  healthy-control alveolar fibroblasts as target endpoints.
- Evaluate preservation of fibroblast identity separately from trajectory
  optimization. Identity preservation is an evaluation outcome.
- Reuse the same squared Euclidean OT coupling for Euclidean and Riemannian
  interpolation to isolate the contribution of interpolation geometry.
  Global OT is the intended initial strategy, subject to feasibility.

The original IPF latent-space trajectory pilot used the released UNAGI `obsm/z` coordinates.
Split 90% training and 10% held-out cells, jointly stratified by disease
grade and cell type. Donor identifiers remain metadata and play no role in
partition membership. Fit geometry on the training partition across all
modeled cell types and grades. Fit the training coupling only on eligible
training alveolar fibroblasts. The holdout evaluates AXOLOTL within the
released representation and provides a cell-level comparison.

The comparison also includes OT linear interpolation. Its separate held-out
coupling accesses healthy cells directly. Reserve disjoint healthy scoring
cells where feasible and disclose construction and reference sample sizes.
Use the same advanced-IPF initialization cells in all three arms. Exclude
those cells and the linear construction targets from common evaluation
references. [Trajectory evaluation](trajectory_evaluation.md) defines the
diagnostics and the reference protocol.

## Controlled velocity-field comparison

| Component | OT-CFM | MFM |
| --- | --- | --- |
| Endpoint populations | Identical | Identical |
| OT cost | Squared Euclidean | Squared Euclidean |
| OT coupling | Shared | Shared |
| Conditional interpolant | Linear | Learned RBF geodesic |
| Velocity regression | Euclidean | Euclidean |
| Velocity network architecture | Identical | Identical |
| Initialization seed | Identical | Identical |
| Training configuration | Identical | Identical |
| Endpoint-time sampling streams | Identical | Identical |

The comparison isolates the contribution of geometry-aware conditional
interpolation within the controlled design. Optional Riemannian velocity
regression is available for a possible future ablation. Regression loss
measures fit to the supplied conditional supervision. Scientific evaluation
of trajectories is separate.

## Population correspondence for restored couplings

The experiment layer must preserve and verify the mapping from restored OT
positional indices to the original ordered cellular populations before
gathering endpoints. Future experiment artifacts must retain or verify the
ordered source and target cell identifiers, population membership and ordering
fingerprints, latent representation identity and coordinate fingerprints, and
dataset provenance. Experiment records also need source and retrieval identity,
applicable data and checkpoint terms, human-data use permissions, artifact
sizes and checksums, exact model configuration and preprocessing, and
checkpoint verification and authorization status. Use a versioned ordered-identifier fingerprint when
implementing those checks in the future experiment layer. The core OT and
interpolant modules operate on tensors and positions.

## ODE sensitivity before IPF integration

Before choosing IPF integration settings, assess sensitivity of trajectory
outputs to adaptive solver tolerances, fixed internal step size and
population batch size. Record the output grid and numerical diagnostics
with the experiment provenance. Solver agreement and scientific trajectory
evaluation are separate checks.

## Population trajectory progress and segmentation

The original pilot evaluated all three methods at equally spaced normalized
population-mean geometric progress using the same fitted RBF. A bounded
convergence comparison informed the sampled time resolution. The evaluation
grid was independent of intervention segmentation.

Characterize movement in both OT-CFM and MFM using the same fitted RBF
geometry. Segment each population trajectory by equal increments of its
mean geometric arc length, with shared boundary times within each
population. Select trajectory sampling resolution and segment count
empirically before the research-scale run.

Once the verified decoder is available, start adaptive intervention
segmentation from 20 equal geometric arc-length segments. Compare adjacent
segments using cosine similarity of signed population-mean additive changes
and the magnitude of change per unit of geometric length. After a merge,
recompute the characterization from the outer boundary states and reassess
the neighbouring segments. Retain the original boundaries and summaries
along with the merge history. Thresholds, ordering, safeguards against
over-merging and negligible-response handling need review after inspection
of actual decoded distributions. Freeze segmentation before inverse
optimization.

## Transcriptional characterization and intervention targets

Decode conditional expected expression for each cell at every segment
boundary, preserving cell correspondence and decoder gene order. The
future inverse optimization target for a segment is the population mean
of the paired signed additive expression changes in decoder units. The
initial objective is unweighted. Heterogeneity, pseudocount-adjusted
log₂ fold change and directional consistency are descriptive statistics
that may inform separately controlled weighting ablations.

The [core module](transcriptional_characterization.md) accepts an explicit
expected-expression decoder, pseudocount and meaningful-change threshold.
UNAGI decoder integration and selection of the pseudocount and threshold
for the experimental expression scale remain open. The descriptive
statistics carry no hypothesis tests or conclusions about therapeutic effects.

## Perturbation evaluation

Module 8 evaluates supplied forward and inverse methods through separate
response, distinguishability and recovery diagnostics. The planned PCLS
benchmark uses nifedipine and nintedanib and evaluates the two fibrotic
subgroups independently. Expression scale, recipient scope, calibration,
reference-target identity and the evaluation partition must be made explicit
for any experiment. These software checks do not select a perturbation
mechanism or establish biological fidelity. See the
[evaluation specification](perturbation_evaluation.md).

## Pipeline

1. Latent representation
2. Geometry
3. Optimal Transport
4. Conditional interpolant learning
5. Metric Flow Matching
6. ODE integration
7. Trajectory segmentation
8. Transcriptional characterization
9. Gene modulation operator
10. Sparse inverse intervention optimization
11. Compound discovery and evaluation

The pipeline describes the research direction. Implementation of the
downstream stages and approval of their methods are separate tasks.


## Encoder-consistent molecular conditional feasibility

The original per-pair molecular optimizer and its chord-based geometric progress
remain historical replay methods. Independent evaluation on the same saved paths
identified severe energy underestimation on an extreme healthy–mild edge.
Current evaluation uses a molecular velocity, an encoder JVP and the metric at
the encoded molecular configuration.

The accepted shared-interpolant demonstration used donor-balanced adjacent-grade
couplings over 38,185 encoder-consistent alveolar fibroblasts. Cell weighting
remains a supported comparison. Held-out mean pair-normalized RBF energies
(healthy–mild, mild–intermediate, intermediate–advanced) were 0.884, 0.922,
0.910 for Riemannian training and 0.889, 0.907, 0.876 for Euclidean training,
versus 1 for straight interpolation. Both learned models generated transient
molecular excursions. The geometric advantage over the Euclidean control was
mixed. Held-out edge identities may share donors. These feasibility results
do not validate biological dynamics. Molecular marginal flow matching is a
subsequent stage.
