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

These choices belong to experiment configuration. The specific latent
representation, solver settings for IPF, any use of minibatch coupling and
the identity evaluation protocol require separate resolution. Scientific
evaluation follows implementation and software validation.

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

## Population trajectory segmentation

Characterize movement in both OT-CFM and MFM using the same fitted RBF
geometry. Segment each population trajectory by equal increments of its
mean geometric arc length, with shared boundary times within each
population. Select trajectory sampling resolution and segment count
empirically before the research-scale run.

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
