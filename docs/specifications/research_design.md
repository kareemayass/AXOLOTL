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

## Population correspondence for restored couplings

The experiment layer must preserve and verify the mapping from restored OT
positional indices to the original ordered cellular populations before
gathering endpoints. Future experiment artifacts must retain or verify the
ordered source and target cell identifiers, population membership and ordering
fingerprints, latent representation identity and coordinate fingerprints, and
dataset provenance. Reuse existing fingerprinting infrastructure where
applicable. The core OT and interpolant modules operate on tensors and
positions, leaving these checks to the future experiment layer.

## Pipeline

1. Latent representation
2. Geometry
3. Optimal Transport
4. Conditional interpolant learning
5. Metric Flow Matching
6. Trajectory segmentation
7. Transcriptional characterization
8. Gene modulation operator
9. Sparse inverse intervention optimization
10. Compound discovery and evaluation

The pipeline describes the research direction. Implementation of the
downstream stages and approval of their methods are separate tasks.
