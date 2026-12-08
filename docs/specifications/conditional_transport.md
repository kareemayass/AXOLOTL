# Conditional molecular and latent transport objectives

For each continuum position, supply its source population and the selected healthy reference to `ConditionalTransport.fit(source, target, solver=..., cost_function=...)`. Each call solves an independent population problem on the supplied latent coordinates. Reference selection, costs, masses and regularization belong to the experiment. The existing [global OT solvers](optimal_transport.md) use uniform balanced masses. To evaluate another weighting, bind an existing validated joint plan with `ConditionalTransport(source, target, plan)`. A nearest-target control accepts an explicit cost matrix and source masses and resolves ties by the first reference position. Target occupancy may be unequal.

Given a joint plan P, let aᵢ be its actual row sum and Wᵢⱼ = Pᵢⱼ/aᵢ. Every represented source must have positive mass. The wrapper retains the complete original coupling, its original position maps, and its paired molecular and latent populations. Treat those tensors as read-only. `destinations(i)` uses a local plan row and returns original target positions and conditional probabilities for all positive-mass destinations. Index the reference's observations, q and z with the same positions to recover individual endpoints. Sparse plans stay sparse.

In local source-row order, the expected destinations are WQ and WZ, where the target has paired rows Q and Z. The displacement vectors subtract the corresponding mapped source rows. Computing WZ directly preserves the distinction from F(WQ) for nonlinear encoders. Molecular differences use original aggregate units and latent differences use original latent-coordinate units.

For an initial-plan control, call `initial.with_fixed_correspondence(new_source)` with identical ordered source identities. This reuses the original joint correspondence as source configurations change. A later paired intervention comparison would hold the **chosen position's** law fixed for its before-and-after comparison, even when that law was independently refitted along the continuum.

For a common ordered healthy reference and aligned sources, the change in molecular displacement equals (q_previous − q_current) + (W_current Q − W_previous Q). The second term vanishes for fixed correspondence. Individual destinations, conditional means and their displacements have distinct interpretations.

## Bounded historical replay

The [replay configuration](../../replay/conditional_transport.json) preserves the settings for the first optimized panel. The archived producer uses POT's exact solver and a position-specific entropy coefficient equal to one quarter of the current balanced optimal squared cost. The other laws are the fixed initial exact plan and nearest matching. The regression checks all nine positions, both objective spaces, joint probabilities, marginals and the change decomposition against the pinned external arrays. The absolute tolerance is a software replay criterion. A verified core wheel with the original private result bundles is sufficient.

```sh
"$core" -B scripts/check_conditional_transport.py --results "$results"
```
