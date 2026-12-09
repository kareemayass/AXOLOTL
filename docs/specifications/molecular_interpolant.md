# Continuous conditional molecular interpolant

`axolotl.molecular.interpolant.MolecularInterpolant` takes a positive molecular
feature scale and the existing MLP configuration, whose dimension here is the
number of ordered molecular features. Inputs are nonnegative row-aligned
molecular endpoints and one scalar parameter in [0,1] per pair. Callers retain
observation and feature identities. The residual MLP consumes both standardized
endpoints and time. Its output layer starts at zero.

With scale S, residual φ and w=t(1−t), the preactivation is
x=(1−t)a+tb+wSφ. Interior coordinates are τ softplus(x/τ), τ=εwS
(elementwise), with exact endpoints and one-sided time derivatives there.
`position_and_velocity` returns q and ∂q/∂t. `encoded_state` additionally
returns F(q) and J_F(q)∂q/∂t through differentiable Jacobian-vector products.
The caller supplies a frozen row-wise encoder. Exact straight interpolation
uses the unsmoothed line. For zero residual the standardized smoothing error
per feature is at most ε log(2)/4. Molecular coordinates can exceed the
endpoint range. Generated excursions describe the fitted interpolant.

The feasibility objective averages instantaneous latent and standardized
molecular squared speeds over uniformly sampled times and coupling-sampled
endpoint pairs. Each term is divided by its own pair-specific integrated
straight energy, using the same latent metric for its numerator and denominator.
The experiment records the metric, scale, pair partition, quadrature, seeds,
optimizer and checkpoints externally.

Use the [weighted population interface](weighted_molecular_paths.md) to sample
paired row positions from an aligned joint law. For each draw, gather the
straight integrals for that same edge. Estimate them with the
[continuous evaluator](molecular_paths.md) and check convergence before caching.
Independent evaluation should use a separately refined rule and report
unresolved discrepancies. The following single-pair example exercises the
training interface on synthetic coordinates.

```python
import torch
from axolotl.conditional_interpolant import InterpolantConfig
from axolotl.geometry import EuclideanGeometry
from axolotl.molecular.energy import integrate_energy, straight_state
from axolotl.molecular.interpolant import MolecularInterpolant
from axolotl.molecular.objective import sampled_objective

a = torch.tensor([[0., 1.]], dtype=torch.float64)
b = torch.tensor([[2., 1.]], dtype=a.dtype)
s = torch.ones_like(a[0])
metric = EuclideanGeometry()
model = MolecularInterpolant(s, InterpolantConfig(latent_dim=2, hidden_dims=(8,), seed=1),
                             epsilon=1e-3)
with torch.no_grad():
    baseline = integrate_energy(straight_state, a, b, torch.square, metric, s,
                                order=3, panels=2)
loss = sampled_objective(model, a.new_tensor([0.25]), a, b, torch.square, metric,
                         baseline, molecular_weight=1.)
loss.backward()
```

The archived architecture, smoothing coefficient and training budget are
feasibility settings. See the [experiment record](../reproducibility/shared_molecular_interpolant.md).
