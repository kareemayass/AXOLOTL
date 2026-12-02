# ODE integration specification

Given a field `v(t, z)` and population `z0`, reconstruct the solution to
`dz/dt = v(t, z)` with `z(0) = z0`. Time is dimensionless and normalized.
Velocities are latent-coordinate units per unit normalized time.

## API and tensor contract

`integrate(vector_field=..., initial_states=..., times=..., solver=...,
batch_size=...)` returns an `IntegrationResult`. Its `states` have
shape `(T, N, d)` and its `times` are a detached copy of the requested
`(T,)` grid. Inputs are finite nonempty dense float32 or float64 tensors
with a common dtype and device. Initial states have shape `(N, d)`.
The grid starts at zero and must strictly increase within `[0, 1]`.
A one-point grid returns the initial state with zero evaluations.

The field receives a scalar time and a state tensor `(B, d)`, and must
return finite velocities of the same shape, dtype and device. Integrations
run under `no_grad`. A PyTorch module is temporarily put in evaluation
mode and every submodule's original mode is restored, including on failure.
Fields must treat their inputs and model state as read-only. The integrator
does not update parameters, buffers or existing gradients. An invalid
velocity or numerical failure raises an error, without partial results
or a fallback solve. Result storage belongs to the caller.

## Numerical backend

The approved backend is the MIT-licensed torchdiffeq 0.2.5 universal wheel.
Its SHA-256 is
`aa1db4bed13bd04952f28a53cdf4336d1ab60417c1d9698d7a239fec1cf2bcf8`.
The pinned implementation was inspected for adaptive initial probes,
stage-time perturbations, terminal step handling and fixed-grid interpolation.
[Source](https://github.com/rtqichen/torchdiffeq) ·
[PyPI release](https://pypi.org/project/torchdiffeq/0.2.5/)

- `Dopri5Config(rtol, atol, max_internal_steps)` selects adaptive
  Dormand–Prince 5(4). The budget counts all trials per population batch,
  including rejected trials. Passing the terminal requested time as
  `first_step` bypasses the backend's automatic exploratory probe, which
  can occur beyond the valid time domain. Passing that same time as
  `step_t` caps subsequent adaptive trials at the terminal boundary.
  Adaptive rejection and step selection otherwise remain backend-owned.
  Intermediate outputs use the backend's quartic dense interpolant. The
  field wrapper rejects out-of-domain times without clamping.
- `RK4Config(step_size)` selects the backend's fourth-order 3/8-rule
  Runge–Kutta formula. The explicit fixed internal step is independent
  of requested output times. The terminal step may be shorter. The
  backend linearly interpolates requests between internal nodes, so
  off-grid output accuracy can be limited by interpolation even when
  the internal stepping formula is fourth order.

## Population batching and diagnostics

`batch_size=None` integrates the full population at once. A positive
integer sets the effective maximum batch size, with a final partial batch
when needed. Results preserve the original population order. Adaptive
integration shares trial steps across a batch and uses a root-mean-square
error norm over the state tensor. Changing the batch size can change
results, and tolerances do not guarantee a per-cell error bound.

Diagnostics include solver configuration, effective batch sizes, field
evaluations per batch and in total, equivalent cell evaluations, elapsed
wall time, dtype, device and backend version. Requested times are recorded
in the result. A batch evaluation is one field call, even if it contains
many cells. Equivalent cell evaluations weight each call by batch size.
Timing synchronizes CUDA and MPS devices before and after integration.
Those execution paths remain unvalidated.

Results occupy O(TNd) memory. Multi-batch assembly uses a single output
allocation and one temporary batch result O(TBd). Solver stage tensors
add O(Bd) work space, and the fixed internal time grid adds storage
proportional to the number of internal nodes. Runtime is driven by field
evaluation count, field cost per batch, and output construction. No
trajectories or diagnostics are written automatically.

## Synthetic CPU verification

Maximum absolute coordinate errors on a five-time grid were 0, 1.15e-14
and 1.61e-9 for DOPRI5 on constant, time-dependent and state-dependent
fields respectively (7, 7 and 79 field calls). RK4 errors were 1.15e-14,
8.88e-16 and 8.41e-11 (400 calls per field). These RK4 requests happened
to align with the internal step. A separate off-grid exponential fixture
showed improved maximum error with tighter DOPRI5 tolerances
(3.48e-3 to 3.77e-7, 7 to 67 calls) and smaller RK4 steps (2.70e-2 to
4.97e-4, 20 to 160 calls). Batch sizes one and two agreed with a full
five-cell solve to 3.14e-10 for DOPRI5 and exactly for RK4 in the
batch-consistency fixture.

The integration check reconstructs a single synthetic semicircle path from a
fitted field. The [flow-matching specification](metric_flow_matching.md#synthetic-verification-and-limitations)
reports the velocity regression check separately. In the reconstruction check,
both methods gave mean, maximum and terminal L2 errors of approximately
5.61e-4, 1.21e-3 and 9.93e-4 against the conditional path. The maximum
between-solver L2 difference was 2.55e-8 (109 DOPRI5 and 800 RK4 calls).
The much smaller solver difference is consistent with field approximation
dominating this fixture. It is not an independent bound on integration error.

These fixtures establish software behavior. Recovery of a target population
distribution, GPU/HPC, real-population scale, biological validity and suitable
IPF tolerances, RK4 step size and batch size remain to be evaluated separately.
