# Metric Flow Matching specification

Metric Flow Matching learns a population velocity field
`v(t, z): [0, 1] × R^d → R^d` from fixed conditional interpolants. At
inference, the field accepts only normalized time and the current latent
state. Velocities are in latent coordinate units per unit normalized time.

## Public API and network

`VelocityField` is the callable PyTorch interface `model(t, z)`.
`MLPVelocityField(VelocityFieldConfig(...), device=..., dtype=...)`
concatenates time followed by the latent coordinates. Time has no coordinate
axis. Its shape broadcasts with `z.shape[:-1]`. For example, `(T, 1)` times
and `(B, d)` states produce `(T, B, d)` velocities. Inputs must be dense,
finite, and match the model's float32 or float64 dtype and device. Time
must lie in the closed unit interval.

The default fully connected layers are `d+1 → 1024 → 1024 → 1024 → d`
with SELU hidden activations. Widths and SELU/SiLU are configurable.
Every affine layer initializes weights and biases uniformly on
`[-1/sqrt(fan_in), 1/sqrt(fan_in)]` using a private device-local generator.
There is no batch normalization or dropout. The same architecture and
initialization seed can be used in both comparison arms.

## Conditional supervision and objective

For each on-the-fly training batch, draw pairs from the supplied fixed OT
coupling and independent uniform times. Gather the ordered endpoints and
evaluate the frozen interpolant's combined position and velocity operation
to obtain `z_t` and `u_t`. The operation runs under `no_grad` with forward
AD intact for learned paths. The resulting supervision is detached.

For residual `e = v(t, z_t) - u_t`, take the mean of
`geometry.squared_norm(z_t, e)` across examples. The default is Euclidean,
so the loss is the mean across examples of the sum across coordinates.
It is d times elementwise MSE and has the same theoretical minimizer.
An optional positive-definite state-dependent geometry weights the same
residual. For isotropic RBF, this gives `||e||² / (h(z_t) + epsilon)`.

At a given time and state, the conditional quadratic objective has
gradient `2 G(z) [v - E(u_t | t, z_t=z)]`. Positive definiteness yields
the conditional mean as the unrestricted optimum for either metric.
Multiple conditional trajectories can share a time and state while
carrying different target velocities. The marginal field approximates
their conditional mean. Metric weighting can still change optimization
and approximation in a finite-capacity model.

## Training and reproducibility

`fit_velocity_field` updates the model in place with Adam and returns
a training report. It reuses the public `TrainingConfig` from conditional
interpolants. Explicit settings are batch size, learning rate, maximum
steps, validation frequency, validation sample count, patience or
`None`, minimum improvement, and seed. The caller supplies read-only
`(population, d)` endpoint tensors and the fixed coupling, with matching
population positions.

The fixed validation sample is generated before optimization and evaluated
through the frozen interpolant exactly once, in chunks. The retained time,
position and target velocity tensors are reused. Validation computes only
the field and supplied geometry's norm on current residuals. The public
Geometry interface does not expose a prepared metric coefficient, so an
alternative geometry evaluates its weights through that same interface.
The trainer temporarily uses evaluation mode for the supplied interpolant
and geometry and restores their module modes, including on failure.
Only velocity-network parameters receive optimizer updates or new gradients.
The coupling may initialize its documented sampling cache.

Initial, periodic and final-step validation use sample-weighted means.
Strictly lower validation loss updates the best-state snapshot, including
step zero as a candidate. A separate minimum-improvement reference governs
patience, counted in validation checks. Normal termination restores the
best state and leaves the model in evaluation mode. Training and validation
history, best step and loss, stopping reason, config and numerical runtime
metadata are retained. Nonfinite loss or gradients raise with context.
A failed fit can leave partial updates.

Four private RNG instances derive seeds by adding offsets 0 through 3
modulo 2^63 to the config seed. Their order is training pair, training
time, validation pair, validation time. Pair streams run on CPU. Sampled
indices move to the endpoint device, where time streams also run. The
network initialization seed is separate. Reproduction depends on
software, device, batching and numerical execution settings.

On the pinned CPU runtime, seeds separated by 2^32 can produce identical
draws. Offset-derived streams can also coincide across different base seeds.
The report records resolved stream seeds in train-pair, train-time,
validation-pair, validation-time order. Matched comparison arms retain
the same seed mapping.

## Persistence and computational cost

`model.export_state()` returns a versioned snapshot of network
configuration, weights and optional training report.
`MLPVelocityField.from_state_dict` restores it on the device and dtype of
the provided tensors without the original training components. Persistence
and artifact provenance belong to the caller's experiment layer.

For layer sizes w, an MLP pass over B examples takes
O(B sum of adjacent width products) arithmetic. Adam also holds gradients
and moment estimates proportional to the parameter count. Training retains
a best snapshot and O(Vd) validation supervision for V validation samples.
The interpolant's per-batch cost includes a JVP when learned, with no
reverse-mode graph for supervision and no dense Jacobian. The geometry
adds the cost of a norm evaluation for each residual. Validation is
chunked to the training batch size.

## Reference and methodological correspondence

Equation 7 in Kapuśniak et al. (NeurIPS 2024) gives the metric-weighted
objective. Appendix B.1 describes normalization by the inverse square
root of the metric, which recovers Euclidean regression on geometry-aware
paths. The released trainer regresses conditional targets by elementwise
Euclidean MSE. AXOLOTL uses the equivalent summed-coordinate convention,
an optional explicit metric-weighted objective, and a fixed supplied
coupling and interpolant. The time-first network input and hidden-layer
defaults follow the pinned implementation and its single-cell settings.
AXOLOTL uses independent streams, fixed validation supervision and best
parameter restoration without a training framework, path noise or
temporal loader. [Paper](https://arxiv.org/html/2405.14780#A2.SS1) ·
[Pinned MIT reference implementation](https://github.com/kkapusniak/metric-flow-matching/tree/e44e03ec6207d2b111c1d51a03dcc53a98f87b95)

## Synthetic verification and limitations

The following float64 results are software checks on the managed CPU
environment. All values are mean squared Euclidean velocity norms.

| Fixture | Initial validation | Best validation | Independent time grid |
| --- | ---: | ---: | ---: |
| Constant population translation | 0.606012 | 6.516e-6 | 6.171e-6 |
| Quadratic path, analytic time-varying velocity | 1.196865 | 1.952e-5 | 1.642e-5 |
| Single endpoint pair on the fitted RBF semicircle path | 5.982181 | 1.329e-5 | 1.376e-5 |

The semicircle provides one target at each sampled time by construction.
These checks establish velocity regression behavior on the supplied paths.
The [ODE integration specification](ode_integration.md#synthetic-cpu-verification)
reports a separate reconstruction check on a single synthetic endpoint pair.
Recovery of population distributions, manifold support, GPU/HPC performance
and biological generalization remain unvalidated.
