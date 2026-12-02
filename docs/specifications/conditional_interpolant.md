# Conditional interpolant specification

An endpoint pair `(z0, z1)` determines a path with dimensionless time
`t in [0, 1]`. The linear path is `(1 - t) z0 + t z1` with velocity
`z1 - z0`. The learned path adds `t(1 - t) phi(t, z0, z1)`, preserving
both endpoints without a penalty. Velocity is with respect to normalized
time, in latent coordinate units per unit time.

## Public interface

`Interpolant` exposes `position(t, z_source, z_target)`,
`velocity(...)` and `position_and_velocity(...)`. All arguments are
dense finite PyTorch tensors with common float32 or float64 dtype and device.
Endpoints have a final coordinate axis of the same positive size. The entire
time shape and both endpoint leading shapes broadcast. For example scalar
time works with an endpoint batch, and time shaped `(T, 1)` works with
`(B, d)` endpoints to produce `(T, B, d)`. Time carries no coordinate
axis. The learned network must share the caller's device and dtype.
The interface preserves differentiation with respect to endpoints and time.
The learned combined operation applies `torch.func.jvp` with a tangent of
ones to the complete position function, returning both outputs in one pass.
Both outputs retain parameter gradients. Forward-mode AD is available
under `no_grad`, whereas inference mode disables it.

`LearnedInterpolant` takes `InterpolantConfig(latent_dim, seed, ...)`.
The MLP consumes source, target and scalar time in that order. It defaults
to three hidden layers of width 1024 and SELU. Widths and SELU/SiLU are
configurable. No normalization or dropout layers are used. Hidden weights
and biases use the PyTorch linear layer fan-in uniform distribution, drawn
with a private device-local generator. The final affine parameters are
zero, giving the linear reference path and velocity at initialization.

## Training

`fit_interpolant` updates the supplied learned interpolant with Adam.
Training uses independent endpoint draws from the fixed OT coupling and
one independent uniform time per pair. The loss is the mean of
`geometry.squared_norm(position, velocity)`, with no other terms.
Geometry remains fixed and receives no accumulated gradients. The caller
supplies the geometry, ordered endpoint tensors and an already fitted
coupling. Coupling positions index the supplied rows. The existing
coupling may lazily initialize its sampling cache.

`TrainingConfig` requires batch size, learning rate, maximum steps,
validation frequency, validation sample count, patience (or `None`),
minimum improvement and seed. A fixed, independent validation sample is
evaluated initially, periodically and at the step limit. Its linear energy
is computed once. Best parameters include step zero and are restored on
normal completion. Strictly lower validation energy updates the best
snapshot. For patience, a separate reference is updated only when energy
improves by more than the configured minimum. Patience counts consecutive
validation checks without such improvement. Nonfinite losses or parameter
gradients raise with the step number. After a training error the caller's
model may contain partial updates.

Four independent generator instances use seeds derived by adding offsets
0 through 3 modulo 2^63 to the training seed. Training endpoint draws use
offset 0, training times offset 1, validation endpoint draws offset 2, and
validation times offset 3. Endpoint streams are on CPU and their sampled
indices are moved to the endpoint device. Time streams are on that device.
The initialization stream uses the separate model seed. No global RNG is
consumed. Results can vary across devices, library versions and kernel or
thread configurations.

On the pinned CPU runtime, seeds separated by 2^32 can produce identical
draws. Offset-derived streams can also coincide across different base seeds.
The report records resolved stream seeds in train-pair, train-time,
validation-pair, validation-time order. Matched comparison arms retain
the same seed mapping.

## State and computational cost

`fit_interpolant` returns configuration, provenance, sampled training
energies, validation history, best step and energy, and stopping reason.
`model.export_state()` returns the configuration, parameters,
and optional report. `LearnedInterpolant.from_state_dict` restores this
mapping without optimization, retaining training metadata on the model.
Export and restore use caller-managed memory and storage.

For layer widths `w_0=2d+1` through `w_L=d` and batch size B, a position
pass uses O(B sum_l w_l w_(l+1)) arithmetic. A JVP and parameter backward
add constant-factor work without dense Jacobians. Training holds activations,
parameters, Adam state, a best-parameter snapshot and fixed validation
samples. Validation evaluates chunks of at most the training batch size.
Geometry adds its own time and memory costs. CPU checks use synthetic inputs.
GPU, HPC and research-scale training remain unvalidated.

## Methodological reference

The endpoint deformation and geometric energy follow Kapuśniak et al.
*Metric Flow Matching for Smooth Interpolations on the Data Manifold*
(NeurIPS 2024). The pinned MIT implementation uses a JVP of the
deformation with an explicit product rule. AXOLOTL applies a JVP to the
complete deterministic position. It uses normalized pair-local time,
mandatory time conditioning, zero final initialization, and excludes
batch normalization, dropout, stochastic path noise, configurable
deformation scale and the released trainer's loss normalization. AXOLOTL
samples from a caller-supplied fixed coupling and uses a fixed independent
validation draw. No upstream training or temporal loader code is copied.
[MFM paper](https://arxiv.org/abs/2405.14780) ·
[Pinned source and MIT license](https://github.com/kkapusniak/metric-flow-matching/tree/e44e03ec6207d2b111c1d51a03dcc53a98f87b95)

## Synthetic verification

CPU software tests used PyTorch 2.0.1+cpu with one CPU thread. An analytic
Euclidean fixture has squared displacement 5. Trapezoidal integration
recovers energy 5 for the straight path and approximately 6.33333 for a
known deformation. The learned JVP agrees with an independently
differentiated SiLU path and with interior finite differences.

For a separate RBF check, 36 synthetic unit-semicircle points define the
reference cloud. The fixture fits a 3-center RBF and a two-layer width-16
SELU interpolant between the diameter endpoints. Over 160 Adam steps,
fixed-validation energy drops from 20.14849 (also the linear reference)
to 7.46028. Independent trapezoidal integration at 2,049 times gives
21.02969 for the linear path and 7.55297 for the learned path. Refining
the learned-path grid to 4,097 times agrees to four decimal places.
The learned midpoint is approximately (0.0306, 0.6008), toward the
upper semicircle from the linear midpoint (0, 0), and both endpoints
remain exact. These are synthetic software checks.
