# Trajectory segmentation specification

Segment a sampled population into intervals with equal increments of
sampled mean geometric arc length. Every cell uses the same boundary
times. In the initial research comparison, use the same fitted isotropic
RBF arc-length geometry in OT-CFM and MFM. Geometry is an explicit input
independent of the metric used to train the velocity field.

## Public interface and tensor contract

- `geometric_speeds(times, states, vector_field=..., geometry=...,
  batch_size=...)` evaluates the field and geometry norm at each sampled
  time, returning individual speeds `(T, N)`.
- `cumulative_arc_lengths(times, speeds)` computes individual cumulative
  lengths `(T, N)`.
- `population_progress(cumulative_lengths)` returns mean cumulative
  length and normalized progress, each of shape `(T,)`.
- `select_boundary_times(times, progress, n_segments)` returns boundary
  times `(S+1,)` for a positive integer segment count.
- `reconstruct_boundaries(boundary_times, initial_states, vector_field=...,
  solver=..., batch_size=...)` returns the ODE module's integration result.
- `segment_trajectories(trajectories, ...)` composes all five operations
  using an ODE `IntegrationResult` and its exact initial state slice.
  The returned `SegmentationResult` retains speeds, cumulative lengths,
  mean cumulative length, normalized progress and boundary integration,
  including diagnostics and access to boundary times and states.

States have shape `(T, N, d)` and retain population order. Requested
times have shape `(T,)` with at least two strictly increasing samples,
starting exactly at zero and ending exactly at one. Nonuniform grids are
supported. All corresponding tensors must be finite, dense, and share
a float32 or float64 dtype and device. For each call the field receives
scalar normalized time and cell coordinates `(B, d)`. The boundary
integration returns states `(S+1, N, d)` in the original order.

## Arc length and shared boundaries

At each time, evaluate `s_i(t) = geometry.norm(z_i(t), v(t, z_i(t)))`.
Speed is geometric length per unit normalized time. Initialize each
cumulative length at zero and apply the cumulative trapezoid rule using
actual adjacent time spacings. Compute the mean of the individual absolute
lengths at each sampled time and divide by the final population mean.
Zero total average movement raises an error. Stationary cells remain in
the population average.

Treat sampled progress as piecewise linear in time. Invert it at the
interior levels `s/S` using the first sampled progress at or above the
requested level and the preceding sample. If a requested level equals
the value of a plateau, use its first sampled time. Return the input
initial and final times exactly, including when those endpoint levels
have plateaus. Reject nonfinite or decreasing progress and boundary
times that become indistinguishable in the selected precision.

Supply the same velocity field used to generate the input trajectories.
The caller is responsible for this correspondence. Reintegrate the original
initial states at the selected times using that field and the supplied ODE
solver settings. Boundary-time error depends on the trajectory samples,
trapezoidal integration and inverse
interpolation. Boundary-state error also depends on the selected
solver and learned field. ODE evaluation at returned times is a separate
calculation from the stored trajectory snapshots.

## Computational cost and limitations

Speed evaluation visits one time and up to the configured number of
cells at once. It makes `T ceil(N/B)` field and norm calls for
effective batch size B and retains no full velocity tensor. The two
per-cell output arrays take O(TN) memory. Trapezoid integration and
population averaging take O(TN) work and use O(TN) scalar temporary
storage. Boundary lookup takes O(S log T) and a separate ODE solve
produces the O(SNd) boundary states. Geometry and ODE solver workspaces
depend on their configuration. Speed evaluation and composition run
under `no_grad` and restore field and geometry module modes. Inputs
must be treated as read-only by supplied field and geometry
implementations. Persistence belongs to the caller.

## Synthetic verification

Constant speed yields equal time spacing and equal segment arc lengths,
including a population containing a stationary cell. Unequal movement
totals and different speed profiles verify that averaging precedes
normalization. A low-support RBF location produces greater speed than
the same velocity in a well-supported location.

For the analytical quadratic path, normalized progress is `t²`.
Maximum boundary-time error falls from 0.0043693 to 0.000294332 to
0.0000200857 at 9, 33 and 129 nonuniform samples. A fitted RBF on a
synthetic semicircular reference cloud yields unequal boundary time
spacing on an analytically known rotation path. The reintegrated
semicircle boundary states agree with the analytical states to a
maximum absolute coordinate error of 6.04e-10.

These checks use the managed CPU environment and synthetic fixtures.
Research-scale trajectory sampling resolution and segment count require
empirical selection. IPF and accelerator behavior remain unvalidated.
