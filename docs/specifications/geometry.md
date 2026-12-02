# Geometry module specification

The Geometry Module defines local movement costs in a real latent coordinate
space of dimension `d`. A geometry is a smooth function of position `z`
whose values are symmetric positive definite matrices `G(z)`. The public
computational primitive is `q_G(z, v) = vᵀ G(z) v`. Local norm is
`sqrt(q_G(z, v))`; local inner product is
`(q_G(z, u + v) - q_G(z, u - v)) / 4`. Implementations may use equivalent
matrix-free formulas. Euclidean and isotropic RBF implementations use direct dot products.
RBF divides by the same local denominator as the squared norm. This avoids
cancellation when the input vectors have different magnitudes.
The norm is nondifferentiable at zero tangent. The
squared norm is differentiable in both inputs, including at zero tangent.

## Tensor contract

`Geometry.squared_norm(z, v)`, `norm(z, v)` and `inner_product(z, u, v)`
accept dense, finite PyTorch float32 or float64 tensors. The last axis contains
`d > 0` latent coordinates and must match exactly. Leading axes broadcast
according to PyTorch rules and become the output shape. For example,
`(B, 1, d)` and `(1, T, d)` produce `(B, T)`. All arguments and fitted
buffers must share device and dtype. The caller controls these explicitly.
Evaluation performs no casting or transfer. There is no imposed latent unit
system or coordinate normalization. Ordinary floating-point range and
rounding limits apply.

## Euclidean geometry

`EuclideanGeometry()` needs no fitting or fixed dimension. `G = I` and
`q(z, v) = sum_i v[i]^2`. Its computational graph yields a zero positional
gradient. No identity matrix is allocated.

## Isotropic RBF geometry

For `K` centroids `c[k]`, define
`sigma[k]^2 = mean_(n in cluster k) mean_i (z[n,i] - c[k,i])^2`,
`lambda[k] = 0.5 / (kappa * sigma[k])^2`, and
`phi[k](z) = exp(-0.5 * lambda[k] * ||z - c[k]||^2)`.
The support `h(z) = sum_k weights[k] * phi[k](z)` is scalar. With finite
nonnegative weights and positive epsilon,
`G(z) = I / (h(z) + epsilon)` is smooth, symmetric, and positive definite.
Squared norm is `sum_i v[i]^2 / (h(z) + epsilon)`. Lower support increases
movement cost. Observed-state support is a proxy for decoder reliability.
Decoder reliability and biological validity require separate evidence.

### Fitting

`RBFGeometry.fit(reference_states, config=...)` accepts an `(N, d)` cloud.
The caller selects the reference population. The module has no knowledge of
biological labels, temporal stages, representations, or later consumers.

Run scikit-learn K-means on a detached CPU view or copy of the input, using
K-means++, Lloyd updates, ten initializations, up to 300 iterations and
relative tolerance 1e-4. The random state is the configured seed. Keep the input
dtype, return centers and assignments to the input device, and compute the
cluster bandwidths using the formulas above. A missing cluster, singleton or
other zero-variance cluster, or an unrepresentable bandwidth raises an error.
Any rule for regularizing these cases requires separate scientific approval.

Initialize one weight per centroid uniformly from zero to the configured
initialization upper bound (exclusive). A device-local PyTorch generator
seeded from the same configured seed drives initialization and shuffled
minibatch order. Run Adam over every supplied observation per epoch to
minimize the mean squared residual to target support one. Clamp weights to the
configured nonnegative lower bound after every update. The caller explicitly
configures the maximum epochs, batch size and optional early stopping. When
enabled, stopping monitors the end-of-epoch mean squared error on the
supplied cloud and stops after the configured number of consecutive epochs
without improvement greater than the configured minimum delta. Return the
last iterate. Fitting allocates no global feature matrix and does not change
global seeds or thread settings. Direct coordinate differences use scratch
space proportional to batch size times centroids times latent dimension.

### Fitted state

Centroids `(K, d)`, precisions `(K,)`, weights `(K,)` and scalar epsilon
are detached PyTorch buffers. Evaluation needs none of the training data,
clustering model or optimizer. The state dict includes fitting configuration
and provenance when fitted through the factory. Restore a trusted state
mapping with `RBFGeometry.from_state_dict` without rerunning fitting. Standard PyTorch state loading, including via a
parent module, validates new buffers in the destination dtype before writing
the geometry. Invalid RBF parameters are rejected. Device
mapping and trusted artifact loading belong to the caller. Record runtime
versions, thread and determinism settings, input device/dtype, seed, resolved
configuration and fitting diagnostics. A seed only establishes a repeatable
starting point within a controlled environment.

### Methodological provenance

Kapuśniak et al., *Metric Flow Matching for Smooth Interpolations on the Data
Manifold*, NeurIPS 2024, §4.1 and Appendix C describe channel-specific weights
and write the bandwidth as one half times the inverse square of kappa times
the mean **squared Euclidean radius**. Their appendix gives a summed squared
error. The released non-image code uses one shared scalar weight per
centroid, multiplies kappa by the **root mean squared coordinate deviation**,
and takes mean squared error. AXOLOTL follows that released Gaussian
parameterization, including both factors of one half.
[Paper](https://arxiv.org/html/2405.14780#A3)
[Pinned implementation](https://github.com/kkapusniak/metric-flow-matching/tree/e44e03ec6207d2b111c1d51a03dcc53a98f87b95)

The pinned MIT-licensed repository (copyright 2024 Kacper Kapusniak) was
consulted as a methodological reference. Its parser defaults include 100
centroids, kappa 1, rho 0.001, exponent 1, learning rate 0.01, 50 epochs and
patience 5. The routine initializes with uniform `[0, 1)` weights and clamps
at 0.0001. The factory monitors separate validation loss, and the 50- and
100-dimensional single-cell configurations include 150 centroids, kappa 1.5,
200 epochs and adaptive rho. AXOLOTL uses the caller's full reference
population and explicit positive epsilon with exponent one. Its optional
stopping rule uses the specified fitting objective on that population.
Reference values describe source behavior and do not establish AXOLOTL IPF
settings. Fitting is independent of model, temporal loader and training
framework. This module covers local geometry only.
[Upstream license](https://github.com/kkapusniak/metric-flow-matching/blob/e44e03ec6207d2b111c1d51a03dcc53a98f87b95/LICENSE)
