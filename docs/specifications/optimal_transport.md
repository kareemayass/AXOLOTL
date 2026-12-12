# Optimal Transport specification

Rows of a cost matrix index the supplied source population and columns index
the target population. The initial cost is squared Euclidean distance
`C[i,j] = sum_k (source[i,k] - target[j,k])²` for point clouds of shape
`(N_source, d)` and `(N_target, d)`. A solver accepts any finite nonnegative
cost matrix independently of its construction. Both populations are nonempty
and may differ in size. Pass source_weights and target_weights to
global_coupling or either solver's solve method. Omitted axes independently
default to uniform mass. Supply dense CPU vectors in cost precision and
original row or column order. Entries must be finite and nonnegative with
sum one within max(1e−12, dtype epsilon). AXOLOTL does not normalize inputs.
The caller aligns identifiers before computing costs. Validate the resulting
support against both populations before evaluating paths.

Zero-mass axes remain in the returned shape. Log-domain Sinkhorn solves
only on positive axes and restores forced zeros before checking the full plan.
Minibatch sampling retains its separate uniform semantics.

## Solvers and precision

Exact OT minimizes `sum_ij plan[i,j] * C[i,j]` over nonnegative plans with
the specified row and column sums. It calls POT's network simplex with a
CPU float64 cost, explicit iteration limit and thread count. POT operates in
float64 and reconciles roundoff differences in total histogram mass
internally. AXOLOTL validates the result against the original input masses.

Sinkhorn calls POT's log-domain Sinkhorn in CPU float32 or float64. It
minimizes the same transport objective plus
`regularization * sum_ij plan[i,j] * log(plan[i,j])`, with `0 log 0 = 0`
and explicitly positive regularization in units of cost. Its stopping threshold
is POT's L2 target-marginal residual. Both solvers independently check
the maximum absolute errors in both marginals and in total probability
against the caller's absolute tolerance. An unsuccessful POT status, a
nonfinite diagnostic or invalid plan raises an error. Costs are used in
their original units and precision. There is no fallback solver.

Cost construction accepts same-device, same-dtype dense PyTorch float32 or
float64 state tensors. It uses the direct Euclidean cdist kernel and squares
the output in place, avoiding both a broadcast difference tensor and the
cancellation in the Gram-matrix expansion for nearby states. Costs and plans
are detached. The caller controls CPU placement for solving. The solver
makes a contiguous copy only if needed, then shares the CPU buffer with
POT through NumPy. Ordinary floating-point range and rounding limits apply,
including underflow of Sinkhorn probabilities. The module never thresholds
the positive probabilities returned by POT.

## Couplings and endpoint sampling

Exact output retains only nonzero entries with local row and column indices.
Sinkhorn retains the dense matrix. Both expose a reusable sampling interface.
Sampling uses a lazily cached float64 cumulative sum of probabilities in
row-major order (or sparse support order) and binary search. Draws are
independent and with replacement using an explicit CPU PyTorch generator.
Cumulative roundoff and the finite resolution of the generator limit
resolvability of very small probabilities. The retained probabilities
remain as returned. Samples return CPU int64 index pairs from the original
populations. The caller can move these indices to the data device as needed.

Global coupling uses all supplied states in order. Minibatch coupling draws
each subset uniformly without replacement with the caller's CPU generator and
keeps its draw order. Uniform masses then apply within each subset.
Minibatch and global couplings solve different problems. State mappings retain
the probabilities, ordered positional maps back to the input populations,
solver settings and diagnostics. Callers must retain the corresponding input
population ordering or its identifiers separately. Restoring state does not
run a solver. Persistence and external artifact handling are caller-owned. Coupling
state dictionaries expose shared read-only tensors and copied metadata.
Editing a probability tensor in place can leave a previously prepared
sampling CDF stale. Clone tensor entries before editing them and construct
a new coupling from the modified state.

## Computational feasibility

For `n` source states, `m` targets, and `d` coordinates, direct cost
construction takes O(nmd) work and O(nm) output space without an O(nmd)
allocation. The exact solver uses dense cost and result plus native network
simplex workspace and data-dependent runtime. Sparse retention uses O(k)
space for k positive entries, plus O(n+m) for positional maps. Dense output
validation and sparse extraction scan O(nm) entries without making another
dense probability matrix. Sinkhorn takes O(nm) work per iteration and
several O(nm) working arrays. Sampling preparation takes O(k) or O(nm) time
and space for the sparse or dense CDF respectively. Drawing p pairs uses
O(p log k) or O(p log(nm)) search work and O(p) temporary storage.

The supplied advanced-to-healthy sizes imply 101,240,468 pairs, 405 MB for
one float32 matrix or 810 MB for one float64 matrix (decimal units). The
exact cost and dense result alone account for approximately 1.62 GB before
native workspace. The dense sampling cache adds approximately 810 MB.
These are allocation estimates. Peak solver memory and runtime require
separate benchmarking before a research-scale run.

## References

POT 0.9.6.post1 supplies the solvers. TorchCFM and MFM informed downstream
pair-sampling compatibility. AXOLOTL keeps costs separate from solving,
retains original positions and uses an explicit PyTorch generator. The
consulted repositories are MIT licensed and their code is external.
[Flamary et al., JMLR 2021](https://jmlr.org/papers/v22/20-451.html)
[POT source and license](https://github.com/PythonOT/POT/tree/85113e9a380f5fcf684c50c73c1ff6a164a7366e)
[Tong et al., 2024](https://arxiv.org/abs/2302.00482)
[TorchCFM source and license](https://github.com/atong01/conditional-flow-matching/tree/df912a8417e345a1aa2a141644963919e37c9a3a)
[Kapuśniak et al., NeurIPS 2024](https://arxiv.org/abs/2405.14780)
[MFM source and license](https://github.com/kkapusniak/metric-flow-matching/tree/e44e03ec6207d2b111c1d51a03dcc53a98f87b95)
