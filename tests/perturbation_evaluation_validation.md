# Module 8 perturbation evaluation validation

## Verified run

On 3 December 2026, the existing wheel builder packaged the checkout. The
wheel was installed without dependencies into a temporary overlay and tested
using the pinned macOS ARM64 CPU environment (CPython 3.10.22, PyTorch 2.0.1).
The imported Module 8 files matched the checkout byte for byte. The run set
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
`VECLIB_MAXIMUM_THREADS` to 1.

| Check | Passed | Failed | Skipped | Test time | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Analytical and synthetic Module 8 tests | 14 | 0 | 0 | 0.022 s | 1.78 s |
| Representative-dimensional Module 8 test | 1 | 0 | 0 | 0.099 s | 1.61 s |
| Complete regression suite, including Module 8 | 105 | 0 | 0 | 5.510 s | 7.14 s |

Test time is reported by unittest and wall time includes process startup.
Ruff 0.14.14 passed both linting and formatting checks. The Module 8
specification example passed its assertions, and the project README example
executed successfully. The regression run emitted a PyTorch `TypedStorage`
deprecation warning during the existing conditional interpolant test.

For a repeat run from the checkout with a freshly built wheel installed in
the active CPU environment, set `env_root` as described in the
[environment guide](../environment/README.md) and use the documented test
command. Append the indicated discovery pattern to select a Module 8 subset.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$env_root/venv/bin/python" -B -m unittest discover -s tests -v
# Analytical and synthetic subset
# -p test_perturbation_evaluation.py
# Representative-dimensional subset
# -p test_perturbation_evaluation_scale.py
```

## Independently derived expectations

- For nonconstant reference `d`, predicting `−d` gives cosine −1,
  relative L2 error 2 and magnitude ratio 1. Predicting `2d` preserves
  direction, doubles magnitude and gives relative L2 error 1.
- In the tied ranking there are two represented references out of three
  known targets. Each of two score groups adds half of the eligible recall
  at precision 1/2, so average precision is 1/2. The two positives win
  three of six pairwise comparisons outright and tie two, so AUROC is
  4/6. At cutoff 2 the precision of 1/2 divided by the eligible reference
  fraction 2/5 gives enrichment 1.25.
- In the duplicate-signature fixture, A and B both yield `[0, 0, 1, 2]`
  at unit intervention. Selecting B for reference A gives relative L2
  response error 0 and target F1 0. Their mutual coherence is 1, and
  adding the independent C column gives a matrix of rank 2.
- A matching fixture supplies two intervention slots with the same sole
  candidate. The largest distinct assignment has size one, so the
  requested two-target sample is infeasible. A separate feasible case
  checks that the sampler can reassign an earlier match.
- The representative fixture uses 5,000 cells, 1,993 features and 118
  eligible targets. Each gene is positive in one quarter of the cells,
  with positive values alternating between 1/8 and 1/4. An intended
  −1/8 change applies in those cells only after clipping, giving a
  realized mean of −1/32. The +1/8 change applies to all cells. A shared
  baseline bias cancels in the paired mean. The response matrix has two
  identical unit columns and 116 other orthogonal unit columns. Its
  singular spectrum is one √2, 116 ones and one zero, giving rank
  117 and coherence 1. Swapping in the duplicate target reproduces the
  response exactly and recovers one of two reference targets, giving
  response RMSE 0, target F1 0.5 and direction recovery 0.5.

The fixtures are deterministic software inputs. The
[Module 8 specification](../docs/specifications/perturbation_evaluation.md)
defines the metric conventions and undefined cases. Linux CI, PCLS
experiments, biological validation, research asset integration and performance
characterization beyond the reported local test timings were unrun.
