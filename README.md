# MIX-T2-K4: optimal stirring of a passive scalar on the torus (Physics Commons problem proposal)

Materials of a new-problem submission to [Physics Commons](https://github.com/OpenRSI-Foundation/physics-commons).

## Problem in one paragraph

A passive scalar starts as `theta0 = sin x` on the periodic square `[0, 2pi)^2` and obeys
`d_t theta + u . grad theta = kappa lap theta` with `kappa = 1e-3` up to `T = 10`. The stirring flow is
incompressible, `u = (d_y psi, -d_x psi)`, built from Fourier modes `|kx|, |ky| <= 4`, held constant on each of
`S = 100` equal time slabs, with enstrophy `< |grad u|^2 > <= 1` on every slab (fixed stirring power, as in
Lin, Thiffeault & Doering 2011). Minimise the mix-norm ratio `M = ||theta(T)||_{H^-1} / ||theta0||_{H^-1}`.

## Files

| File | What it is |
| --- | --- |
| `check.py` | Checker. Recomputes the solution and prints an **upper bound** `M_cert` on the true `M` of the submitted protocol, rigorous up to floating-point rounding (Taylor time stepping of order 10 with exact Fourier products, Fourier modes up to 192 in each direction, 8 steps per slab, refined automatically while a step's residual is too large; residual and truncation tail are added as an L2 error bound; the rounding allowance is an estimate, not interval arithmetic). The graded score `M_pinned` is `M_cert` rounded up to 8 decimals; a new record needs `M_pinned <= record_cutoff`. NumPy only; uses `scipy.fft` threads when available. About 4 min with NumPy on one core. |
| `tests/test_check.py` | 24 self-tests (pure diffusion `exp(-kappa T)`, shear flow vs. Bessel series, folding, mirror symmetry, exact enstrophy scaling, under-resolution only raises `M_cert`, automatic step refinement, rounding of the pinned score and the record cutoff, 10 malformed-input rejections). `--full` also re-checks the record. |
| `compare.py` | Reference protocols (no stirring, steady shear, steady cells, alternating shears, greedy, record) scored with `check.py`; writes `comparison.json` / `comparison.md`. |
| `baseline/` | Submission files of the reference protocols. |
| `record/` | Record protocol `record_submission.json` (`M_pinned` 0.00762911, 2026-12-07) and its verdict `record_verdict.json`. |
| `proto/` | Search code: `proto.py` (spectral solver, greedy local-in-time flow), `opt.py` (continuous adjoint, steepest descent), `opt2.py` (L-BFGS on the product of enstrophy spheres), `gradcheck*.py` (finite-difference checks of the gradients), `export.py` (protocol -> submission JSON), `tune_checker.py`, `mix_t2k4_gpu.py` (the same solver, adjoint and L-BFGS with NumPy, CuPy or JAX; the JAX version compiles the whole time loop and ran the last legs of the record search on a GPU). |
| `log.md` | Work log. |

## Submission format

```json
{"slabs": [{"cos": [[...9 numbers...], ... 9 rows], "sin": [[...], ...]}, ... 100 slabs],
 "comment": "optional, at most 2000 characters"}
```

`cos[p+4][q+4]` and `sin[p+4][q+4]` multiply `cos(p x + q y)` and `sin(p x + q y)`. Entries at `-k` are folded onto
`k` (`cos` adds, `sin` subtracts); the `(0, 0)` entry is ignored. A slab with enstrophy above 1 is scaled down so
that the enstrophy of the coefficients used is `<= 1` in exact rational arithmetic.

## Run

```
python3 -I check.py baseline/greedy_K4.json
python3 -I tests/test_check.py
python3 -I compare.py
```
