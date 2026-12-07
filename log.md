# Work log: MIX-T2-K4 (Cand-06a)

Files under `search/` and `lit/` are local working files (run states, literature-search output) and are not part
of the published materials.

## 2026-12-06 (evening)

- Walter picked Cand-06a (optimal 2D passive-scalar mixing on the torus) from his list of problem candidates.
- **Duplicate check:** `problems/index.csv` of OpenRSI-Foundation/physics-commons (2,000 problems: 1,915 founding,
  55 frontier, 30 openphysics-bench) has no optimal-stirring / mixing problem. Closest: PC-729 (sharp steady 2D heat
  transport under an enstrophy constraint), Problem 40 (wall-to-wall transport by steady flows, the maintainers' own
  benchmark task), PC-3129 (Kraichnan zero modes). Issues searched for mixing, stirring, Tesla, diodicity, low-storage,
  multigrid, tensor train, Runge-Kutta: no overlap (only our #290 for RK).
- **Template:** Problem 40 (`wall-transport-branching`, HF package, `solution/` not downloaded): checker returns a
  certified bound, never trusts submitted numbers. Adopted the same principle here.
- **Literature** (`lit/mixing_search.md`, `lit/mixing_cites.md`; full texts read: Lin, Thiffeault & Doering 2011
  arXiv:1009.0834; Miles & Doering 2018 arXiv:1712.07187). Both report results only as figures; no tabulated
  numbers for a torus benchmark. LTD 2011 p. 8: local-in-time strategy "leaves room for further improvement";
  gap between rigorous bounds and simulations called "a major open question".
- **Prototype** (`proto/proto.py`): pseudo-spectral IF-RK4, greedy = LTD local-in-time flow restricted to the band,
  frozen per slab (first slab: shear psi = sqrt2 sin y, because P(theta grad phi) = 0 for theta0 = sin x).
  Greedy, kappa = 1e-3, T = 10, S = 100: K = 2: 0.0577, K = 4: 0.0420, K = 8: 0.0322 (N = 128).
- **Adjoint** (`proto/opt.py`): continuous adjoint, FD check rel. error 1e-5 (`gradcheck.py`). Steepest descent
  from greedy, 20 iterations: K = 4: 0.0420 -> 0.0321, K = 8: 0.0322 -> 0.0227, T = 5 (S = 50, K = 4): 0.203 -> 0.145.
  So the global-in-time optimum is clearly below the local-in-time strategy.
- **Instance chosen:** kappa = 1e-3, T = 10, S = 100, K = 4 (`MIX-T2-K4`).
- **Checker** (`check.py`): Taylor stepping of order p with exact products; residual of the Taylor polynomial is
  `-(tau^p/p!) L^{p+1} theta_n` exactly, so its L2 integral is computable; truncation tail added in full.
  L2 energy estimate (incompressible) gives `||e(T)|| <= sum(residual + tail)`, and `||.||_{H^-1} <= ||.||_{L2}`
  for mean-zero fields on the 2pi-torus. Greedy protocol: p = 8, h = 0.005: M_cert 0.0420152, estimate 0.0420096,
  272 s; p = 10, h = 0.02 (pinned): same estimate to 1e-14, residual 2.5e-9, tail 4.6e-6, 88 s.
  Taylor steps diverge if h is too large for the resolved content (seen in tests with h = 0.1); the certificate
  stays valid but useless, so the checker stops with `diverged` once the error exceeds `||theta0||_{H^-1}`.
- **Trivial lower bound:** pointwise strain of admissible flows <= gamma = sqrt((|H| + |sum_H e^{4 i alpha_k}|)/4)
  = 3.357 (K = 4, |H| = 40). Gronwall with the diffusion term gives a positive bound only up to t ~ 1
  (M >= 0.030 at t = 1) and 0 at T = 10.
  Derivation. Strain tensor of u = (psi_y, -psi_x): S = [[a, b], [b, -a]] with a = psi_xy, b = (psi_yy - psi_xx)/2,
  largest eigenvalue sigma = |b + i a|. For one mode g_k = A cos(k.x) + B sin(k.x) with k = |k| (cos alpha, sin alpha):
  b + i a = (|k|^2 / 2) g_k(x) e^{-2 i alpha} (up to a common sign). With R_k = sqrt(A^2 + B^2), g_k = R_k cos(beta_k)
  for some phase beta_k(x), and c_k = |k|^2 R_k (enstrophy sum_H |k|^4 R_k^2 / 2 <= 1 means sum c_k^2 <= 2):
  sigma = (1/2) |sum_k c_k cos(beta_k) v_k|, v_k = e^{-2 i alpha_k} viewed as a unit vector in R^2.
  By Cauchy-Schwarz over c, |sum c_k w_k|^2 <= |c|^2 lambda_max(sum_k w_k w_k^T) with w_k = cos(beta_k) v_k, and
  sum_k cos^2(beta_k) v_k v_k^T <= sum_k v_k v_k^T in the PSD order, whose largest eigenvalue is
  (|H| + |sum_H e^{4 i alpha_k}|)/2. Hence sigma^2 <= (1/4) * 2 * (|H| + |sum e^{4 i alpha}|)/2.
  Energy estimate: with phi = (-lap)^{-1} theta, H(t) = ||theta||_{H^-1}^2 = ||grad phi||^2,
  dH/dt = 2 int grad phi . S grad phi - 2 kappa ||theta||^2 >= -2 gamma H - 2 kappa ||theta0||^2, so
  H(t)/H(0) >= (1 + kappa/gamma) e^{-2 gamma t} - kappa/gamma (||theta0||_{L2} = ||theta0||_{H^-1} for sin x),
  positive only for t < ln(1 + gamma/kappa)/(2 gamma) = 1.209.

## 2026-12-07

- Main L-BFGS run continued from 150 iterations (0.014157). With memory 8 and a memory reset every 25 iterations the
  gain per iteration fell to ~7e-5 (it 375 of the second leg: 0.0133695). Restarted with memory 20 and no reset
  (`OPT_MEM=20 OPT_RESET=0`): 15-25 times faster (0.0133695 -> 0.0116020 in 104 iterations, 0.008633 at 392).
  The block norms of the unconstrained variables drift up slowly (1.02 .. 1.90 at it 360); harmless for the
  objective, which is scale invariant per block.
- `check.py` on the state at it 390 of that run: estimate 0.0086482 = optimizer value (N = 192, dt 0.01),
  M_cert 0.0086993 at Nc = 128 (truncation tail 5.1e-5, i.e. 0.6 % of M). At Nc = 192 or 256 with the pinned
  h = 0.02 the Taylor stepping diverges (time step too large for the highest retained modes): higher Nc needs
  more steps per slab.
- Checker settings on that state (p = 10; `proto/tune_checker.py`, 7 processes in parallel, so slow):
  | Nc | steps/slab | M_cert - M_estimate | residual | tail | s |
  | --- | --- | --- | --- | --- | --- |
  | 128 | 5 | 5.1e-5 | 4.0e-9 | 5.1e-5 | 69 |
  | 160 | 6 | 5.2e-7 | 4.7e-10 | 5.2e-7 | 258 |
  | 160 | 8 | 5.6e-7 | 2.6e-11 | 5.6e-7 | 329 |
  | 192 | 5 | diverged | | | |
  | 192 | 6 | 0.21 | 0.17 | 0.038 | 307 |
  | 192 | 8 | 2.8e-9 | 2.6e-11 | 2.7e-9 | 372 |
  | 192 | 10 | 2.9e-9 | 2.8e-12 | 2.9e-9 | 435 |
  | 256 | 5 | diverged | | | |
  Pinned: Nc = 192, 8 steps per slab (h = 0.0125). A plane-wave stability model (max over |k| <= sqrt2 Nc of
  |P_10(-kappa k^2 h + i U k h)|) is far too pessimistic (it predicts growth 5 per step for the working Nc = 128
  case), so instead the checker refines adaptively: a slab is redone with twice as many steps while a step's
  residual exceeds 1e-9 ||theta_n|| (at most 5 doublings). This depends only on the submission and leaves the
  bound valid. Test: one step per slab (h = 0.5) on a reduced instance gives no bound without refinement and a
  tight one with it. On the state at it 390: M_pinned 0.00864822 (M_cert - est = 2.8e-9), 800 steps, no slab
  refined, 239 s with NumPy.
- Score now `M_pinned` = M_cert rounded up to 8 decimals (exact decimal on the float); `record_cutoff` =
  record_M * (1 - 1e-3) rounded down to 8 decimals; verdict reports `new_record`.
- Strain bound gamma = 3.357119 is sharp: the flow with c_k along the top eigenvector attains it at x = 0
  (checked on a grid; 199 random admissible flows stay below).
- Issue draft `issue_body_p5.md` (placeholders for record, table, materials).
- `opt2.py`: L-BFGS on the product of spheres (FD check `gradcheck2.py`), N = 192, from the steepest-descent state.

## 2026-12-07 (afternoon): GPU run on Colab, certified 0.00763207

- Local L-BFGS (memory 20, no reset) stopped at it 810 after a checkpoint, M = 0.0076918576
  (`search/k4_T10_lb3_it810.npz`). It had paused 11:05-13:13 while the PC slept.
- GPU port `proto/mix_t2k4_gpu.py`: `Problem` (numpy/CuPy, same code as proto/opt/opt2, bitwise equal on CPU)
  and `ProblemJax` (whole time loop under jax.jit/lax.scan,
  float64; J 6e-15, G 4e-13 relative to the original). One objective+gradient: PC numpy 31 s, JAX CPU (WSL)
  16.5 s, CuPy T4 8.6 s (launch-bound), JAX T4 2.40 s.
- Colab Pro+ T4, JAX, started from the it-600 state (M 0.0078894; the it-810 file had not synced yet): converged
  after 410 its / 1073 s (gain < 1e-5 per it over 20 its), M = 0.0076321169
  (`search/colab_t4_jax_converged.{npz,log,json}`).
- check.py on that protocol: valid, **M_pinned 0.00763207**, M_cert 0.007632061244712892, estimate
  0.007632061050543136, residual 4.4e-11, tail 8.3e-11, rounding 6.7e-11, 31 slabs rescaled, 800 steps, no slab
  refined, 235 s (`search/colab_t4_jax_converged.check.txt`). Greedy 0.0420152: 81.8 % lower.
- Record set: `check.py` RECORD = 0.00763207, record_cutoff 0.00762443 (`cutoff_from`). `record/record_submission.json`
  (the protocol above, comment updated) and `record/record_verdict.json` (check.py on it: same M_cert to the last
  digit, new_record false). `tests/test_check.py --full`: 25/25 (24 + record reproduces). `compare.py record` adds
  the record row to `comparison.md`. Issue draft filled except the Materials link.
- Independent review by SubQ Savant (given CONTRIBUTING.md, the proposer's 14 earlier issues with all reviewer
  comments, and all P5 files; 0.055 USD): 6 findings, all quotes verbatim. Accepted: milestone (c) needs a proved
  upper bound, not M_pinned; "certified" wording toned down (the rounding allowance is an estimate); interactive
  work stated under AI trajectory; README status. Rejected: claimed aliasing in check.py (a Fourier derivative adds
  no modes; bandwidth Nc + (p+1)K = 236 < 240 = M/2).

## 2026-12-07 (evening): multi-start campaign on Colab, record 0.00762911

- Colab notebook (not included; it calls `mix_t2k4_gpu.campaign` on a T4 with JAX, one run after the other, resumable),
  stopping rule as before. Optimizer values (N = 192):
  | start | M at start | result | iterations |
  | --- | --- | --- | --- |
  | record + random vector of relative size 2 % per slab (`kick02`) | 0.00775554 | **0.0076291678**, converged | 107 |
  | record + 5 % (`kick05`) | 0.00894576 | 0.0076299251, converged | 142 |
  | it-810 state of the third leg (`cont810`) | 0.0076918576 | 0.0076315439, converged | 273 |
  | random protocol after ~150 its (`rand1`) | 0.02185272 | 0.0110183, converged | 1,453 |
  | steady shear after ~150 its (`shear`) | 0.02350092 | 0.01356 at it 524, stopped by Walter | 524 |
  The three runs near the record agree to 0.04 %; random and shear starts end in worse local minima.
- check.py on kick02 (`search/colab_kick02_converged.{npz,log,json,check.txt}`): valid, **M_pinned 0.00762911**,
  M_cert 0.00762910836897522, estimate 0.007629108179985244, residual 4.5e-11, tail 7.7e-11, rounding 6.7e-11,
  39 slabs rescaled, 800 steps, no slab refined, 221 s. 0.039 % below the previous record 0.00763207, i.e. below
  the 0.1 % cutoff, but nothing was published yet, so the record is set to the best protocol found.
- Record updated: `check.py` RECORD 0.00762911, cutoff 0.00762148; `record/record_submission.json` = kick02 with
  comment; `record/record_verdict.json` regenerated; `compare.py record`; issue text (record, cutoff, table, lineage
  with the multi-start results, error bound), README.
