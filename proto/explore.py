"""Parameter scan for the greedy baseline (proto.py): which (kappa, T, K, S) give a non-trivial instance."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I does not add the script folder
from proto import run  # noqa: E402

cases = [
    # kappa, T, S, K, N, dt
    (1e-3, 10, 100, 2, 128, 0.01),
    (1e-3, 10, 100, 4, 128, 0.01),
    (1e-3, 10, 100, 8, 128, 0.01),
    (1e-3, 10, 200, 4, 128, 0.01),
    (1e-3, 10, 50, 4, 128, 0.01),
    (1e-3, 10, 100, 4, 256, 0.005),
    (1e-4, 10, 100, 4, 256, 0.005),
    (1e-2, 10, 100, 4, 128, 0.01),
]
sel = [int(a) for a in sys.argv[1:]] or range(len(cases))
for i in sel:
    kappa, T, S, K, n, dt = cases[i]
    t0 = time.time()
    h, l2, _, _ = run(n, kappa, T, S, K, dt)
    print(f'[{i}] kappa={kappa:g} T={T} S={S} K={K} N={n} dt={dt}: H-1 ratio {h:.6e}  L2 ratio {l2:.6e}  ({time.time()-t0:.0f} s)', flush=True)
