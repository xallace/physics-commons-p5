"""Finite-difference check of opt.Problem.grad on a small instance."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opt import Problem, greedy_init  # noqa: E402

P = Problem(1e-2, 2.0, 8, 2, 64, 0.01)
A = greedy_init(P, 2)
J, G = P.grad(A)
rng = np.random.default_rng(1)
for trial in range(4):
    D = np.where(P.band, rng.standard_normal(A.shape) + 1j * rng.standard_normal(A.shape), 0)
    # keep kx=0 column Hermitian: use rfft of a real random field per slab
    D = np.array([np.where(P.band, P.g.fwd(rng.standard_normal((64, 64))), 0) for _ in range(P.S)])
    eps = 1e-5
    Jp, _, _ = P.forward(A + eps * D, keep=False)
    Jm, _, _ = P.forward(A - eps * D, keep=False)
    fd = (Jp - Jm) / (2 * eps)
    an = sum(P.inner(G[s], D[s]) for s in range(P.S))
    print(f'fd {fd:.8e}  adjoint {an:.8e}  rel {abs(fd-an)/abs(fd):.2e}')
