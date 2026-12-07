"""Finite-difference check of opt2.fg (packing, sphere parametrisation) on a small instance."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opt import Problem, greedy_init  # noqa: E402
from opt2 import Packer, fg  # noqa: E402

P = Problem(1e-2, 2.0, 8, 2, 64, 0.01)
pk = Packer(P)
A = greedy_init(P, 2)
x = pk.pack(A) * 1.7
assert np.allclose(pk.unpack(pk.pack(A)), A)
J, g, _ = fg(P, pk, x)
rng = np.random.default_rng(3)
for _ in range(3):
    d = rng.standard_normal(x.size)
    eps = 1e-5
    Jp = fg(P, pk, x + eps * d)[0]
    Jm = fg(P, pk, x - eps * d)[0]
    fd = (Jp - Jm) / (2 * eps)
    print(f'fd {fd:.8e}  grad {g @ d:.8e}  rel {abs(fd - g @ d) / abs(fd):.2e}')
