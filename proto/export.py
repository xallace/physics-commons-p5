"""Write a protocol as submission JSON for check.py.

  py -3.12 -I export.py <opt.npz> <out.json>                 (from opt.py output: vorticity coefficients a = |k|^2 psi)
  py -3.12 -I export.py --greedy <kappa> <T> <S> <K> <N> <dt> <out.json>

psi_hat(p, q) = (A - iB)/2  =>  A = 2 Re psi_hat, B = -2 Im psi_hat, written at cos[p+K][q+K], sin[p+K][q+K]
for the half plane (p > 0, or p = 0 and q > 0); all other entries are 0.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proto import Grid, run  # noqa: E402


def to_json(psis, n, K, comment):
    slabs = []
    for ph in psis:
        cos_a = [[0.0] * (2 * K + 1) for _ in range(2 * K + 1)]
        sin_a = [[0.0] * (2 * K + 1) for _ in range(2 * K + 1)]
        for p in range(0, K + 1):
            for q in range(-K, K + 1):
                if p == 0 and q <= 0:
                    continue
                c = ph[q % n, p]
                cos_a[p + K][q + K] = float(2 * c.real)
                sin_a[p + K][q + K] = float(-2 * c.imag)
        slabs.append({"cos": cos_a, "sin": sin_a})
    return {"slabs": slabs, "comment": comment}


def from_json(path, n, K):
    """Submission JSON -> vorticity coefficients a = |k|^2 psi_hat on an n-grid (rfft layout), for opt2.py."""
    g = Grid(n)
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    A = np.zeros((len(doc['slabs']),) + g.k2.shape, complex)
    for s, sl in enumerate(doc['slabs']):
        c, si = sl['cos'], sl['sin']
        for p in range(0, K + 1):
            for q in range(-K, K + 1):
                if p == 0 and q <= 0:
                    continue
                Af = c[p + K][q + K] + c[-p + K][-q + K]
                Bf = si[p + K][q + K] - si[-p + K][-q + K]
                ph = (Af - 1j * Bf) / 2
                A[s, q % n, p] = ph * (p * p + q * q)
                if p == 0:
                    A[s, (-q) % n, 0] = np.conj(ph) * (p * p + q * q)
    return A


def main():
    if sys.argv[1] == '--to-npz':
        path, n, K, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        np.savez(out, A=from_json(path, n, K), K=K)
        print('wrote', out)
        return
    if sys.argv[1] == '--random':
        S, K, n, seed, out = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        g = Grid(n)
        rng = np.random.default_rng(seed)
        A = np.zeros((S,) + g.k2.shape, complex)
        for s in range(S):
            f = np.where((np.abs(g.kx) <= K) & (np.abs(g.ky) <= K) & (g.k2 > 0),
                         g.fwd(rng.standard_normal((n, n))), 0)
            A[s] = f
        np.savez(out, A=A, K=K)
        print('wrote', out)
        return
    if sys.argv[1] == '--greedy':
        kappa, T, S, K, n, dt = (float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
                                 int(sys.argv[6]), float(sys.argv[7]))
        h, _, used, g = run(n, kappa, T, S, K, dt)
        out = Path(sys.argv[8])
        doc = to_json(used, n, K, f"greedy local-in-time protocol (Lin, Thiffeault & Doering 2011, band-limited, "
                                  f"frozen per slab); prototype H-1 ratio {h:.6e} at N={n}")
    else:
        d = np.load(sys.argv[1])
        A = d['A']
        K = int(d['K'])
        n = A.shape[1]
        g = Grid(n)
        psis = [a * g.k2inv for a in A]
        out = Path(sys.argv[2])
        doc = to_json(psis, n, K, f"adjoint-optimised protocol from {Path(sys.argv[1]).name}")
    out.write_text(json.dumps(doc), encoding='utf-8')
    print('wrote', out)


if __name__ == '__main__':
    main()
