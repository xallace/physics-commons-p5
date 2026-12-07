"""Global-in-time optimisation of a slab protocol by adjoint gradients (prototype).

Variables: vorticity coefficients a_s = |k|^2 psi_s on the band, one unit sphere per slab
(enstrophy exactly 1 on every slab).  Objective J = 1/2 ||theta(T)||_{H^-1}^2.
Adjoint: lambda(T) = theta(T)/|k|^2, d_t lambda = -u.grad lambda - kappa lap lambda (integrated backwards
as a forward problem with velocity -u).  dJ/dpsi_s = -int_slab curl(lambda grad theta) dt.
Riemannian gradient descent on the product of spheres with adaptive step.

Run: py -3.12 -I opt.py <kappa> <T> <S> <K> <N> <dt> <iters> <out.npz> [init.npz]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proto import Grid, band_mask, velocity, step_if_rk4, run  # noqa: E402


def curl_prod(g, lam, th):
    """FFT of curl(lambda grad theta) = d_x(lambda d_y theta) - d_y(lambda d_x theta)."""
    L = g.inv(lam)
    w1 = g.fwd(L * g.inv(1j * g.kx * th))
    w2 = g.fwd(L * g.inv(1j * g.ky * th))
    return 1j * g.kx * w2 - 1j * g.ky * w1


class Problem:
    def __init__(self, kappa, T, S, K, n, dt):
        self.g = Grid(n)
        self.band = band_mask(self.g, K)
        self.kappa, self.T, self.S = kappa, T, S
        self.m = max(1, int(np.ceil(T / S / dt)))
        self.dt = T / S / self.m
        self.th0 = self.g.fwd(np.sin(self.g.X))
        self.h0sq = self.g.norm2(self.th0, self.g.k2inv) ** 2

    def psi(self, a):
        return np.where(self.band, a * self.g.k2inv, 0)

    def forward(self, A, keep=True):
        g = self.g
        th = self.th0
        starts = []
        for s in range(self.S):
            if keep:
                starts.append(th)
            u, v = velocity(g, self.psi(A[s]))
            for _ in range(self.m):
                th = step_if_rk4(g, th, u, v, self.kappa, self.dt)
        J = 0.5 * g.norm2(th, g.k2inv) ** 2
        return J, th, starts

    def grad(self, A):
        g = self.g
        J, thT, starts = self.forward(A)
        lam = thT * g.k2inv
        G = np.zeros_like(A)
        for s in range(self.S - 1, -1, -1):
            u, v = velocity(g, self.psi(A[s]))
            ths = [starts[s]]
            for _ in range(self.m):
                ths.append(step_if_rk4(g, ths[-1], u, v, self.kappa, self.dt))
            acc = 0.5 * curl_prod(g, lam, ths[-1])
            for j in range(self.m - 1, -1, -1):
                lam = step_if_rk4(g, lam, -u, -v, self.kappa, self.dt)
                c = curl_prod(g, lam, ths[j])
                acc = acc + (0.5 if j == 0 else 1.0) * c
            Gpsi = -acc * self.dt
            G[s] = np.where(self.band, Gpsi * g.k2inv, 0)   # chain rule a = |k|^2 psi
        return J, G

    def inner(self, a, b):
        return float(np.real(np.sum(self.g.w * np.conj(a) * b)))

    def normalize(self, A):
        for s in range(self.S):
            A[s] = A[s] / np.sqrt(self.inner(A[s], A[s]))
        return A


def greedy_init(P: Problem, K):
    _, _, used, g = run(P.g.n, P.kappa, P.T, P.S, K, P.dt)
    A = np.array([np.where(P.band, p * g.k2, 0) for p in used])
    return P.normalize(A)


def main():
    kappa, T, S, K, n, dt, iters = (float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                                    int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]))
    out = Path(sys.argv[8])
    P = Problem(kappa, T, S, K, n, dt)
    if len(sys.argv) > 9:
        A = P.normalize(np.load(sys.argv[9])['A'])
    else:
        A = greedy_init(P, K)
    eta = 0.05
    J, G = P.grad(A)
    print(f'it 0: H-1 ratio {np.sqrt(2*J/P.h0sq):.6e}', flush=True)
    t0 = time.time()
    for it in range(1, iters + 1):
        R = np.array([G[s] - P.inner(A[s], G[s]) * A[s] for s in range(S)])
        rn = np.sqrt(sum(P.inner(r, r) for r in R))
        while True:
            Bt = P.normalize(A - eta * R / rn)
            Jt, _, _ = P.forward(Bt, keep=False)
            if Jt < J:
                A, eta = Bt, eta * 1.5
                break
            eta *= 0.4
            if eta < 1e-6:
                print('step too small, stop')
                np.savez(out, A=A, kappa=kappa, T=T, S=S, K=K)
                return
        J, G = P.grad(A)
        print(f'it {it}: H-1 ratio {np.sqrt(2*J/P.h0sq):.6e}  eta {eta:.3g}  |Rgrad| {rn:.3e}  ({time.time()-t0:.0f} s)',
              flush=True)
        if it % 10 == 0:
            np.savez(out, A=A, kappa=kappa, T=T, S=S, K=K)
    np.savez(out, A=A, kappa=kappa, T=T, S=S, K=K)


if __name__ == '__main__':
    main()
