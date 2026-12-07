"""L-BFGS on the product of enstrophy spheres (prototype, successor of opt.py).

Variables b_s (half-plane vorticity coefficients, unconstrained), a_s = b_s / |b_s| (enstrophy exactly 1).
x holds sqrt(2) [Re b, Im b] over the half plane, so the Euclidean product equals the L2 product of fields.
Gradient from opt.Problem.grad (continuous adjoint), checked against finite differences in gradcheck.py.

Run: py -3.12 -I opt2.py <kappa> <T> <S> <K> <N> <dt> <iters> <out.npz> [init.npz]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opt import Problem, greedy_init  # noqa: E402

STOP_WINDOW = 20      # stop when the mean relative gain per iteration over the last 20 iterations
STOP_REL = 1e-5       # is below 1e-5
MEM = int(os.environ.get('OPT_MEM', '8'))          # L-BFGS memory (pairs kept)
RESET = int(os.environ.get('OPT_RESET', '25'))     # renormalise blocks + clear memory every RESET its; 0 = never


class Packer:
    def __init__(self, P: Problem):
        g = P.g
        self.P = P
        hp = P.band & ((g.kx > 0) | ((g.kx == 0) & (g.ky > 0)))
        self.idx = np.nonzero(hp)
        self.neg = (((-g.ky[self.idx]).astype(int)) % g.n, np.zeros_like(self.idx[1]))
        self.kx0 = g.kx[self.idx] == 0
        self.nh = self.idx[0].size

    def pack(self, A):
        c = A[:, self.idx[0], self.idx[1]]
        return np.sqrt(2) * np.concatenate([c.real, c.imag], axis=1).ravel()

    def unpack(self, x):
        S = self.P.S
        x = x.reshape(S, 2 * self.nh) / np.sqrt(2)
        c = x[:, :self.nh] + 1j * x[:, self.nh:]
        A = np.zeros((S,) + self.P.g.k2.shape, complex)
        A[:, self.idx[0], self.idx[1]] = c
        sel = self.kx0
        A[:, self.neg[0][sel], self.neg[1][sel]] = np.conj(c[:, sel])
        return A


def fg(P, pk, x):
    S = P.S
    X = x.reshape(S, -1)
    nrm = np.linalg.norm(X, axis=1)
    A = pk.unpack((X / nrm[:, None]).ravel())
    J, G = P.grad(A)
    ga = pk.pack(G).reshape(S, -1)
    a = (X / nrm[:, None])
    gb = (ga - np.sum(ga * a, axis=1)[:, None] * a) / nrm[:, None]
    return J, gb.ravel(), A


def lbfgs(P, pk, x, iters, out, mem=MEM):
    J, g, A = fg(P, pk, x)
    h0 = P.h0sq
    print(f'it 0: H-1 ratio {np.sqrt(2*J/h0):.8e}  (memory {mem}, reset every {RESET or "never"})', flush=True)
    S_, Y_ = [], []
    hist = [np.sqrt(2 * J / h0)]
    t0 = time.time()
    for it in range(1, iters + 1):
        q = g.copy()
        al = []
        for s, y in reversed(list(zip(S_, Y_))):
            a = s @ q / (y @ s)
            al.append(a)
            q -= a * y
        if Y_:
            q *= (S_[-1] @ Y_[-1]) / (Y_[-1] @ Y_[-1])
        else:
            q *= 0.05 / np.linalg.norm(q)
        for (s, y), a in zip(zip(S_, Y_), reversed(al)):
            b = y @ q / (y @ s)
            q += (a - b) * s
        d = -q
        if d @ g >= 0:
            d = -g * 0.05 / np.linalg.norm(g)
            S_, Y_ = [], []
        step = 1.0
        while True:
            xn = x + step * d
            Jn, gn, An = fg(P, pk, xn)
            if Jn <= J + 1e-4 * step * (d @ g):
                break
            step *= 0.3
            if step < 1e-8:
                print('line search failed; restart memory', flush=True)
                S_, Y_ = [], []
                xn, Jn, gn, An = x, J, g, A
                break
        s, y = xn - x, gn - g
        if s @ y > 1e-16:
            S_.append(s)
            Y_.append(y)
            if len(S_) > mem:
                S_.pop(0)
                Y_.pop(0)
        x, J, g, A = xn, Jn, gn, An
        print(f'it {it}: H-1 ratio {np.sqrt(2*J/h0):.8e}  step {step:.3g}  |g| {np.linalg.norm(g):.3e}  '
              f'({time.time()-t0:.0f} s)', flush=True)
        hist.append(np.sqrt(2 * J / h0))
        if len(hist) > STOP_WINDOW and (hist[-STOP_WINDOW - 1] - hist[-1]) / hist[-1] < STOP_REL * STOP_WINDOW:
            print(f'converged: relative gain over the last {STOP_WINDOW} iterations below '
                  f'{STOP_REL:g} per iteration', flush=True)
            break
        if it % 5 == 0:
            np.savez(out, A=A, kappa=P.kappa, T=P.T, S=P.S, K=int(sys.argv[4]))
        if it % 25 == 0 and not RESET:    # block norms drift up slowly (steps are tangent); watch them
            nr = np.linalg.norm(x.reshape(P.S, -1), axis=1)
            print(f'   block norms {nr.min():.4f} .. {nr.max():.4f}', flush=True)
        if RESET and it % RESET == 0:      # renormalise the blocks, restart the memory
            X = x.reshape(P.S, -1)
            x = (X / np.linalg.norm(X, axis=1)[:, None]).ravel()
            J, g, A = fg(P, pk, x)
            S_, Y_ = [], []
    np.savez(out, A=A, kappa=P.kappa, T=P.T, S=P.S, K=int(sys.argv[4]))


def main():
    kappa, T, S, K, n, dt, iters = (float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                                    int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]))
    out = Path(sys.argv[8])
    P = Problem(kappa, T, S, K, n, dt)
    pk = Packer(P)
    if len(sys.argv) > 9:
        A0 = np.load(sys.argv[9])['A']
        if A0.shape[1:] != P.g.k2.shape:          # move band coefficients to the new grid
            n0 = A0.shape[1]
            B = np.zeros((S,) + P.g.k2.shape, complex)
            for p in range(0, K + 1):
                for q in range(-K, K + 1):
                    B[:, q % n, p] = A0[:, q % n0, p]
            A0 = np.where(P.band, B, 0)
    else:
        A0 = greedy_init(P, K)
    x = pk.pack(P.normalize(A0.copy()))
    lbfgs(P, pk, x, iters, out)


if __name__ == '__main__':
    main()
