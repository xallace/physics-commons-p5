"""Prototype: passive scalar on the 2pi-torus, stirred by band-limited flows held constant on time slabs.

d_t theta + u . grad theta = kappa lap theta,  theta0 = sin x,  u = (d_y psi, -d_x psi),
enstrophy <|grad u|^2> = sum_k |k|^4 |psi_k|^2 <= 1 on every slab (psi_k = fft2(psi)/N^2),
modes |kx|, |ky| <= K.  Greedy = local-in-time optimal flow of Lin, Thiffeault & Doering (2011),
restricted to the band and frozen for one slab.  Spectral solver: integrating-factor RK4, 2/3 dealiasing.

Run: py -3.12 -I proto.py  (prints H^-1 / L2 at T for a few resolutions)
"""
from __future__ import annotations

import sys
import time

import numpy as np


class Grid:
    def __init__(self, n: int):
        self.n = n
        k = np.fft.fftfreq(n, 1.0 / n)
        kr = np.fft.rfftfreq(n, 1.0 / n)
        self.kx = kr[None, :] * np.ones((n, 1))          # x along axis 1 (rfft axis)
        self.ky = k[:, None] * np.ones((1, kr.size))
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k2inv = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1), 0.0)
        kmax = n // 3
        self.dealias = (np.abs(self.kx) <= kmax) & (np.abs(self.ky) <= kmax)
        x = np.arange(n) * 2 * np.pi / n
        self.X, self.Y = np.meshgrid(x, x)                 # Y varies along axis 0
        # weights for Parseval with rfft (columns 1..n/2-1 count twice)
        w = np.full(kr.size, 2.0)
        w[0] = 1.0
        if n % 2 == 0:
            w[-1] = 1.0
        self.w = w[None, :] * np.ones((n, 1))

    def fwd(self, f):
        return np.fft.rfft2(f) / self.n ** 2

    def inv(self, fh):
        return np.fft.irfft2(fh * self.n ** 2, s=(self.n, self.n))

    def norm2(self, fh, weight=None):
        a = np.abs(fh) ** 2 * self.w
        if weight is not None:
            a = a * weight
        return float(np.sqrt(a.sum()))


def band_mask(g: Grid, K: int):
    return (np.abs(g.kx) <= K) & (np.abs(g.ky) <= K) & (g.k2 > 0)


def velocity(g: Grid, psih):
    u = g.inv(1j * g.ky * psih)
    v = g.inv(-1j * g.kx * psih)
    return u, v


def enstrophy(g: Grid, psih):
    return g.norm2(psih, g.k2 ** 2) ** 2


def rhs(g: Grid, th, u, v):
    tx = g.inv(1j * g.kx * th)
    ty = g.inv(1j * g.ky * th)
    return -g.fwd(u * tx + v * ty) * g.dealias


def step_if_rk4(g: Grid, th, u, v, kappa, dt):
    e2 = np.exp(-kappa * g.k2 * dt / 2)
    e1 = e2 * e2
    a = rhs(g, th, u, v)
    b = rhs(g, e2 * (th + dt / 2 * a), u, v)
    c = rhs(g, e2 * th + dt / 2 * b, u, v)
    d = rhs(g, e1 * th + dt * e2 * c, u, v)
    return e1 * th + dt / 6 * (e1 * a + 2 * e2 * (b + c) + d)


def greedy_psi(g: Grid, th, band):
    """Band-limited flow with enstrophy 1 that maximises the instantaneous decay of ||theta||_{H^-1}."""
    phi = -g.k2inv * th                                   # lap^-1 theta
    t = g.inv(th)
    w1 = t * g.inv(1j * g.kx * phi)
    w2 = t * g.inv(1j * g.ky * phi)
    q = 1j * g.kx * g.fwd(w2) - 1j * g.ky * g.fwd(w1)     # curl of theta grad phi
    psih = np.where(band, q * g.k2inv ** 2, 0)
    s = g.norm2(psih, g.k2 ** 2)
    if s < 1e-14:
        return None
    return psih / s


def seed_psi(g: Grid):
    psih = g.fwd(np.sqrt(2.0) * np.sin(g.Y))            # shear u = sqrt2 cos y, enstrophy 1
    return psih


def run(n, kappa, T, S, K, dt_target, mode='greedy', psis=None, verbose=False):
    g = Grid(n)
    band = band_mask(g, K)
    th = g.fwd(np.sin(g.X))
    h0 = g.norm2(th, g.k2inv)
    slab = T / S
    m = max(1, int(np.ceil(slab / dt_target)))
    dt = slab / m
    used = []
    for s in range(S):
        if psis is not None:
            psih = psis[s]
        else:
            psih = greedy_psi(g, th, band) if s > 0 else None
            if psih is None:
                psih = seed_psi(g)
        used.append(psih)
        u, v = velocity(g, psih)
        for _ in range(m):
            th = step_if_rk4(g, th, u, v, kappa, dt)
        if verbose and (s + 1) % max(1, S // 10) == 0:
            print(f'  t={slab*(s+1):.3f}  H-1={g.norm2(th, g.k2inv)/h0:.6e}  L2={g.norm2(th)/g.norm2(g.fwd(np.sin(g.X))):.6e}')
    return g.norm2(th, g.k2inv) / h0, g.norm2(th) / np.sqrt(0.5), used, g


if __name__ == '__main__':
    kappa = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    S = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    for n, dt in [(128, 0.01), (256, 0.005), (256, 0.0025)]:
        t0 = time.time()
        h, l2, _, _ = run(n, kappa, T, S, K, dt, verbose=(n == 256 and dt == 0.005))
        print(f'N={n} dt={dt}: H-1(T)/H-1(0) = {h:.10e}  L2 ratio = {l2:.10e}   ({time.time()-t0:.1f} s)')
