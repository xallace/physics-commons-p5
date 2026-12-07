"""MIX-T2-K4 (Physics Commons P5): forward solve and adjoint gradient on numpy or CuPy, plus the L-BFGS driver.

Port of proto.py, opt.py and opt2.py in this folder (state 2026-12-07).
Backends: 'numpy' and 'cupy' (Problem, the same code with the array module as a parameter) and 'jax'
(ProblemJax: the same operations, with the whole time loop compiled by jax.jit / lax.scan, float64).
The numerics are those of the originals (integrating-factor RK4, 2/3 dealiasing, continuous adjoint, L-BFGS on
the product of enstrophy spheres); only constants of the time step (exp factors, i*k) are computed once.
On the CPU the numpy path is bitwise equal to opt.py/opt2.py; the JAX path agrees to 6e-15 (objective) and 4e-13
(gradient) relative. Use: mix.lbfgs(mix.problem_from(start_npz, 'jax'), start_npz, out_npz, log_txt, iters), where
start_npz holds A (as written by opt2.py) plus kappa, T, S, K, n, dt.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np


def array_module(backend: str):
    if backend == 'numpy':
        return np
    if backend == 'cupy':
        import cupy
        return cupy
    raise ValueError(f'unknown backend {backend!r}')


def to_host(xp, a):
    return a if xp is np else xp.asnumpy(a)


class Grid:
    def __init__(self, n: int, xp):
        self.n, self.xp = n, xp
        k = np.fft.fftfreq(n, 1.0 / n)
        kr = np.fft.rfftfreq(n, 1.0 / n)
        kx = kr[None, :] * np.ones((n, 1))                # x along axis 1 (rfft axis)
        ky = k[:, None] * np.ones((1, kr.size))
        k2 = kx ** 2 + ky ** 2
        k2inv = np.where(k2 > 0, 1.0 / np.where(k2 > 0, k2, 1), 0.0)
        kmax = n // 3
        dealias = (np.abs(kx) <= kmax) & (np.abs(ky) <= kmax)
        x = np.arange(n) * 2 * np.pi / n
        self.X, _ = np.meshgrid(x, x)                      # host, Y varies along axis 0
        w = np.full(kr.size, 2.0)                          # Parseval weights for rfft
        w[0] = 1.0
        if n % 2 == 0:
            w[-1] = 1.0
        w = w[None, :] * np.ones((n, 1))
        self.host = {'kx': kx, 'ky': ky, 'k2': k2, 'k2inv': k2inv, 'w': w, 'dealias': dealias}
        d = xp.asarray
        self.kx, self.ky, self.k2, self.k2inv, self.w = d(kx), d(ky), d(k2), d(k2inv), d(w)
        self.ikx, self.iky = d(1j * kx), d(1j * ky)
        self.dealias = d(dealias)

    def fwd(self, f):
        return self.xp.fft.rfft2(f) / self.n ** 2

    def inv(self, fh):
        return self.xp.fft.irfft2(fh * self.n ** 2, s=(self.n, self.n))

    def norm2(self, fh, weight=None):
        a = self.xp.abs(fh) ** 2 * self.w
        if weight is not None:
            a = a * weight
        return float(self.xp.sqrt(a.sum()))


class Problem:
    """Objective J = 1/2 ||theta(T)||_{H^-1}^2 and its gradient w.r.t. the band vorticity of every slab."""

    def __init__(self, kappa, T, S, K, n, dt, backend='numpy'):
        xp = self.xp = array_module(backend)
        self.g = g = Grid(n, xp)
        h = g.host
        self.band_host = (np.abs(h['kx']) <= K) & (np.abs(h['ky']) <= K) & (h['k2'] > 0)
        self.band = xp.asarray(self.band_host)
        self.kappa, self.T, self.S, self.K, self.n = kappa, T, S, K, n
        self.m = max(1, int(np.ceil(T / S / dt)))
        self.dt = T / S / self.m
        self.th0 = g.fwd(xp.asarray(np.sin(g.X)))
        self.h0sq = g.norm2(self.th0, g.k2inv) ** 2
        self.e2 = xp.exp(-kappa * g.k2 * self.dt / 2)
        self.e1 = self.e2 * self.e2

    # --- spectral solver (proto.py) ---
    def velocity(self, psih):
        g = self.g
        return g.inv(g.iky * psih), g.inv(-g.ikx * psih)

    def rhs(self, th, u, v):
        g = self.g
        tx = g.inv(g.ikx * th)
        ty = g.inv(g.iky * th)
        return -g.fwd(u * tx + v * ty) * g.dealias

    def step(self, th, u, v):
        e1, e2, dt = self.e1, self.e2, self.dt
        a = self.rhs(th, u, v)
        b = self.rhs(e2 * (th + dt / 2 * a), u, v)
        c = self.rhs(e2 * th + dt / 2 * b, u, v)
        d = self.rhs(e1 * th + dt * e2 * c, u, v)
        return e1 * th + dt / 6 * (e1 * a + 2 * e2 * (b + c) + d)

    def curl_prod(self, lam, th):
        """FFT of curl(lambda grad theta) = d_x(lambda d_y theta) - d_y(lambda d_x theta)."""
        g = self.g
        L = g.inv(lam)
        w1 = g.fwd(L * g.inv(g.ikx * th))
        w2 = g.fwd(L * g.inv(g.iky * th))
        return g.ikx * w2 - g.iky * w1

    # --- objective and adjoint gradient (opt.py) ---
    def psi(self, a):
        return self.xp.where(self.band, a * self.g.k2inv, 0)

    def forward(self, A):
        g, th, starts = self.g, self.th0, []
        for s in range(self.S):
            starts.append(th)
            u, v = self.velocity(self.psi(A[s]))
            for _ in range(self.m):
                th = self.step(th, u, v)
        return 0.5 * g.norm2(th, g.k2inv) ** 2, th, starts

    def grad(self, A_host):
        """J and dJ/dA for host array A (S, n, n//2+1); G is returned on the host."""
        xp, g = self.xp, self.g
        A = xp.asarray(A_host)
        J, thT, starts = self.forward(A)
        lam = thT * g.k2inv
        G = xp.zeros_like(A)
        for s in range(self.S - 1, -1, -1):
            u, v = self.velocity(self.psi(A[s]))
            ths = [starts[s]]
            for _ in range(self.m):
                ths.append(self.step(ths[-1], u, v))
            acc = 0.5 * self.curl_prod(lam, ths[-1])
            mu, mv = -u, -v
            for j in range(self.m - 1, -1, -1):
                lam = self.step(lam, mu, mv)
                c = self.curl_prod(lam, ths[j])
                acc = acc + (0.5 if j == 0 else 1.0) * c
            Gpsi = -acc * self.dt
            G[s] = xp.where(self.band, Gpsi * g.k2inv, 0)   # chain rule a = |k|^2 psi
        return J, to_host(xp, G)

    def ratio(self, J):
        """The score M = ||theta(T)||_{H^-1} / ||theta(0)||_{H^-1}."""
        return float(np.sqrt(2 * J / self.h0sq))


class ProblemJax:
    """Same objective and continuous-adjoint gradient as Problem, compiled as a whole with JAX (float64)."""

    def __init__(self, kappa, T, S, K, n, dt):
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        from jax import lax

        self.g = g = Grid(n, np)                           # host arrays (packing, normalisation)
        h = g.host
        self.xp = None
        self.band_host = (np.abs(h['kx']) <= K) & (np.abs(h['ky']) <= K) & (h['k2'] > 0)
        self.kappa, self.T, self.S, self.K, self.n = kappa, T, S, K, n
        self.m = m = max(1, int(np.ceil(T / S / dt)))
        self.dt = dts = T / S / m
        th0 = np.fft.rfft2(np.sin(g.X)) / n ** 2
        self.h0sq = g.norm2(th0, h['k2inv']) ** 2
        e2h = np.exp(-kappa * h['k2'] * dts / 2)

        c = jnp.asarray
        ikx, iky, k2inv, w = c(1j * h['kx']), c(1j * h['ky']), c(h['k2inv']), c(h['w'])
        deal, band = c(h['dealias'].astype(float)), c(self.band_host)
        e2, e1 = c(e2h), c(e2h * e2h)
        th0j = c(th0)
        N2 = n ** 2
        assert th0j.dtype == jnp.complex128, 'float64 is not active in JAX'

        def fwd(f):
            return jnp.fft.rfft2(f) / N2

        def inv(fh):
            return jnp.fft.irfft2(fh * N2, s=(n, n))

        def rhs(th, u, v):
            tx = inv(ikx * th)
            ty = inv(iky * th)
            return -fwd(u * tx + v * ty) * deal

        def step(th, u, v):
            a = rhs(th, u, v)
            b = rhs(e2 * (th + dts / 2 * a), u, v)
            cc = rhs(e2 * th + dts / 2 * b, u, v)
            d = rhs(e1 * th + dts * e2 * cc, u, v)
            return e1 * th + dts / 6 * (e1 * a + 2 * e2 * (b + cc) + d)

        def velocity(a):
            psih = jnp.where(band, a * k2inv, 0)
            return inv(iky * psih), inv(-ikx * psih)

        def curl_prod(lam, th):
            L = inv(lam)
            w1 = fwd(L * inv(ikx * th))
            w2 = fwd(L * inv(iky * th))
            return ikx * w2 - iky * w1

        wts = np.ones(m)
        wts[0] = 0.5                                       # trapezoid weight of the slab start (j = 0)

        def grad(A):
            def slab_fwd(th, a):
                u, v = velocity(a)
                return lax.fori_loop(0, m, lambda _, t: step(t, u, v), th), th

            thT, starts = lax.scan(slab_fwd, th0j, A)
            J = 0.5 * jnp.sqrt(jnp.sum(jnp.abs(thT) ** 2 * w * k2inv)) ** 2

            def slab_bwd(lam, xs):
                a, th_s = xs
                u, v = velocity(a)

                def fstep(t, _):
                    t2 = step(t, u, v)
                    return t2, t2

                _, tail = lax.scan(fstep, th_s, None, length=m)
                ths = jnp.concatenate([th_s[None], tail])   # theta at the m+1 times of the slab
                acc0 = 0.5 * curl_prod(lam, ths[m])
                mu, mv = -u, -v

                def bstep(carry, xs2):
                    lam_, acc = carry
                    th_j, wj = xs2
                    lam_ = step(lam_, mu, mv)
                    return (lam_, acc + wj * curl_prod(lam_, th_j)), None

                (lam_end, acc), _ = lax.scan(bstep, (lam, acc0), (ths[:m], c(wts)), reverse=True)
                return lam_end, jnp.where(band, (-acc * dts) * k2inv, 0)

            _, G = lax.scan(slab_bwd, thT * k2inv, (A, starts), reverse=True)
            return J, G

        self._grad = jax.jit(grad)
        self._jnp = jnp

    def grad(self, A_host):
        J, G = self._grad(self._jnp.asarray(A_host))
        return float(J), np.asarray(G)

    def ratio(self, J):
        return float(np.sqrt(2 * J / self.h0sq))


# --- L-BFGS on the product of spheres (opt2.py) ---
class Packer:
    def __init__(self, P: Problem):
        h = P.g.host
        self.P, self.n = P, P.n
        hp = P.band_host & ((h['kx'] > 0) | ((h['kx'] == 0) & (h['ky'] > 0)))
        self.idx = np.nonzero(hp)
        self.neg = (((-h['ky'][self.idx]).astype(int)) % P.n, np.zeros_like(self.idx[1]))
        self.kx0 = h['kx'][self.idx] == 0
        self.nh = self.idx[0].size
        self.shape = h['k2'].shape

    def pack(self, A):
        c = A[:, self.idx[0], self.idx[1]]
        return np.sqrt(2) * np.concatenate([c.real, c.imag], axis=1).ravel()

    def unpack(self, x):
        S = self.P.S
        x = x.reshape(S, 2 * self.nh) / np.sqrt(2)
        c = x[:, :self.nh] + 1j * x[:, self.nh:]
        A = np.zeros((S,) + self.shape, complex)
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
    a = X / nrm[:, None]
    gb = (ga - np.sum(ga * a, axis=1)[:, None] * a) / nrm[:, None]
    return J, gb.ravel(), A


def normalize(P, A):
    w = P.g.host['w']
    for s in range(P.S):
        A[s] = A[s] / np.sqrt(float(np.real(np.sum(w * np.conj(A[s]) * A[s]))))
    return A


def save_state(out: Path, P, A):
    """Atomic save in the format opt2.py reads as init file (key A plus parameters)."""
    tmp = out.with_name(out.stem + '.tmp.npz')
    np.savez_compressed(tmp, A=A, kappa=P.kappa, T=P.T, S=P.S, K=P.K)
    os.replace(tmp, out)


def lbfgs(P, start_npz, out_npz, log_txt, iters, mem=20, reset=0, stop_window=20, stop_rel=1e-5, info=None):
    """opt2.lbfgs with memory 20 and no reset (the settings of the local run since 05:32 on 07.12.2026).

    If info is a dict, it receives 'converged' (stopping rule met) and 'iterations'."""
    if info is not None:
        info.update(converged=False, iterations=0)
    out, logf = Path(out_npz), open(log_txt, 'a', encoding='utf-8')

    def say(msg):
        print(msg, flush=True)
        print(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {msg}', file=logf, flush=True)

    pk = Packer(P)
    x = pk.pack(normalize(P, np.load(start_npz)['A'].copy()))
    J, g, A = fg(P, pk, x)
    say(f'it 0: H-1 ratio {P.ratio(J):.8e}  (start {start_npz}, memory {mem}, reset every {reset or "never"})')
    S_, Y_, hist, t0 = [], [], [P.ratio(J)], time.time()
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
                say('line search failed; restart memory')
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
        say(f'it {it}: H-1 ratio {P.ratio(J):.8e}  step {step:.3g}  |g| {np.linalg.norm(g):.3e}  '
            f'({time.time()-t0:.0f} s)')
        hist.append(P.ratio(J))
        if info is not None:
            info['iterations'] = it
        if len(hist) > stop_window and (hist[-stop_window - 1] - hist[-1]) / hist[-1] < stop_rel * stop_window:
            say(f'converged: relative gain over the last {stop_window} iterations below {stop_rel:g} per iteration')
            if info is not None:
                info['converged'] = True
            break
        if it % 5 == 0:
            save_state(out, P, A)
        if reset and it % reset == 0:
            X = x.reshape(P.S, -1)
            x = (X / np.linalg.norm(X, axis=1)[:, None]).ravel()
            J, g, A = fg(P, pk, x)
            S_, Y_ = [], []
    save_state(out, P, A)
    logf.close()
    return P.ratio(J)


def campaign(folder, runs, backend='jax', iters=3000, params='mix_t2k4_start.npz'):
    """Several L-BFGS searches one after another, resumable after an interruption.

    runs: list of (name, start file in folder). Per run: mix_t2k4_<name>_run.npz (checkpoint every 5 iterations),
    mix_t2k4_<name>_run.log, and mix_t2k4_<name>_done.json when it has finished (converged or iters reached).
    Finished runs are skipped; an interrupted run resumes from its checkpoint (the L-BFGS memory starts afresh)."""
    folder = Path(folder)
    P = problem_from(folder / params, backend)
    results = {}
    for name, start in runs:
        done = folder / f'mix_t2k4_{name}_done.json'
        if done.exists():
            results[name] = json.loads(done.read_text(encoding='utf-8'))
            print(f'{name}: already finished, M = {results[name]["M"]:.8e}', flush=True)
            continue
        out = folder / f'mix_t2k4_{name}_run.npz'
        src = out if out.exists() else folder / start
        print(f'{name}: start from {src.name}', flush=True)
        info, t = {}, time.time()
        M = lbfgs(P, src, out, folder / f'mix_t2k4_{name}_run.log', iters, info=info)
        results[name] = {'M': M, 'converged': info['converged'], 'iterations_last_leg': info['iterations'],
                         'start': start, 'resumed_from': src.name, 'seconds_last_leg': round(time.time() - t),
                         'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
        done.write_text(json.dumps(results[name], indent=1), encoding='utf-8')
    return results


def problem_from(npz_path, backend):
    d = np.load(npz_path)
    args = (float(d['kappa']), float(d['T']), int(d['S']), int(d['K']), int(d['n']), float(d['dt']))
    return ProblemJax(*args) if backend == 'jax' else Problem(*args, backend)


def benchmark(start_npz, ref_npz, result_json, backend='cupy', repeats=3):
    """Time one objective+gradient evaluation (= one L-BFGS iteration with step 1) and compare with the CPU reference."""
    t = time.perf_counter()
    P = problem_from(start_npz, backend)
    A = np.load(start_npz)['A']
    t_setup = time.perf_counter() - t
    t = time.perf_counter()
    J, G = P.grad(A)                                   # first call includes FFT plans and kernel compilation
    t_first = time.perf_counter() - t
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        J, G = P.grad(A)
        times.append(time.perf_counter() - t)
    ref = np.load(ref_npz)
    g_ref, g_new = ref['G_band'], G[:, P.band_host]
    res = {
        'backend': backend,
        'device': device_name(backend),
        'setup_s': round(t_setup, 3),
        'first_grad_s': round(t_first, 3),
        'grad_s': [round(x, 3) for x in times],
        'grad_s_best': round(min(times), 3),
        'cpu_reference_grad_s': float(ref['t_grad_cpu']),
        'speedup_vs_local_cpu': round(float(ref['t_grad_cpu']) / min(times), 2),
        'M': P.ratio(J),
        'M_reference': float(ref['M']),
        'J_rel_diff': abs(J - float(ref['J'])) / float(ref['J']),
        'G_rel_diff': float(np.max(np.abs(g_new - g_ref)) / np.max(np.abs(g_ref))),
    }
    res['values_ok'] = bool(res['J_rel_diff'] < 1e-9 and res['G_rel_diff'] < 1e-7)
    res['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(result_json, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    return res


def device_name(backend):
    if backend == 'jax':
        import jax
        d = jax.devices()[0]
        return f'{d.device_kind} (JAX {d.platform})'
    if backend != 'cupy':
        return 'CPU (numpy)'
    import cupy
    name = cupy.cuda.runtime.getDeviceProperties(0)['name']
    return name.decode() if isinstance(name, bytes) else str(name)
