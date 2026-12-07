#!/usr/bin/env python3
"""check.py: certified mix-norm of a stirring protocol on the 2pi-torus (Physics Commons candidate, draft).

Problem (all quantities nondimensional, domain T^2 = [0, 2pi)^2, < f > = spatial mean):
  d_t theta + u . grad theta = kappa lap theta,   theta(x, y, 0) = sin x,   0 <= t <= T,
  u = (d_y psi, -d_x psi), psi constant on each of S equal time slabs [s T/S, (s+1) T/S),
  psi_s(x, y) = sum_{|p|, |q| <= K} A_s[p, q] cos(p x + q y) + B_s[p, q] sin(p x + q y),
  enstrophy budget on every slab: < |grad u|^2 > = < (lap psi_s)^2 > <= 1.
  Score (lower is better): M = ||theta(T)||_{H^-1} / ||theta(0)||_{H^-1},  ||f||_{H^-1}^2 = sum_k |f_k|^2 / |k|^2.

Certificate: the checker never trusts submitted numbers.
  1. Every slab is folded onto the half-plane of wave vectors and scaled by c_s = min(1, ...) so that the
     enstrophy of the coefficients actually used is <= 1 in exact rational arithmetic.
  2. Time stepping by Taylor polynomials: on a step of length h inside a slab (u constant there),
        theta_h(t_n + tau) = sum_{j=0..p} tau^j L^j theta_n / j!,   L = -u . grad + kappa lap,
     with all products of trigonometric polynomials computed without aliasing (FFT grid large enough).
     Its residual is exactly r(tau) = -(tau^p / p!) L^{p+1} theta_n, so int_step ||r||_{L2} = ||h^{p+1} L^{p+1}
     theta_n / (p+1)!||_{L2}.  After each step theta_h is truncated to |kx|, |ky| <= Nc; the dropped tail
     is a jump of the approximation and is added to the error in full.  Each slab starts with steps_per_slab
     steps; while a step's residual exceeds step_res_rel * ||theta_n|| (the step is too long for the retained
     modes, typically for fast flows), the slab is recomputed with twice as many steps (at most max_doublings
     times).  The choice of steps depends only on the submission; the bound below holds for any choice.
  3. The error e = theta - theta_h obeys d_t e + u . grad e - kappa lap e = -r (plus the jumps), and
     incompressibility gives d||e||_{L2}/dt <= ||r||_{L2}.  Hence
        ||theta(T)||_{H^-1} <= ||theta_h(T)||_{H^-1} + ||e(T)||_{L2}       (|k| >= 1 for mean-zero fields)
                            <= ||theta_h(T)||_{H^-1} + sum_steps (residual + tail) + rounding allowance.
     M_cert = that bound / ||sin x||_{H^-1} is graded.  Under-resolution only raises M_cert.
  The rounding allowance is a conservative estimate for float64 FFT arithmetic, not an interval proof.

Usage: python3 -I check.py <submission.json> [--quiet]
Tests: python3 -I tests/test_check.py
Prints a JSON verdict as the last line.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from fractions import Fraction

import numpy as np

try:                                    # threaded FFTs when scipy is there (the Judge has it); numpy otherwise
    import scipy.fft as _sfft
    _WORKERS = int(os.environ.get("RSI_CHECK_THREADS") or os.cpu_count() or 1)

    def _irfft2(a, s):
        return _sfft.irfft2(a, s=s, workers=_WORKERS)

    def _rfft2(a):
        return _sfft.rfft2(a, workers=_WORKERS)
except ImportError:                     # pragma: no cover
    def _irfft2(a, s):
        return np.fft.irfft2(a, s=s)

    def _rfft2(a):
        return np.fft.rfft2(a)

# ---------------------------------------------------------------- instance (pinned)
INSTANCE = {
    "id": "MIX-T2-K4",
    "kappa": 1e-3,          # diffusivity (Peclet number 1000 in units of the rms rate of strain and 1/rad)
    "T": 10.0,              # final time
    "S": 100,               # number of slabs (slab length T/S = 0.1)
    "K": 4,                 # |p|, |q| <= K
}
CHECKER = {
    "Nc": 192,              # retained modes |kx|, |ky| <= Nc
    "p": 10,                # Taylor order in time
    "steps_per_slab": 8,    # h = 0.0125 at first
    "step_res_rel": 1e-9,   # a slab is redone with twice as many steps while a step's residual exceeds this
    "max_doublings": 5,     # times ||theta_n||; at most 8 * 2^5 = 256 steps per slab
    "rounding_rel": 1e-13,  # rounding allowance per step, relative to the norms involved
}
RECORD = {                  # 8-decimal strings; record_cutoff = record_M * (1 - 1e-3) rounded down to 8 decimals
    "record_M": "0.00762911",
    "record_cutoff": "0.00762148",
    "source": "record/record_submission.json",
}


def cutoff_from(record_m):
    return str((Decimal(record_m) * (1 - Decimal("1e-3"))).quantize(Decimal("1e-8"), rounding=ROUND_FLOOR))
MAX_BYTES = 16 * 2 ** 20
DIVERGED = 1.0          # stop once the certified error exceeds ||theta0||_{H^-1} (M_cert > 1 is never useful)
ALLOWED_KEYS = {"slabs", "comment"}


class Invalid(Exception):
    pass


# ---------------------------------------------------------------- input
def load_submission(path):
    raw = open(path, "rb").read()
    if len(raw) > MAX_BYTES:
        raise Invalid(f"file larger than {MAX_BYTES} bytes")
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]

    def bad_const(name):
        raise Invalid(f"non-finite number {name} in JSON")

    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=bad_const)
    except (UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise Invalid(f"not valid UTF-8 JSON: {ex}")
    if not isinstance(data, dict):
        raise Invalid("top level must be a JSON object")
    extra = set(data) - ALLOWED_KEYS
    if extra:
        raise Invalid(f"unknown keys {sorted(extra)}")
    if "comment" in data and (not isinstance(data["comment"], str) or len(data["comment"]) > 2000):
        raise Invalid("comment must be a string of at most 2000 characters")
    slabs = data.get("slabs")
    S, K = INSTANCE["S"], INSTANCE["K"]
    if not isinstance(slabs, list) or len(slabs) != S:
        raise Invalid(f"'slabs' must be a list of exactly {S} entries")
    n = 2 * K + 1
    out = []
    for s, sl in enumerate(slabs):
        if not isinstance(sl, dict) or set(sl) != {"cos", "sin"}:
            raise Invalid(f"slab {s}: must be an object with exactly the keys 'cos' and 'sin'")
        arrs = []
        for key in ("cos", "sin"):
            a = sl[key]
            if not (isinstance(a, list) and len(a) == n and all(isinstance(r, list) and len(r) == n for r in a)):
                raise Invalid(f"slab {s}: '{key}' must be a {n} x {n} array")
            for r in a:
                for x in r:
                    if isinstance(x, bool) or not isinstance(x, (int, float)):
                        raise Invalid(f"slab {s}: '{key}' holds a non-number")
                    if not math.isfinite(float(x)):
                        raise Invalid(f"slab {s}: '{key}' holds a non-finite number")
            arrs.append([[float(x) for x in r] for r in a])
        out.append(arrs)
    return out


def half_plane(K):
    """Wave vectors (p, q) with p > 0, or p == 0 and q > 0."""
    return [(p, q) for p in range(0, K + 1) for q in range(-K, K + 1) if p > 0 or q > 0]


def fold(cos_a, sin_a, K):
    """Fold full (2K+1)^2 arrays onto the half plane: cos(-k.x) = cos(k.x), sin(-k.x) = -sin(k.x)."""
    res = {}
    for (p, q) in half_plane(K):
        A = cos_a[p + K][q + K] + cos_a[-p + K][-q + K]
        B = sin_a[p + K][q + K] - sin_a[-p + K][-q + K]
        res[(p, q)] = (A, B)
    return res


def enstrophy_exact(coef):
    """< (lap psi)^2 > = sum |k|^4 (A^2 + B^2) / 2, exact for the float coefficients."""
    tot = Fraction(0)
    for (p, q), (A, B) in coef.items():
        k4 = (p * p + q * q) ** 2
        tot += Fraction(k4) * (Fraction(A) ** 2 + Fraction(B) ** 2) / 2
    return tot


def scale_to_budget(coef):
    E = enstrophy_exact(coef)
    if E <= 1:
        return coef, float(E), 1.0
    c = 1.0 / math.sqrt(float(E))
    while True:
        scaled = {k: (A * c, B * c) for k, (A, B) in coef.items()}
        if enstrophy_exact(scaled) <= 1:
            return scaled, float(E), c
        c *= 1 - 2 ** -50


# ---------------------------------------------------------------- spectral algebra
def fft_size(dmax):
    """Smallest even size >= 2*dmax + 2 with factors 2, 3, 5 only."""
    m = 2 * dmax + 2
    while True:
        x = m
        for f in (2, 3, 5):
            while x % f == 0:
                x //= f
        if x == 1 and m % 2 == 0:
            return m
        m += 1


class Spectral:
    def __init__(self, M, Nc):
        self.M = M
        ky = np.fft.fftfreq(M, 1.0 / M)
        kx = np.fft.rfftfreq(M, 1.0 / M)
        self.kx = np.broadcast_to(kx[None, :], (M, kx.size)).copy()
        self.ky = np.broadcast_to(ky[:, None], (M, kx.size)).copy()
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k2inv = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)
        w = np.full(kx.size, 2.0)
        w[0] = 1.0
        w[-1] = 1.0                      # M even: Nyquist column counted once (always zero here)
        self.w = np.broadcast_to(w[None, :], self.k2.shape).copy()
        self.keep = (np.abs(self.kx) <= Nc) & (np.abs(self.ky) <= Nc)

    def to_grid(self, fh):
        return _irfft2(fh, (self.M, self.M)) * (self.M * self.M)

    def to_spec(self, f):
        return _rfft2(f) / (self.M * self.M)

    def l2(self, fh):
        return math.sqrt(float(np.sum(self.w * (fh.real ** 2 + fh.imag ** 2))))

    def hm1(self, fh):
        return math.sqrt(float(np.sum(self.w * self.k2inv * (fh.real ** 2 + fh.imag ** 2))))


def psi_spec(sp, coef):
    """rfft-layout coefficients of psi = sum_H A cos(k.x) + B sin(k.x):
    psi_hat(p, q) = (A - iB)/2 and psi_hat(-p, -q) = (A + iB)/2; only kx >= 0 is stored."""
    M = sp.M
    ph = np.zeros(sp.k2.shape, complex)
    for (p, q), (A, B) in coef.items():
        ph[q % M, p] += (A - 1j * B) / 2
        if p == 0:
            ph[(-q) % M, 0] += (A + 1j * B) / 2
    return ph


def velocity_spec(sp, coef):
    ph = psi_spec(sp, coef)
    return 1j * sp.ky * ph, -1j * sp.kx * ph          # u = d_y psi, v = -d_x psi


def apply_L(sp, fh, ug, vg, kappa):
    fx = sp.to_grid(1j * sp.kx * fh)
    fy = sp.to_grid(1j * sp.ky * fh)
    return -sp.to_spec(ug * fx + vg * fy) - kappa * sp.k2 * fh


# ---------------------------------------------------------------- the check
def pin(x):
    """The pinned score: x rounded up to 8 decimals (exact decimal arithmetic on the float's binary value)."""
    return float(Decimal(x).quantize(Decimal("1e-8"), rounding=ROUND_CEILING))


def record_status(m_pinned):
    """New record if the pinned score is at most record_cutoff (both 8-decimal numbers)."""
    if RECORD["record_cutoff"] is None or m_pinned is None:
        return None
    return Decimal(repr(m_pinned)) <= Decimal(RECORD["record_cutoff"])


def _slab(sp, th, ug, vg, kappa, h, m, p, chk):
    """m Taylor steps of length h with a frozen flow. Every step adds its exact residual integral and its
    truncated tail to the error; ok is False if a step's residual exceeds step_res_rel times ||theta_n||, the
    sign that h is too long for the retained modes (the certificate stays valid either way)."""
    err_res = err_tail = err_round = 0.0
    ok = True
    for _ in range(m):
        w = th
        acc = th.copy()
        n0 = sp.l2(th)
        norms = n0
        for j in range(1, p + 2):
            w = (h / j) * apply_L(sp, w, ug, vg, kappa)
            nj = sp.l2(w)
            norms += nj
            if j <= p:
                acc += w
            else:
                err_res += nj
                ok = ok and nj <= chk["step_res_rel"] * n0
        err_tail += sp.l2(np.where(sp.keep, 0, acc))
        th = np.where(sp.keep, acc, 0)
        err_round += chk["rounding_rel"] * norms
        if not math.isfinite(norms):
            return {"ok": False, "finite": False, "theta": th, "err_res": err_res, "err_tail": err_tail,
                    "err_round": err_round}
    return {"ok": ok, "finite": True, "theta": th, "err_res": err_res, "err_tail": err_tail, "err_round": err_round}


def certify(slabs_raw, inst=INSTANCE, chk=CHECKER, log=print):
    K, S, T, kappa = inst["K"], inst["S"], inst["T"], inst["kappa"]
    Nc, p, m = chk["Nc"], chk["p"], chk["steps_per_slab"]
    M = fft_size(Nc + (p + 1) * K)
    sp = Spectral(M, Nc)
    th = np.zeros(sp.k2.shape, complex)
    th[0, 1] = -0.5j                     # sin x
    h0 = sp.hm1(th)
    err_res = err_tail = err_round = 0.0
    scaled_slabs = 0
    t0 = time.time()
    steps_used = 0
    refined_slabs = 0
    for s in range(S):
        coef, E, c = scale_to_budget(fold(slabs_raw[s][0], slabs_raw[s][1], K))
        scaled_slabs += c < 1.0
        uh, vh = velocity_spec(sp, coef)
        ug, vg = sp.to_grid(uh), sp.to_grid(vh)
        ms = m
        while True:                      # a step that is too long for the retained modes shows up as a large
            res = _slab(sp, th, ug, vg, kappa, T / S / ms, ms, p, chk)   # residual: redo the slab with more steps
            if res["ok"] or ms >= m * 2 ** chk["max_doublings"]:
                break
            ms *= 2
        refined_slabs += ms > m
        steps_used += ms
        th = res["theta"]
        err_res += res["err_res"]
        err_tail += res["err_tail"]
        err_round += res["err_round"]
        if not res["finite"] or err_res + err_tail > DIVERGED * h0:
            return {"M_pinned": None, "M_cert": None, "diverged": True, "t_stop": round((s + 1) * T / S, 6),
                    "reason": "error budget exceeded: the protocol is not resolved by the checker grid",
                    "fft_size": M, "seconds": round(time.time() - t0, 1)}
        if log and (s + 1) % max(1, S // 10) == 0:
            log(f"  t = {(s + 1) * T / S:6.2f}   M_est = {sp.hm1(th) / h0:.10e}   "
                f"res {err_res:.2e}  tail {err_tail:.2e}   ({time.time() - t0:.0f} s)")
    est = sp.hm1(th) / h0
    bound = (sp.hm1(th) + err_res + err_tail + err_round) / h0
    return {
        "M_pinned": pin(bound),
        "M_cert": bound,
        "diverged": False,
        "M_estimate": est,
        "err_residual": err_res / h0,
        "err_tail": err_tail / h0,
        "err_rounding": err_round / h0,
        "L2_ratio_estimate": sp.l2(th) / math.sqrt(0.5),
        "slabs_rescaled": int(scaled_slabs),
        "taylor_steps": int(steps_used),
        "slabs_refined": int(refined_slabs),
        "fft_size": M,
        "seconds": round(time.time() - t0, 1),
    }


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    quiet = "--quiet" in argv
    verdict = {"instance": INSTANCE["id"], "valid": False}
    try:
        slabs = load_submission(argv[1])
        res = certify(slabs, log=None if quiet else print)
        verdict.update(valid=True, **res)
        verdict.update(record_M=RECORD["record_M"], record_cutoff=RECORD["record_cutoff"],
                       new_record=record_status(res.get("M_pinned")))
    except Invalid as ex:
        verdict["reason"] = str(ex)
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
