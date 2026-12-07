#!/usr/bin/env python3
"""Self-tests for check.py.  Run: python3 -I tests/test_check.py [--full]

Reduced instances (smaller T, S, K, Nc) keep the run short; --full also re-checks record/record_submission.json
on the pinned instance and compares it with record/record_verdict.json.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402

RESULTS = []


def ok(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}", flush=True)


def zeros(K):
    return [[0.0] * (2 * K + 1) for _ in range(2 * K + 1)]


def slab(K, entries=()):
    """entries: (p, q, A, B) placed at cos[p+K][q+K], sin[p+K][q+K]."""
    c, s = zeros(K), zeros(K)
    for p, q, A, B in entries:
        c[p + K][q + K] += A
        s[p + K][q + K] += B
    return [c, s]


def besselj(n, z, m=4096):
    tau = np.arange(m) * 2 * np.pi / m
    return float(np.mean(np.cos(n * tau - z * np.sin(tau))))


def run(slabs, inst, chk):
    return check.certify(slabs, inst=inst, chk=dict(check.CHECKER, **chk), log=None)


def t_pure_diffusion():
    inst = dict(kappa=1e-3, T=1.0, S=10, K=4)
    r = run([slab(4) for _ in range(10)], inst, dict(Nc=32))
    ex = math.exp(-1e-3 * 1.0)
    ok("pure diffusion: M = exp(-kappa T)", abs(r["M_estimate"] - ex) < 1e-13 and ex <= r["M_cert"] < ex + 1e-10,
       f"est {r['M_estimate']:.15f} cert {r['M_cert']:.15f} exact {ex:.15f}")


def t_shear_bessel():
    # psi = sin y -> u = cos y, v = 0; kappa = 0: theta = sin(x - t cos y);
    # ||theta||_{H^-1}^2 / ||sin x||_{H^-1}^2 = sum_n J_n(t)^2 / (1 + n^2)
    T = 2.0
    inst = dict(kappa=0.0, T=T, S=4, K=2)
    r = run([slab(2, [(0, 1, 0.0, 1.0)]) for _ in range(4)], inst, dict(Nc=40))
    ex = math.sqrt(sum(besselj(n, T) ** 2 / (1 + n * n) for n in range(-60, 61)))
    ok("shear flow, kappa = 0: Bessel series", abs(r["M_estimate"] - ex) < 1e-12 and r["M_cert"] >= ex - 1e-15,
       f"est {r['M_estimate']:.15f} exact {ex:.15f} cert-exact {r['M_cert'] - ex:.2e}")


def random_protocol(K, S, seed, amp=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(S):
        ent = []
        for (p, q) in check.half_plane(K):
            ent.append((p, q, amp * rng.standard_normal() / (p * p + q * q), amp * rng.standard_normal() / (p * p + q * q)))
        out.append(slab(K, ent))
    return out


def t_underresolution():
    inst = dict(kappa=1e-3, T=3.0, S=6, K=2)
    sl = random_protocol(2, 6, seed=7, amp=3.0)
    ref = run(sl, inst, dict(Nc=96, steps_per_slab=25))        # h = 0.02 as in the pinned checker
    lo = run(sl, inst, dict(Nc=12, steps_per_slab=25))
    ok("certificate holds at high resolution", ref["M_cert"] >= ref["M_estimate"] and ref["M_cert"] - ref["M_estimate"] < 1e-8,
       f"est {ref['M_estimate']:.12f} cert {ref['M_cert']:.12f}")
    ok("under-resolution only raises M_cert", lo["M_cert"] >= ref["M_estimate"] and lo["M_cert"] > ref["M_cert"] + 1e-6,
       f"Nc=12: cert {lo['M_cert']:.8f} est {lo['M_estimate']:.8f}; Nc=96: {ref['M_estimate']:.8f}")


def t_refinement():
    # one Taylor step per slab (h = 0.5) is far too long for Nc = 48: the checker must refine the slabs itself
    inst = dict(kappa=1e-3, T=3.0, S=6, K=2)
    sl = random_protocol(2, 6, seed=7, amp=3.0)
    ref = run(sl, inst, dict(Nc=48, steps_per_slab=25, max_doublings=0))
    coarse = run(sl, inst, dict(Nc=48, steps_per_slab=1, max_doublings=0))
    auto = run(sl, inst, dict(Nc=48, steps_per_slab=1))
    bad = coarse["M_cert"] is None or coarse["M_cert"] > ref["M_cert"] + 1e-3
    ok("too long steps without refinement: useless bound", bad,
       f"cert {coarse['M_cert']}" if coarse["M_cert"] is None else f"cert {coarse['M_cert']:.6f}")
    ok("automatic refinement recovers a tight bound",
       auto["slabs_refined"] > 0 and auto["M_cert"] >= ref["M_estimate"] and auto["M_cert"] - ref["M_estimate"] < 1e-6,
       f"refined {auto['slabs_refined']} slabs, {auto['taylor_steps']} steps; cert {auto['M_cert']:.10f}, "
       f"ref est {ref['M_estimate']:.10f}")


def t_pin():
    vals = [0.008648212281806, 0.00864821, 0.1, 1 / 3]
    pins = [check.pin(v) for v in vals]
    good = all(check.Decimal(repr(p)) >= check.Decimal(v) and p - v < 1e-8 and p == round(p, 8)
               for p, v in zip(pins, vals))
    ok("pinned score rounds up to 8 decimals", good and pins[1] == 0.00864821, str(pins))
    ok("record cutoff = record * (1 - 1e-3) rounded down", check.cutoff_from("0.00864824") == "0.00863959"
       and check.cutoff_from("0.04201417") == "0.04197215", check.cutoff_from("0.00864824"))


def t_fold():
    inst = dict(kappa=1e-3, T=1.0, S=2, K=2)
    a = [slab(2, [(1, 2, 0.3, -0.2), (2, -1, 0.1, 0.05)]) for _ in range(2)]
    b = [slab(2, [(-1, -2, 0.3, 0.2), (-2, 1, 0.1, -0.05)]) for _ in range(2)]
    ra, rb = run(a, inst, dict(Nc=32)), run(b, inst, dict(Nc=32))
    ok("cos/sin at -k folded onto k", abs(ra["M_estimate"] - rb["M_estimate"]) < 1e-14,
       f"{ra['M_estimate']:.15f} vs {rb['M_estimate']:.15f}")


def t_mirror():
    # reflection y -> -y maps sin x to itself and psi(x, y) to -psi(x, -y): A'(p,-q) = -A(p,q), B'(p,-q) = -B(p,q)
    inst = dict(kappa=1e-3, T=2.0, S=4, K=2)
    sl = random_protocol(2, 4, seed=11, amp=2.0)
    mir = []
    for c, s in sl:
        c2, s2 = zeros(2), zeros(2)
        for i in range(5):
            for j in range(5):
                c2[i][4 - j] = -c[i][j]
                s2[i][4 - j] = -s[i][j]
        mir.append([c2, s2])
    r1, r2 = run(sl, inst, dict(Nc=48, steps_per_slab=25)), run(mir, inst, dict(Nc=48, steps_per_slab=25))
    ok("mirror symmetry y -> -y", abs(r1["M_estimate"] - r2["M_estimate"]) < 1e-12,
       f"{r1['M_estimate']:.15f} vs {r2['M_estimate']:.15f}")


def t_rescale():
    inst = dict(kappa=1e-3, T=1.0, S=2, K=2)
    big = [slab(2, [(1, 1, 0.5, 0.0)]) for _ in range(2)]          # enstrophy 4 * 0.25 / 2 * 4 ... see below
    coef = check.fold(big[0][0], big[0][1], 2)
    E = check.enstrophy_exact(coef)                               # |k|^4 = 4, A^2/2 = 0.125 -> E = 0.5
    four = [slab(2, [(1, 1, 0.5 * 2 * math.sqrt(2), 0.0)]) for _ in range(2)]   # E = 4
    unit = [slab(2, [(1, 1, 0.5 * math.sqrt(2), 0.0)]) for _ in range(2)]      # E = 1 (up to rounding)
    r4, r1 = run(four, inst, dict(Nc=32)), run(unit, inst, dict(Nc=32))
    sc, _, c = check.scale_to_budget(check.fold(four[0][0], four[0][1], 2))
    ok("enstrophy formula", E == check.Fraction(1, 2), f"E = {E}")
    ok("over-budget slab scaled to enstrophy <= 1 exactly", check.enstrophy_exact(sc) <= 1 and r4["slabs_rescaled"] == 2,
       f"scale {c:.17f}")
    ok("scaled slab = unit-budget slab", abs(r4["M_estimate"] - r1["M_estimate"]) < 1e-13,
       f"{r4['M_estimate']:.15f} vs {r1['M_estimate']:.15f}")


def t_enstrophy_quadrature():
    K = 3
    rng = np.random.default_rng(5)
    coef = {k: (rng.standard_normal(), rng.standard_normal()) for k in check.half_plane(K)}
    n = 32
    x = np.arange(n) * 2 * np.pi / n
    X, Y = np.meshgrid(x, x)
    lap = np.zeros_like(X)
    for (p, q), (A, B) in coef.items():
        lap -= (p * p + q * q) * (A * np.cos(p * X + q * Y) + B * np.sin(p * X + q * Y))
    E = float(check.enstrophy_exact(coef))
    ok("enstrophy = grid mean of (lap psi)^2", abs(E - float(np.mean(lap ** 2))) < 1e-10 * E, f"{E:.12f}")


def write(tmp, name, text):
    f = Path(tmp) / name
    f.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return str(f)


def t_validation():
    S, K = check.INSTANCE["S"], check.INSTANCE["K"]
    good = {"slabs": [{"cos": zeros(K), "sin": zeros(K)} for _ in range(S)]}
    bad = {
        "wrong slab count": {"slabs": good["slabs"][:-1]},
        "wrong array shape": {"slabs": [{"cos": zeros(K - 1), "sin": zeros(K - 1)}] * S},
        "string entry": {"slabs": [{"cos": [["x"] * (2 * K + 1)] * (2 * K + 1), "sin": zeros(K)}] * S},
        "bool entry": {"slabs": [{"cos": [[True] * (2 * K + 1)] * (2 * K + 1), "sin": zeros(K)}] * S},
        "missing sin": {"slabs": [{"cos": zeros(K)}] * S},
        "unknown key": dict(good, extra=1),
        "comment too long": dict(good, comment="x" * 2001),
        "comment not a string": dict(good, comment=None),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, doc in bad.items():
            try:
                check.load_submission(write(tmp, "b.json", json.dumps(doc)))
                ok(f"rejects {name}", False)
            except check.Invalid as ex:
                ok(f"rejects {name}", True, str(ex)[:60])
        txt = json.dumps(good).replace("0.0", "NaN", 1)
        try:
            check.load_submission(write(tmp, "n.json", txt))
            ok("rejects NaN", False)
        except check.Invalid as ex:
            ok("rejects NaN", True, str(ex)[:60])
        try:
            check.load_submission(write(tmp, "g.json", b"\xef\xbb\xbf" + json.dumps(good).encode()))
            ok("accepts valid file with BOM", True)
        except check.Invalid as ex:
            ok("accepts valid file with BOM", False, str(ex))


def t_full_record():
    sub = ROOT / "record" / "record_submission.json"
    ver = ROOT / "record" / "record_verdict.json"
    if not sub.exists():
        ok("record reproduces (skipped: no record yet)", True)
        return
    r = check.certify(check.load_submission(str(sub)), log=None)
    want = json.loads(ver.read_text(encoding="utf-8"))
    ok("record reproduces", abs(r["M_cert"] - want["M_cert"]) < 1e-12, f"{r['M_cert']:.12f} vs {want['M_cert']:.12f}")


def main():
    t_enstrophy_quadrature()
    t_validation()
    t_pure_diffusion()
    t_shear_bessel()
    t_fold()
    t_mirror()
    t_rescale()
    t_underresolution()
    t_refinement()
    t_pin()
    if "--full" in sys.argv:
        t_full_record()
    n_fail = sum(1 for _, c, _ in RESULTS if not c)
    print(json.dumps({"tests": len(RESULTS), "failed": n_fail}))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
