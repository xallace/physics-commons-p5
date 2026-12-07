#!/usr/bin/env python3
"""compare.py: reference protocols on the pinned instance, scored with check.py.

Writes baseline/<name>.json (submission files), comparison.json and comparison.md.
Run: python3 -I compare.py [names...]      (each protocol takes 1-2 min with numpy FFTs; runs in parallel)
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402

S, K = check.INSTANCE["S"], check.INSTANCE["K"]
R2 = math.sqrt(2.0)


def empty():
    return [[0.0] * (2 * K + 1) for _ in range(2 * K + 1)]


def slab(entries):
    c, s = empty(), empty()
    for p, q, A, B in entries:
        c[p + K][q + K] += A
        s[p + K][q + K] += B
    return {"cos": c, "sin": s}


def shear_y(phi):      # psi = sqrt2 sin(y + phi): u = sqrt2 cos(y + phi), v = 0, enstrophy 1
    return slab([(0, 1, R2 * math.sin(phi), R2 * math.cos(phi))])


def shear_x(phi):      # psi = sqrt2 sin(x + phi): u = 0, v = -sqrt2 cos(x + phi)
    return slab([(1, 0, R2 * math.sin(phi), R2 * math.cos(phi))])


def protocols():
    rng = np.random.default_rng(20261207)
    ph = rng.uniform(0, 2 * math.pi, size=S)
    out = {
        "no_stirring": ("No stirring (diffusion only)", [slab([]) for _ in range(S)]),
        "steady_shear": ("Steady shear psi = sqrt2 sin y", [shear_y(0.0) for _ in range(S)]),
        "steady_cells": ("Steady cellular flow psi = sin x sin y",
                         [slab([(1, -1, 0.5, 0.0), (1, 1, -0.5, 0.0)]) for _ in range(S)]),
        "alt_shear_1": ("Alternating shears, switch every slab (0.1), random phases",
                        [(shear_y if s % 2 == 0 else shear_x)(ph[s]) for s in range(S)]),
        "alt_shear_5": ("Alternating shears, switch every 5 slabs (0.5), random phases",
                        [(shear_y if (s // 5) % 2 == 0 else shear_x)(ph[s // 5]) for s in range(S)]),
        "alt_shear_10": ("Alternating shears, switch every 10 slabs (1.0), random phases",
                         [(shear_y if (s // 10) % 2 == 0 else shear_x)(ph[s // 10]) for s in range(S)]),
    }
    return out


def score(item):
    name, label, path = item
    r = check.certify(check.load_submission(path), log=None)
    return name, label, r


def main():
    want = set(sys.argv[1:])
    base = ROOT / "baseline"
    base.mkdir(exist_ok=True)
    items = []
    for name, (label, slabs) in protocols().items():
        if want and name not in want:
            continue
        f = base / f"{name}.json"
        f.write_text(json.dumps({"slabs": slabs, "comment": label}), encoding="utf-8")
        items.append((name, label, str(f)))
    for extra, label in (("greedy_K4", "Greedy local-in-time optimal flow (Lin, Thiffeault & Doering 2011), "
                                       "restricted to the band, frozen per slab"),
                         ("record", "Record: adjoint (L-BFGS) optimisation started from the greedy protocol, "
                                    "perturbed and optimised again")):
        f = (ROOT / "record" / "record_submission.json") if extra == "record" else base / f"{extra}.json"
        if f.exists() and (not want or extra in want):
            items.append((extra, label, str(f)))
    with ProcessPoolExecutor(max_workers=min(4, len(items))) as ex:
        res = list(ex.map(score, items))
    old = {}
    cj = ROOT / "comparison.json"
    if cj.exists():
        old = {r["name"]: r for r in json.loads(cj.read_text(encoding="utf-8"))}
    for name, label, r in res:
        old[name] = {"name": name, "label": label, **r}
    rows = sorted(old.values(), key=lambda r: -(r["M_cert"] if r.get("M_cert") is not None else 1e9))
    cj.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    lines = ["| Protocol | M_pinned (graded) | M_estimate | error bound | L2 norm ratio at T |",
             "| --- | :---: | :---: | :---: | :---: |"]
    for r in rows:
        if r.get("M_cert") is None:
            lines.append(f"| {r['label']} | diverged | | | |")
            continue
        lines.append(f"| {r['label']} | {r['M_pinned']:.8f} | {r['M_estimate']:.8f} | "
                     f"{r['M_cert'] - r['M_estimate']:.1e} | {r['L2_ratio_estimate']:.6f} |")
    (ROOT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
