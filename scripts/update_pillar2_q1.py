#!/usr/bin/env python3
"""
Surgically upgrade cert/pillar2.json for v7:
  - Adds exact q_red = 1 resonant pairs (2,1), (3,1), (4,1), (5,1), (6,1), (7,1):
    * (5,1), (6,1), (7,1): algebraic Q_4 + Delta_res (= 0!) <= 0.563421 < beta_max = 0.568035.
    * (2,1), (3,1), (4,1): exact-Q phase-cell duality on pyth_fine (64 vectors, c_fine = 1997/2000)
      at M = 192, w_den = 512, covering the upper half-circle [0, pi] (by conjugation symmetry).
  - Records summary_bounds["beta_21"], summary_bounds["beta_31"], summary_bounds["beta_41"].
  - Preserves ALL existing keys & certificates in pillar2.json verbatim.
"""

import json, math, os, sys, time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

REPO = "/srv/work/lenovo-ym/hilo3-gen9-c51-v7/erdos513-maxterm-transition-duality"
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import verify_zero_float as vzf
from exact_q_core import build_trig_tables_int, exact_L1_upper_bound_fast, D_TRIG

t0 = time.time()
gamma0_F = Fraction(200, 121)
gamma0 = 200.0 / 121.0

p2_path = os.path.join(REPO, "cert/pillar2.json")
p1_path = os.path.join(REPO, "cert/pillar1_monotone.json")
with open(p2_path) as f:
    p2 = json.load(f)
with open(p1_path) as f:
    pm = json.load(f)

print("Existing pillar2 keys:", list(p2.keys()), flush=True)
print("Existing summary_bounds:", list(p2["summary_bounds"].keys()), flush=True)

def f2p(f):
    f = Fraction(f)
    return [f.numerator, f.denominator]

pyth_fine = [(vzf.p2f(u[0]), vzf.p2f(u[1])) for u in pm["pyth_fine"]]
c_fine = vzf.p2f(pm["c_fine"])
vzf.verify_pyth_circle(pyth_fine, c_fine, "pyth_fine")

# Upper half-circle chain from (1, 0) to (-1, 0)
i0 = pyth_fine.index((Fraction(1), Fraction(0)))
im1 = pyth_fine.index((Fraction(-1), Fraction(0)))
uh_fine = []
cur = i0
while True:
    uh_fine.append(cur)
    if cur == im1:
        break
    cur = (cur + 1) % len(pyth_fine)
print(f"pyth_fine: {len(pyth_fine)} vecs, c_fine={c_fine}, uh_fine={len(uh_fine)} vecs (from idx {i0} to {im1})", flush=True)
assert all(pyth_fine[i][1] >= 0 for i in uh_fine)

# Check Q_4 algebraic Delta_res for (5,1), (6,1), (7,1)
aA = Fraction(8, 5)
TA = {(0,0,0): aA, (-1,0,0): aA, (0,-1,1): Fraction(1)}
qdA = p2["Q_universal"]["A_single"]
SA = vzf.p2f(qdA["S_max"])
qtA = [vzf.p2f(x) for x in qdA["qt"]]
L1A = vzf.p2f(qdA["L1_ub"])
QA_exp = vzf.build_Q_laurent_expansion(TA, qtA, SA)
beta_max_F = vzf.p2f(p2["summary_bounds"]["beta_max"])

alg_pairs = [list(x) for x in qdA["alg_pairs"]]
for s in (5, 6, 7):
    dres = vzf.resonant_delta_Q(QA_exp, s, 1)
    assert dres == 0
    val = gamma0_F * (L1A + dres) - 2 * aA
    assert val <= beta_max_F
    if [s, 1] not in alg_pairs:
        alg_pairs.append([s, 1])
qdA["alg_pairs"] = alg_pairs
print(f"Updated A_single alg_pairs count: {len(alg_pairs)} (added [5,1],[6,1],[7,1], all <= {float(gamma0_F*L1A - 2*aA):.6f})", flush=True)

# Certify hard_2A_q1 for (2,1), (3,1), (4,1) at M=192, w_den=512 on pyth_fine!
M_192 = 192
W_DEN = 512
cos192, sin192, sinc192 = build_trig_tables_int(M=M_192, max_n=24, D=D_TRIG)
th192 = np.linspace(0, 2 * np.pi, M_192, endpoint=False)

def auto_L1_192(coeffs_F):
    items = [(k, complex(float(kr), float(ki))) for k, (kr, ki) in coeffs_F.items()]
    a = {}; b = {}
    for k, ck in items:
        for l, cl in items:
            p = ck * np.conj(cl); d = k - l
            if d == 0: a[0] = a.get(0, 0.0) + p.real
            elif d > 0: a[d] = a.get(d, 0.0) + p.real; b[d] = b.get(d, 0.0) + p.imag
            else: a[-d] = a.get(-d, 0.0) + p.real; b[-d] = b.get(-d, 0.0) - p.imag
    Aj = np.full(M_192, a.get(0, 0.0))
    for n in range(1, max(a.keys(), default=0) + 1):
        sc = math.sin(n * math.pi / M_192) / (n * math.pi / M_192)
        Aj += sc * (a.get(n, 0.0) * np.cos(n * th192) + b.get(n, 0.0) * np.sin(n * th192))
    sq = np.sqrt(np.maximum(Aj, 1e-8))
    ws = [Fraction(max(1, int(round(v * W_DEN))), W_DEN) for v in sq]
    return exact_L1_upper_bound_fast(coeffs_F, ws, cos192, sin192, sinc192, D=D_TRIG), ws

def opt_complex_dual_q1(s, u_c, N_th=128):
    th = np.linspace(0, 2 * np.pi, N_th, endpoint=False)
    base = u_c * np.exp(-1j * s * th)
    nv = 4 + N_th
    n_gon = 32; c_gon = np.cos(np.pi / n_gon)
    phis = np.linspace(0, 2 * np.pi, n_gon, endpoint=False)
    A = []; b = []
    for j in range(N_th):
        e1 = np.exp(-1j * th[j])
        for phi in phis:
            ep = np.exp(1j * phi); c1 = ep * e1
            row = np.zeros(nv)
            row[0] = ep.real; row[1] = -ep.imag
            row[2] = c1.real; row[3] = -c1.imag
            row[4 + j] = -c_gon
            A.append(row); b.append(-(ep * base[j]).real)
    c_obj = np.zeros(nv); c_obj[0] = -1.0; c_obj[2] = -1.0; c_obj[4:] = gamma0 / N_th
    res = linprog(c_obj, A_ub=np.array(A), b_ub=np.array(b), bounds=[(-10, 10)] * 4 + [(0, None)] * N_th, method="highs")
    assert res.success
    return {
        0: (Fraction(round(res.x[0] * 256), 256), Fraction(round(res.x[1] * 256), 256)),
        1: (Fraction(round(res.x[2] * 256), 256), Fraction(round(res.x[3] * 256), 256)),
    }

hard_2A_q1 = []
bounds_q1 = {}
for s in (2, 3, 4):
    mx = Fraction(0)
    for i1 in uh_fine:
        ux, uy = pyth_fine[i1]
        sol = opt_complex_dual_q1(s, complex(float(ux), -float(uy)))
        coeffs = dict(sol)
        coeffs[s] = (ux, -uy)
        U_F, ws = auto_L1_192(coeffs)
        rhs = (gamma0_F * U_F - sol[0][0] - sol[1][0]) / c_fine
        if rhs > mx:
            mx = rhs
        hard_2A_q1.append({
            "s": s, "q": 1, "u1": i1,
            "coeffs": {str(k): [f2p(v[0]), f2p(v[1])] for k, v in sorted(coeffs.items())},
            "ws_num": [int(w * W_DEN) for w in ws],
            "w_den": W_DEN,
            "M_trig": M_192,
            "U": f2p(U_F),
        })
    bounds_q1[s] = mx
    print(f"  Certified ({s}, 1): <= {float(mx):.6f} ({len(uh_fine)} cells)", flush=True)

assert bounds_q1[4] <= beta_max_F, f"beta_41={float(bounds_q1[4])} > beta_max={float(beta_max_F)}"
assert bounds_q1[2] > Fraction(7001, 10000), "Must exceed #1427 counterexample 0.7001"
assert bounds_q1[3] > Fraction(5811, 10000), "Must exceed #1427 counterexample 0.5811"

p2["pyth_fine"] = [[f2p(x), f2p(y)] for (x, y) in pyth_fine]
p2["c_fine"] = f2p(c_fine)
p2["hard_2A_q1"] = hard_2A_q1
p2["summary_bounds"]["beta_21"] = f2p(bounds_q1[2])
p2["summary_bounds"]["beta_31"] = f2p(bounds_q1[3])
p2["summary_bounds"]["beta_41"] = f2p(bounds_q1[4])

with open(p2_path, "w") as f:
    json.dump(p2, f, separators=(",", ":"))
print(f"Saved upgraded cert/pillar2.json in {time.time()-t0:.1f}s!", flush=True)
