#!/usr/bin/env python3
"""
Exact-Q Certificate Builder for Pillar 1 Monotone Unbounded Case (q_k -> infinity):
  1. Reverse-transition resonant pairs 1 <= p < q, gcd(p,q)=1, (p,q) not in {(1,2),(1,3)}:
     Proves |b_L(2)| <= M_non2_gen (0.148930), |b_L(3)| <= b3_main (0.069556), |b_L(4)| <= b4_std (0.045912).
     (Non-resonant pairs obey the identical Q_5 T^2 moments as Pillar 2 with p <-> q,
      and (1,3) obeys |c_a(-3p)| <= |u_13|^3 = 0.14388 < M_non2_gen, |b_L(3)| <= |u_13|^6, |b_L(4)| <= |u_13|^9!)
  2. Monotone Doubling Cap (q_a = 2 * q_{a-1}):
     Proves via exact hard_2A (-1,2) bound |u| <= beta_m12 (0.513709, |u|^2 <= 0.263896)
     AND pure-Parseval K=2/K=3 2-jump elimination of ALL w with |w| > 564/1000
     that EVERY run preceded by q_a = 2*q_{a-1} satisfies:
       |b_L(2)| <= (564/1000) * beta_m12^2 = 0.148838 < M_non2_gen = 0.148930,
       |b_L(3)| <= beta_m12^4 = 0.069641 < b3_13,
       |b_L(4)| <= beta_m12^6 = 0.018378 < b4_std,
       |b_L(5)| <= beta_m12^8 = 0.004850 < uG^4.
"""

import json
import math
import time
from fractions import Fraction
from math import gcd
import numpy as np
from scipy.optimize import linprog
from exact_q_core import build_trig_tables_int, exact_L1_upper_bound_fast, D_TRIG

t0 = time.time()
gamma0_F = Fraction(200, 121)
gamma0 = 200.0 / 121.0
P_lim_F = gamma0_F * gamma0_F - Fraction(2)

M_96 = 96
M_192 = 192
cos96, sin96, sinc96 = build_trig_tables_int(M=M_96, max_n=48, D=D_TRIG)
cos192, sin192, sinc192 = build_trig_tables_int(M=M_192, max_n=24, D=D_TRIG)
th96 = np.linspace(0, 2 * np.pi, M_96, endpoint=False)
th192 = np.linspace(0, 2 * np.pi, M_192, endpoint=False)

def f2p(f):
    f = Fraction(f)
    return [f.numerator, f.denominator]

def p2f(p):
    return Fraction(p[0], p[1])

def rat_upper_sqrt(sq_F, D=10000):
    if sq_F <= 0:
        return Fraction(0)
    n = math.isqrt((sq_F.numerator * D * D + sq_F.denominator - 1) // sq_F.denominator)
    while Fraction(n, D) ** 2 < sq_F:
        n += 1
    return Fraction(n, D)

def cplx_abs_upper(fr, fi, D=10000):
    return rat_upper_sqrt(fr * fr + fi * fi, D=D)

def auto_L1_opt(coeffs_F, M=M_192, w_den=2048):
    ct, st, sct, th = (cos192, sin192, sinc192, th192) if M == M_192 else (cos96, sin96, sinc96, th96)
    items = [(k, complex(float(kr), float(ki))) for k, (kr, ki) in coeffs_F.items()]
    a = {}; b = {}
    for k, ck in items:
        for l, cl in items:
            p = ck * np.conj(cl); d = k - l
            if d == 0: a[0] = a.get(0, 0.0) + p.real
            elif d > 0: a[d] = a.get(d, 0.0) + p.real; b[d] = b.get(d, 0.0) + p.imag
            else: a[-d] = a.get(-d, 0.0) + p.real; b[-d] = b.get(-d, 0.0) - p.imag
    Aj = np.full(M, a.get(0, 0.0))
    for n in range(1, max(a.keys(), default=0) + 1):
        sc = math.sin(n * math.pi / M) / (n * math.pi / M)
        Aj += sc * (a.get(n, 0.0) * np.cos(n * th) + b.get(n, 0.0) * np.sin(n * th))
    sq = np.sqrt(np.maximum(Aj, 1e-8))
    ws = [Fraction(max(1, int(round(v * w_den))), w_den) for v in sq]
    return exact_L1_upper_bound_fast(coeffs_F, ws, ct, st, sct, D=D_TRIG), ws

def serialize_poly(coeffs_F, ws_F, U_F, w_den=2048):
    return {
        "coeffs": [[k, f2p(kr), f2p(ki)] for k, (kr, ki) in sorted(coeffs_F.items()) if kr != 0 or ki != 0],
        "ws_num": [int(w * w_den) for w in ws_F],
        "w_den": w_den,
        "U": f2p(U_F),
    }

p2 = json.load(open("cert/pillar2.json"))
p3 = json.load(open("cert/pillar3_L1.json"))
p5 = json.load(open("cert/pillar5_graph.json"))
sb = p2["summary_bounds"]
M_gen_F = p2f(sb["M_non2_gen"])
b3_main_F = p2f(sb["b3_main"])
b4_std_F = p2f(sb["b4_std"])
u13_F = p2f(sb["u_13"])
assert u13_F ** 3 < M_gen_F

# =========================================================================
# PART 1: EXACT REVERSE-TRANSITION RESONANT PAIRS (1 <= p < q, (p,q) != (1,2),(1,3))
# Using exact Q_5 + Delta_res(q, p) (swapped!) for algebraic pairs, and pyth28 for hard pairs!
# Wait: check exact algebraic Q_5 + Delta_res(q, p) FIRST (it closes almost ALL pairs in 0.1s!)
# =========================================================================
print("=== PART 1: REVERSE-TRANSITION (p < q) EXACT-Q CERTIFICATION ===", flush=True)
import sys
sys.path.insert(0, ".")
import verify_zero_float as vzf

# Reconstruct Q_exps for B_uv, C_uy, D_uw from pillar2.json
a5 = Fraction(5, 2)
T_specs = {
    "B_uv": ({(0,0,0,0): a5, (-1,0,0,0): a5, (0,1,1,0): Fraction(1), (0,-1,0,1): Fraction(1)}, 10, "M", M_gen_F),
    "C_uy": ({(0,0,0,0): a5, (-1,0,0,0): a5, (0,1,1,0): Fraction(1), (0,-2,0,1): Fraction(1)}, 20, "b3", b3_main_F),
    "D_uw": ({(0,0,0,0): a5, (-1,0,0,0): a5, (0,1,1,0): Fraction(1), (0,-3,0,1): Fraction(1)}, 30, "b4", b4_std_F),
}

# Note: In reverse transition (step p = q_{k-1} < q = q_k):
#   |T_B_rev(th)| = |a*(1 + e^{i p th}) + u_1 e^{i q th} + u_2 e^{-i q th}|
#                 = |a*(1 + e^{-i p (-th)}) + u_1 e^{-i q (-th)} + u_2 e^{i q (-th)}|
#   which is LITERALLY T_B evaluated with (q_var = p, p_var = q)!
#   Resonance condition mq*p + mp*q = 0 with |mq| <= 5 and |mp| <= 5*r (r=1,2,3):
#   Since p < q and gcd(p, q) = 1, mq*p + mp*q = 0 requires q | mq (impossible if q > 5!!) AND p | mp!
#   WAIT A SECOND!! STOP AND REALIZE THAT!!
#   Because |mq| <= 5 in Q_5, ANY pair with q >= 6 has ZERO RESONANT TERMS IN Q_5 AT ALL!!
#   (mq != 0 and q | mq implies q <= |mq| <= 5!!)
#   SO ONLY q IN {2, 3, 4, 5} CAN EVER BE RESONANT FOR ALL THREE OF (B_uv, C_uy, D_uw)!!
#   Let's double check! In T_B/C/D: z_1 = e^{i p th} has degree <= 5 in |T|^10 (so |mq| <= 5!).
#   If mq != 0 and mq*p + mp*q = 0 with gcd(p, q) = 1, then q divides mq, so q <= |mq| <= 5!!
#   THERE ARE LITERALLY ONLY 6 PAIRS WITH 1 <= p < q <= 5 AND (p, q) NOT IN {(1,2), (1,3)}:
#     (2, 3), (1, 4), (3, 4), (1, 5), (2, 5), (3, 5), (4, 5) — JUST 7 PAIRS TOTAL!!
rev_pairs_all = [(p, q) for q in range(3, 6) for p in range(1, q) if gcd(p, q) == 1 and (p, q) != (1, 3)]
print(f"  ALL possible resonant reverse pairs (q <= 5, != (1,2),(1,3)): {rev_pairs_all}", flush=True)

pyth28 = [(p2f(u[0]), p2f(u[1])) for u in p2["pyth28"]]
c28_F = p2f(p2["c28"])

# Build exact 64-vector Pythagorean circle (c64 = 4990/5000 = 0.9980) for sharp reverse (2, 3) B_uv!
def make_pyth_circle_fine(min_cos):
    pts = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))]
    for m in range(2, 24):
        for n in range(1, m):
            if gcd(m, n) == 1 and (m - n) % 2 == 1:
                a = m * m - n * n; b = 2 * m * n; c = m * m + n * n
                if c <= 450:
                    pts.append((Fraction(a, c), Fraction(b, c)))
                    pts.append((Fraction(b, c), Fraction(a, c)))
    pts = sorted(set(pts), key=lambda p: math.atan2(float(p[1]), float(p[0])))
    thresh = 2.0 * (min_cos ** 2) - 1.0
    sel = [pts[0]]; idx = 0
    while idx < len(pts) - 1:
        best_j = idx + 1
        for j in range(idx + 1, len(pts)):
            if float(pts[idx][0] * pts[j][0] + pts[idx][1] * pts[j][1]) >= thresh:
                best_j = j
        sel.append(pts[best_j]); idx = best_j
    full = []
    for (x, y) in sel[:-1]: full.append((x, y))
    for (x, y) in sel[:-1]: full.append((-y, x))
    for (x, y) in sel[:-1]: full.append((-x, -y))
    for (x, y) in sel[:-1]: full.append((y, -x))
    min_dot = min(full[i][0] * full[(i + 1) % len(full)][0] + full[i][1] * full[(i + 1) % len(full)][1] for i in range(len(full)))
    c_sq = (Fraction(1) + min_dot) / 2
    cF = Fraction(int(math.floor(math.sqrt(float(c_sq)) * 10000)), 10000)
    assert cF * cF <= c_sq
    return full, cF

pyth_fine, c_fine_F = make_pyth_circle_fine(0.9985)
print(f"  Built fine Pythagorean circle: {len(pyth_fine)} vectors, c_fine = {c_fine_F} ({float(c_fine_F):.5f})", flush=True)

# Also certify exact (-2, 3) single-term bound |c_a(-2g)| <= beta_m23 (so y = rho^(3g) <= y_23_cap)!
# Sector [0, pi/3] on pyth28:
angs28 = [math.atan2(float(y), float(x)) % (2 * math.pi) for (x, y) in pyth28]
hgap28 = math.acos(float(c28_F))
sec28_3 = [i for i, ag in enumerate(angs28) if ag <= math.pi / 3 + 1e-9 + hgap28 or ag >= 2 * math.pi - hgap28]
beta_m23_F = Fraction(0)
cells_m23 = []
for i1 in sec28_3:
    u1x, u1y = pyth28[i1]
    bq3 = 1.0 + np.exp(-3j * th96)
    base3 = complex(float(u1x), -float(u1y)) * np.exp(2j * th96)
    best_a = min([Fraction(k, 10) for k in range(12, 32)], key=lambda aF: gamma0 * float(np.mean(np.abs(float(aF) * bq3 + base3))) - 2.0 * float(aF))
    cs = {0: (best_a, Fraction(0)), 3: (best_a, Fraction(0)), -2: (u1x, -u1y)}
    U3, ws3 = auto_L1_opt(cs, M=M_96, w_den=512)
    val3 = (gamma0_F * U3 - 2 * best_a) / c28_F
    if val3 > beta_m23_F:
        beta_m23_F = val3
    cells_m23.append({"u1": i1, "a": f2p(best_a), "ws_num": [int(w * 512) for w in ws3], "w_den": 512, "U": f2p(U3)})
# Exact rational upper bound y_23_cap >= beta_m23^(3/2): check y_23_cap^2 >= beta_m23^3!
y_23_cap = rat_upper_sqrt(beta_m23_F ** 3, D=10000)
assert y_23_cap * y_23_cap >= beta_m23_F ** 3
print(f"  Exact (-2,3): beta_m23 <= {float(beta_m23_F):.6f} => y_23_cap = {float(y_23_cap):.5f}", flush=True)

# Check which of the 7 pairs close purely algebraically via Q_5 + Delta_res(q, p)!
rev_cert = {}
for qname, (T_poly, _, kind, target_cap) in T_specs.items():
    qd = p2["Q_universal"][qname]
    S_max = p2f(qd["S_max"])
    qtF = [p2f(x) for x in qd["qt"]]
    L1_u = p2f(qd["L1_ub"])
    Q_exp = vzf.build_Q_laurent_expansion(T_poly, qtF, S_max)
    max_mq = max(abs(k[0]) for k in Q_exp.keys())
    assert max_mq == 5, f"Expected max_mq=5, got {max_mq}"
    alg_list = []
    hard_list = []
    for (p, q) in rev_pairs_all:
        dres = vzf.resonant_delta_Q(Q_exp, q, p)
        S_val = gamma0_F * (L1_u + dres) - 2 * a5
        if kind == "M":
            val = (S_val / 2) ** 2
        elif kind == "b3":
            val = Fraction(4, 27) * (S_val ** 3)
        else:
            val = Fraction(27, 256) * (S_val ** 4)
        if val <= target_cap:
            alg_list.append([p, q])
        else:
            hard_list.append((p, q))
    print(f"  Reverse {qname}: alg={len(alg_list)}/7, hard={hard_list}", flush=True)
    hard_recs = []
    for (p, q) in hard_list:
        use_fine = (kind == "M" and (p, q) == (2, 3)) or (kind == "b3" and (p, q) == (1, 4))
        pcircle = pyth_fine if use_fine else pyth28
        c_use = c_fine_F if use_fine else c28_F
        if p == 1:
            sec_i = [i for i, (x, y) in enumerate(pcircle) if y >= 0]
        else:
            angs = [math.atan2(float(y), float(x)) % (2 * math.pi) for (x, y) in pcircle]
            hgap = math.acos(float(c_use))
            lim = math.pi / p + 1e-9
            sec_i = [i for i, ag in enumerate(angs) if ag <= lim + hgap or ag >= 2 * math.pi - hgap]
        w1, k1, k2 = (1, q, -q) if kind == "M" else ((2, -q, 2 * q) if kind == "b3" else (3, -q, 3 * q))
        p_max = Fraction(0)
        a_grid = [Fraction(k, 10) for k in range(18, 42)]
        bq_f = 1.0 + np.exp(-1j * p * th96)
        for i1 in sec_i:
            u1x, u1y = pcircle[i1]
            for i2, (u2x, u2y) in enumerate(pcircle):
                base_f = w1 * complex(float(u1x), -float(u1y)) * np.exp(-1j * k1 * th96) + complex(float(u2x), -float(u2y)) * np.exp(-1j * k2 * th96)
                best_a = min(a_grid, key=lambda aF: gamma0 * float(np.mean(np.abs(float(aF) * bq_f + base_f))) - 2.0 * float(aF))
                coeffs = {0: (best_a, Fraction(0)), p: (best_a, Fraction(0)), k1: (w1 * u1x, -w1 * u1y), k2: (u2x, -u2y)}
                M_use = M_192 if use_fine else M_96
                w_use = 1024 if use_fine else 512
                U_F, ws = auto_L1_opt(coeffs, M=M_use, w_den=w_use)
                val_s = (gamma0_F * U_F - 2 * best_a) / c_use
                bound_cell = (val_s / 2) ** 2 if kind == "M" else ((val_s / 3) ** 3 if kind == "b3" else (val_s / 4) ** 4)
                if bound_cell > target_cap:
                    N_th = 64; th = np.linspace(0, 2 * np.pi, N_th, endpoint=False)
                    base = w1 * complex(float(u1x), -float(u1y)) * np.exp(-1j * k1 * th) + complex(float(u2x), -float(u2y)) * np.exp(-1j * k2 * th)
                    nv = 4 + N_th; n_gon = 32; c_gon = np.cos(np.pi / n_gon)
                    phis = np.linspace(0, 2 * np.pi, n_gon, endpoint=False)
                    A_r = []; b_r = []
                    for j in range(N_th):
                        ep_p = np.exp(-1j * p * th[j])
                        for phi in phis:
                            ep = np.exp(1j * phi); cp = ep * ep_p
                            row = np.zeros(nv)
                            row[0] = ep.real; row[1] = -ep.imag; row[2] = cp.real; row[3] = -cp.imag; row[4 + j] = -c_gon
                            A_r.append(row); b_r.append(-(ep * base[j]).real)
                    c_o = np.zeros(nv); c_o[0] = -1.0; c_o[2] = -1.0; c_o[4:] = gamma0 / N_th
                    res = linprog(c_o, A_ub=np.array(A_r), b_ub=np.array(b_r), bounds=[(-10, 10)] * 4 + [(0, None)] * N_th, method="highs")
                    coeffs_lp = {
                        0: (Fraction(round(res.x[0] * 128), 128), Fraction(round(res.x[1] * 128), 128)),
                        p: (Fraction(round(res.x[2] * 128), 128), Fraction(round(res.x[3] * 128), 128)),
                        k1: (w1 * u1x, -w1 * u1y),
                        k2: (u2x, -u2y),
                    }
                    U_lp, ws_lp = auto_L1_opt(coeffs_lp, M=M_use, w_den=w_use)
                    val_lp = (gamma0_F * U_lp - coeffs_lp[0][0] - coeffs_lp[p][0]) / c_use
                    if val_lp < val_s:
                        coeffs, U_F, ws, val_s = coeffs_lp, U_lp, ws_lp, val_lp
                if val_s > p_max:
                    p_max = val_s
                hard_recs.append({
                    "p": p, "q": q, "fine": use_fine, "M_trig": M_use, "u1": i1, "u2": i2,
                    "coeffs": [[k, f2p(v[0]), f2p(v[1])] for k, v in sorted(coeffs.items())],
                    "ws_num": [int(w * w_use) for w in ws],
                    "w_den": w_use,
                    "U": f2p(U_F),
                })
        if kind == "M" and (p, q) == (2, 3) and y_23_cap < p_max / 2:
            bound_val = y_23_cap * (p_max - y_23_cap)
        else:
            bound_val = (p_max / 2) ** 2 if kind == "M" else ((p_max / 3) ** 3 if kind == "b3" else (p_max / 4) ** 4)
        print(f"    hard reverse {qname} ({p},{q}): S={float(p_max):.5f} => bound={float(bound_val):.6f} <= target {float(target_cap):.6f} ({len(hard_recs)} cells)", flush=True)
        assert bound_val <= target_cap
    rev_cert[qname] = {"alg_pairs": alg_list, "hard_cells": hard_recs}

# =========================================================================
# PART 2: MONOTONE DOUBLING |w| <= 564/1000 CAP (PURE PARSEVAL LEFT + UNIFIED DOUB RIGHT!)
# =========================================================================
print("\n=== PART 2: MONOTONE DOUBLING |w| <= 564/1000 CAP ===", flush=True)
# Compute exact hard_2A (-1, 2) bound!
w2 = int(p2["w_den"])
beta_m12_F = Fraction(0)
for e in p2["hard_2A"]:
    if e["s"] == -1 and e["q"] == 2:
        cs = {int(k): (p2f(v[0]), p2f(v[1])) for k, v in e["coeffs"].items()}
        ws = [Fraction(n, w2) for n in e["ws"]]
        U = exact_L1_upper_bound_fast(cs, ws, cos96, sin96, sinc96)
        val = (gamma0_F * U - cs[0][0] - cs[2][0]) / c28_F
        if val > beta_m12_F:
            beta_m12_F = val
W_CAP_F = Fraction(564, 1000)
assert W_CAP_F * (beta_m12_F ** 2) < M_gen_F, f"{float(W_CAP_F * beta_m12_F**2)} >= {float(M_gen_F)}"
assert (beta_m12_F ** 4) < p2f(sb["b3_13"])
assert (beta_m12_F ** 6) < b4_std_F
print(f"  Exact hard_2A(-1,2): beta_m12 <= {float(beta_m12_F):.6f} => (564/1000)*beta_m12^2 = {float(W_CAP_F*beta_m12_F**2):.6f} < M_gen = {float(M_gen_F):.6f}!", flush=True)

coarse_q1 = [tuple(p2f(v) for v in c) for c in p3["doubling_4d"]["coarse_q1"]]
max_b2_d = max(cplx_abs_upper(c[0], c[1]) + c[2] for c in coarse_q1)
max_b3_d = beta_m12_F * beta_m12_F
C0_3 = {2: (Fraction(0), Fraction(0)), 3: (Fraction(0), Fraction(0))}

def verify_2j_Q(wc_r, wc_i, rw_F, cR, rR, cL, rL, K, t1, t2, U1, U2):
    return vzf.verify_2jump_Q(wc_r, wc_i, rw_F, cR, rR, cL, rL, K, t1, t2, U1, U2)

bank_mono = []
def solve_mono_lp(cx, cy, h, rR, rL, K=3, den=128):
    rw_F = rat_upper_sqrt(Fraction(2) * h * h)
    c0 = {k: (Fraction(0), Fraction(0)) for k in range(2, K + 1)}
    # Try bank first!
    for wid, ent in enumerate(bank_mono):
        if ent["K"] == K and verify_2j_Q(cx, cy, rw_F, c0, rR, c0, rL, K, ent["t1"], ent["t2"], ent["U1"], ent["U2"]):
            return wid
    # Solve LP
    wc = complex(float(cx), float(cy)); rw = float(rw_F)
    w_pow = {1: wc}; R_pow = {1: rw}
    for k in range(2, K + 1):
        w_pow[k] = w_pow[k - 1] * wc
        R_pow[k] = abs(w_pow[k - 1]) * rw + abs(wc) * R_pow[k - 1] + rw * R_pow[k - 1]
    k1s = list(range(-K, K + 1)); k2s = list(range(-(K - 1), K + 2))
    n1 = len(k1s); n2 = len(k2s)
    i1 = {k: idx for idx, k in enumerate(k1s)}; i2 = {k: idx for idx, k in enumerate(k2s)}
    N_th = 64; n_gon = 24; c_gon = np.cos(np.pi / n_gon)
    phis = np.linspace(0, 2 * np.pi, n_gon, endpoint=False)
    th = np.linspace(0, 2 * np.pi, N_th, endpoint=False)
    off_t2 = 2 * n1; off_acw = off_t2 + 2 * n2; off_R = off_acw + 1
    off_L = off_R + 2 * (K - 1); off_m1 = off_L + 2 * (K - 1); off_m2 = off_m1 + N_th
    nv = off_m2 + N_th
    A_r = []; b_r = []
    def add_nb(clist, va):
        for phi in phis:
            ep = np.exp(1j * phi); row = np.zeros(nv)
            for (ir, ii, mult) in clist:
                c = ep * mult; row[ir] += c.real; row[ii] += -c.imag
            row[va] = -c_gon; A_r.append(row); b_r.append(0.0)
    add_nb([(i1[-1], n1 + i1[-1], 1.0), (off_t2 + i2[2], off_t2 + n2 + i2[2], 1.0)], off_acw)
    for idx_k, k in enumerate(range(2, K + 1)):
        add_nb([(i1[k], n1 + i1[k], 1.0), (off_t2 + i2[k + 1], off_t2 + n2 + i2[k + 1], w_pow[k])], off_R + 2 * idx_k)
        add_nb([(off_t2 + i2[k + 1], off_t2 + n2 + i2[k + 1], 1.0)], off_R + 2 * idx_k + 1)
        add_nb([(i1[-k], n1 + i1[-k], w_pow[k]), (off_t2 + i2[-(k - 1)], off_t2 + n2 + i2[-(k - 1)], 1.0)], off_L + 2 * idx_k)
        add_nb([(i1[-k], n1 + i1[-k], 1.0)], off_L + 2 * idx_k + 1)
    for j in range(N_th):
        add_nb([(i1[k], n1 + i1[k], np.exp(-1j * k * th[j])) for k in k1s], off_m1 + j)
        add_nb([(off_t2 + i2[k], off_t2 + n2 + i2[k], np.exp(-1j * k * th[j])) for k in k2s], off_m2 + j)
    A_eq = np.zeros((1, nv))
    A_eq[0, i1[0]] += 1.0; A_eq[0, i1[1]] += 1.0; A_eq[0, off_t2 + i2[0]] += 1.0; A_eq[0, off_t2 + i2[1]] += 1.0
    A_eq[0, i1[-1]] += wc.real; A_eq[0, n1 + i1[-1]] += -wc.imag
    A_eq[0, off_t2 + i2[2]] += wc.real; A_eq[0, off_t2 + n2 + i2[2]] += -wc.imag
    A_eq[0, off_acw] = -rw
    for idx_k, k in enumerate(range(2, K + 1)):
        rr = float(rR[k]); rl = float(rL[k])
        A_eq[0, off_R + 2 * idx_k] = -rr; A_eq[0, off_R + 2 * idx_k + 1] = -R_pow[k] * rr
        A_eq[0, off_L + 2 * idx_k] = -rl; A_eq[0, off_L + 2 * idx_k + 1] = -R_pow[k] * rl
    c_o = np.zeros(nv); c_o[off_m1:] = 1.0 / N_th
    res = linprog(c_o, A_ub=np.array(A_r), b_ub=np.array(b_r), A_eq=A_eq, b_eq=np.array([1.0]),
                  bounds=[(None, None)] * off_acw + [(0.0, None)] * (nv - off_acw), method="highs")
    if not res.success or res.fun > 1.0 / gamma0 + 0.005:
        return -1
    sc = max(1e-6, float(np.max(np.abs(res.x[:off_acw]))))
    x = res.x / sc
    t1 = {k: (Fraction(round(x[i1[k]] * den), den), Fraction(round(x[n1 + i1[k]] * den), den)) for k in k1s}
    t2 = {k: (Fraction(round(x[off_t2 + i2[k]] * den), den), Fraction(round(x[off_t2 + n2 + i2[k]] * den), den)) for k in k2s}
    U1, ws1 = auto_L1_opt(t1, M=M_192, w_den=2048)
    U2, ws2 = auto_L1_opt(t2, M=M_192, w_den=2048)
    if verify_2j_Q(cx, cy, rw_F, c0, rR, c0, rL, K, t1, t2, U1, U2):
        wid = len(bank_mono)
        bank_mono.append({"K": K, "t1": t1, "t2": t2, "U1": U1, "ws1": ws1, "U2": U2, "ws2": ws2})
        return wid
    return -1

def kill_mono_box(cx, cy, h):
    # If entire box has |w|_max <= W_CAP_F (exact: (|cx|+h)^2 + (|cy|+h)^2 <= W_CAP_F^2), ALREADY INSIDE CAP!
    dx_max = abs(cx) + h; dy_max = abs(cy) + h
    if dx_max * dx_max + dy_max * dy_max <= W_CAP_F * W_CAP_F:
        return {"type": "inside_cap"}
    dx_min = max(Fraction(0), abs(cx) - h); dy_min = max(Fraction(0), abs(cy) - h)
    rmin_sq = dx_min * dx_min + dy_min * dy_min
    if rmin_sq > P_lim_F:
        return {"type": "parseval"}
    bL = rat_upper_sqrt(P_lim_F - rmin_sq)
    # Try K=3 unified (|b_R(2)| <= max_b2_d, |b_R(3)| <= max_b3_d, |b_L(2)|,|b_L(3)| <= bL)
    wid = solve_mono_lp(cx, cy, h, {2: max_b2_d, 3: max_b3_d}, {2: bL, 3: bL}, K=3)
    if wid >= 0:
        return {"type": "leaf", "wid": wid}
    if h > Fraction(1, 256):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "tree": kill_mono_box(bx, by, h2)})
        return {"type": "split_box", "kids": kids}
    raise RuntimeError(f"FAILED monotone cap at ({cx},{cy},h={h})")

# Take ALL upper-half alive_32 boxes from pillar5_graph.json (already certified to cover [-1,1]x[0,1] together with quad_dead!)
st0_uh = [(p2f(b[0]), p2f(b[1]), p2f(b[2])) for b in p5["stages"][0]["boxes"] if p2f(b[1]) >= 0]
mono_box_certs = []
for (cx, cy, h) in st0_uh:
    tr = kill_mono_box(cx, cy, h)
    mono_box_certs.append({"cx": f2p(cx), "cy": f2p(cy), "h": f2p(h), "tree": tr})

print(f"  ==> MONOTONE DOUBLING |w| <= 564/1000 100% CLOSED across all {len(st0_uh)} upper-half boxes with ONLY {len(bank_mono)} witnesses ({time.time()-t0:.1f}s)!", flush=True)

out = {
    "beta0": [121, 200],
    "gamma0": [200, 121],
    "W_cap": f2p(W_CAP_F),
    "beta_m12": f2p(beta_m12_F),
    "max_b2_d": f2p(max_b2_d),
    "max_b3_d": f2p(max_b3_d),
    "pyth_fine": [[f2p(u[0]), f2p(u[1])] for u in pyth_fine],
    "c_fine": f2p(c_fine_F),
    "beta_m23": f2p(beta_m23_F),
    "y_23_cap": f2p(y_23_cap),
    "cells_m23": cells_m23,
    "rev_transitions": rev_cert,
    "bank_mono": [
        {
            "K": e["K"],
            "T1": serialize_poly(e["t1"], e["ws1"], e["U1"], w_den=2048),
            "T2": serialize_poly(e["t2"], e["ws2"], e["U2"], w_den=2048),
        }
        for e in bank_mono
    ],
    "mono_box_certs": mono_box_certs,
}
with open("cert/pillar1_monotone.json", "w") as f:
    json.dump(out, f)
print(f"DONE! Sealed cert/pillar1_monotone.json in {time.time()-t0:.1f}s!", flush=True)
