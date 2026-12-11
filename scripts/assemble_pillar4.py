import json
import math
import time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog
from exact_q_core import (
    build_trig_tables_int, exact_L1_upper_bound_fast, bernstein_on_interval, D_TRIG
)

t0 = time.time()
gamma0_F = Fraction(200, 121)
gamma0 = 200.0 / 121.0
P_lim_F = gamma0_F * gamma0_F - Fraction(2)

M_96 = 96
M_192 = 192
cos96, sin96, sinc96 = build_trig_tables_int(M=M_96, max_n=24, D=D_TRIG)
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

def rat_lower_sqrt(sq_F, D=10000):
    if sq_F <= 0:
        return Fraction(0)
    n = math.isqrt((sq_F.numerator * D * D) // sq_F.denominator)
    while Fraction(n + 1, D) ** 2 <= sq_F:
        n += 1
    return Fraction(n, D)

def cplx_abs_upper(fr, fi, D=10000):
    return rat_upper_sqrt(fr * fr + fi * fi, D=D)

def cplx_mul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

def cplx_conj(a):
    return (a[0], -a[1])

def auto_L1_opt(coeffs_F, M=M_192, w_den=2048):
    if M == M_192:
        ct, st, sct, th = cos192, sin192, sinc192, th192
    else:
        ct, st, sct, th = cos96, sin96, sinc96, th96
    items = [(k, complex(float(kr), float(ki))) for k, (kr, ki) in coeffs_F.items()]
    a = {}
    b = {}
    for k, ck in items:
        for l, cl in items:
            p = ck * np.conj(cl)
            d = k - l
            if d == 0:
                a[0] = a.get(0, 0.0) + p.real
            elif d > 0:
                a[d] = a.get(d, 0.0) + p.real
                b[d] = b.get(d, 0.0) + p.imag
            else:
                a[-d] = a.get(-d, 0.0) + p.real
                b[-d] = b.get(-d, 0.0) - p.imag
    Aj = np.full(M, a.get(0, 0.0))
    for n in range(1, max(a.keys(), default=0) + 1):
        sc = math.sin(n * math.pi / M) / (n * math.pi / M)
        Aj += sc * (a.get(n, 0.0) * np.cos(n * th) + b.get(n, 0.0) * np.sin(n * th))
    sq = np.sqrt(np.maximum(Aj, 1e-8))
    ws = [Fraction(max(1, int(round(v * w_den))), w_den) for v in sq]
    U = exact_L1_upper_bound_fast(coeffs_F, ws, ct, st, sct, D=D_TRIG)
    return U, ws

def serialize_poly(coeffs_F, ws_F, U_F, w_den=2048):
    return {
        "coeffs": [[k, f2p(kr), f2p(ki)] for k, (kr, ki) in sorted(coeffs_F.items()) if kr != 0 or ki != 0],
        "ws_num": [int(w * w_den) for w in ws_F],
        "w_den": w_den,
        "U": f2p(U_F),
    }

# =========================================================================
# STEP 0: APPEND 2 EXACT-Q MICRO-BOUNDS TO cert/pillar2.json
#   (0A) (2, 3) zero-tail joint bound: |u| + |v| + 0.5|y| <= R_joint_23
#   (0B) Tripling (1, 3) direct Re(e^{-i al} u + e^{2i al} y) bounds + 8 sectors
#   (0C) Extract exact b3_14 from existing hard_2C_weighted
# =========================================================================
print("=== STEP 0: SEALING 2 MICRO-BOUNDS INTO cert/pillar2.json ===", flush=True)
with open("cert/pillar2.json") as f:
    p2 = json.load(f)

pyth16 = [(p2f(u[0]), p2f(u[1])) for u in p2["pyth16"]]
c16_F = p2f(p2["c16"])

# (0A) (2, 3) zero-tail joint bound |u| + |v| + 0.5|y| <= R_joint_23
# Select pyth16 vectors covering [0, pi/3] (cos(pi/3) = 1/2):
# First sort pyth16 by angle in [0, 2pi)
pyth16_sorted = sorted(pyth16, key=lambda v: math.atan2(float(v[1]), float(v[0])) % (2 * math.pi))
u1_sec23 = []
for v in pyth16_sorted:
    u1_sec23.append(v)
    if v[1] >= 0 and v[0] <= Fraction(1, 2):
        break
assert u1_sec23[0] == (Fraction(1), Fraction(0))
assert u1_sec23[-1][0] <= Fraction(1, 2) and u1_sec23[-1][1] > 0
# Verify consecutive dot products >= 2*c16^2 - 1
dot_min16 = 2 * c16_F * c16_F - 1
for i in range(len(u1_sec23) - 1):
    dp = u1_sec23[i][0] * u1_sec23[i + 1][0] + u1_sec23[i][1] * u1_sec23[i + 1][1]
    assert dp >= dot_min16, f"Gap in u1_sec23 at {i}"

# Support for (2, 3): c(0)=1, c(3)=1 -> keys 0, -3; u=c(-2) -> key +2; v=c(2) -> key -2; y=c(4) -> key -4
# T(th) = a*(1 + e^{-3i th}) + conj(u1)*e^{2i th} + conj(u2)*e^{-2i th} + (1/2)*conj(u3)*e^{-4i th}
# <G, T> = 2a + Re(conj(u1)*u) + Re(conj(u2)*v) + 0.5*Re(conj(u3)*y) >= 2a + c16*(|u| + |v| + 0.5|y|)
# Wait: optimize a in {22/10, 26/10, 30/10, 34/10} per triple (u1, u2, u3)
a_cands_23 = [Fraction(22, 10), Fraction(26, 10), Fraction(30, 10), Fraction(34, 10)]
joint23_cells = []
R_joint_23_F = Fraction(0)
for u1 in u1_sec23:
    for u2 in pyth16_sorted:
        for u3 in pyth16_sorted:
            # Fast float pre-selection of best a
            best_a = a_cands_23[0]
            best_val_f = 1e9
            u1c = complex(float(u1[0]), -float(u1[1]))
            u2c = complex(float(u2[0]), -float(u2[1]))
            u3c = complex(float(u3[0]), -float(u3[1]))
            base = u1c * np.exp(2j * th96) + u2c * np.exp(-2j * th96) + 0.5 * u3c * np.exp(-4j * th96)
            bq = 1.0 + np.exp(-3j * th96)
            for aF in a_cands_23:
                af = float(aF)
                val_f = gamma0 * float(np.mean(np.abs(af * bq + base))) - 2.0 * af
                if val_f < best_val_f:
                    best_val_f = val_f
                    best_a = aF
            coeffs = {
                0: (best_a, Fraction(0)),
                -3: (best_a, Fraction(0)),
                2: cplx_conj(u1),
                -2: cplx_conj(u2),
                -4: (u3[0] / 2, -u3[1] / 2),
            }
            U_F, ws = auto_L1_opt(coeffs, M=M_96, w_den=256)
            bnd_F = (gamma0_F * U_F - 2 * best_a) / c16_F
            if bnd_F > R_joint_23_F:
                R_joint_23_F = bnd_F
            joint23_cells.append({
                "u1": [f2p(u1[0]), f2p(u1[1])],
                "u2": [f2p(u2[0]), f2p(u2[1])],
                "u3": [f2p(u3[0]), f2p(u3[1])],
                "a": f2p(best_a),
                "ws_num": [int(w * 256) for w in ws],
                "U": f2p(U_F),
            })

# Quantize upper bound nicely for clean downstream arithmetic (still >= exact R_joint_23_F!)
R_joint_23_cap = Fraction(math.ceil(float(R_joint_23_F) * 100000) + 1, 100000)
assert R_joint_23_cap >= R_joint_23_F
print(f"  (0A) (2,3) joint |u|+|v|+0.5|y| <= {float(R_joint_23_F):.6f} (cap {float(R_joint_23_cap):.5f}, {len(joint23_cells)} cells, {time.time()-t0:.1f}s)", flush=True)

# Exact b3_14 from existing hard_2C_weighted in p2
c28_F = p2f(p2["c28"])
s2uy_14_max = Fraction(0)
for entry in p2["hard_2C_weighted"]:
    if entry["p"] == 1 and entry["q"] == 4:
        coeffs = {}
        raw_c = entry["coeffs"]
        if isinstance(raw_c, dict):
            for k, v in raw_c.items():
                coeffs[int(k)] = (p2f(v[0]), p2f(v[1]))
        else:
            for item in raw_c:
                if len(item) == 3:
                    coeffs[int(item[0])] = (p2f(item[1]), p2f(item[2]))
                else:
                    coeffs[int(item[0])] = (p2f(item[1][0]), p2f(item[1][1]))
        ws = [p2f(w) if isinstance(w, list) else Fraction(w, p2["w_den"]) for w in entry["ws"]]
        U_F = exact_L1_upper_bound_fast(coeffs, ws, cos96, sin96, sinc96, D=D_TRIG)
        lhs_const = coeffs.get(0, (Fraction(0), Fraction(0)))[0] + coeffs.get(-4, (Fraction(0), Fraction(0)))[0] + coeffs.get(4, (Fraction(0), Fraction(0)))[0]
        bnd = (gamma0_F * U_F - lhs_const) / c28_F
        if bnd > s2uy_14_max:
            s2uy_14_max = bnd
b3_14_F = (s2uy_14_max / 3) ** 3
print(f"  (0C) (1,4) exact S_{{2u+y}} <= {float(s2uy_14_max):.6f} => b3_14 <= {float(b3_14_F):.6f}", flush=True)
assert b3_14_F < Fraction(72, 1000), f"Unexpected b3_14_F={float(b3_14_F)}"

# (0B) Tripling (1, 3) 8 exact Pythagorean sectors + direct Re(b(3)) single polynomials!
e0 = (Fraction(1), Fraction(0))
e1 = (Fraction(260, 269), Fraction(69, 269))
e2 = (Fraction(209, 241), Fraction(120, 241))
assert e1[0] ** 2 + e1[1] ** 2 == 1
assert e2[0] ** 2 + e2[1] ** 2 == 1
v0 = e0
v1 = cplx_mul(cplx_mul(e1, e1), e1)
v2 = cplx_mul(cplx_mul(e2, e2), e2)
v3 = (Fraction(-119, 169), Fraction(120, 169))
v4 = (Fraction(-1), Fraction(0))
v5 = cplx_conj(v3)
v6 = cplx_conj(v2)
v7 = cplx_conj(v1)
SEC8_V = [v0, v1, v2, v3, v4, v5, v6, v7]
C_SEC_F = Fraction(92, 100)
COS_D_F = Fraction(991, 1000)
SIN_2D_F = Fraction(266, 1000)

# Pure algebraic verification of sector circle coverage & triple-angle bounds!
for i in range(8):
    vi = SEC8_V[i]
    vj = SEC8_V[(i + 1) % 8]
    assert vi[0] ** 2 + vi[1] ** 2 == 1
    assert vi[0] * vj[0] + vi[1] * vj[1] >= 2 * C_SEC_F * C_SEC_F - 1, f"Sector gap at {i}"
assert 4 * (COS_D_F ** 3) - 3 * COS_D_F < C_SEC_F
assert 4 * (COS_D_F ** 2) * (1 - COS_D_F ** 2) <= SIN_2D_F ** 2

# Single polynomials for k = 0, 1, 2:
#   T_k(th) = a0*(1 + e^{-3i th}) + cu * conj(e_k) * e^{i th} + e_k^2 * e^{-2i th}
#   <G, T_k> = 2*a0 + cu*Re(conj(e_k)*u) + Re(e_k^2 * y) <= gamma0 * U_k
dir_specs = [
    (0, e0, Fraction(31, 10), Fraction(3, 2)),
    (1, e1, Fraction(4, 1),   Fraction(2, 1)),
    (2, e2, Fraction(18, 5),  Fraction(3, 2)),
]
tripling_dir_uy = {}
for k, ek, a0_F, cu_F in dir_specs:
    ek_conj = cplx_conj(ek)
    ek_sq = cplx_mul(ek, ek)
    coeffs = {
        0: (a0_F, Fraction(0)),
        -3: (a0_F, Fraction(0)),
        1: (cu_F * ek_conj[0], cu_F * ek_conj[1]),
        -2: ek_sq,
    }
    U_F, ws = auto_L1_opt(coeffs, M=M_192, w_den=2048)
    rhs_F = gamma0_F * U_F - 2 * a0_F
    tripling_dir_uy[str(k)] = {
        "k": k,
        "e_k": [f2p(ek[0]), f2p(ek[1])],
        "a0": f2p(a0_F),
        "cu": f2p(cu_F),
        "rhs_bound": f2p(rhs_F),
        "poly": serialize_poly(coeffs, ws, U_F, w_den=2048),
    }
    print(f"  (0B) Tripling dir k={k}: cu*Re(conj(e_k)u) + Re(e_k^2 y) <= {float(rhs_F):.6f} (cu={float(cu_F)}, a0={float(a0_F)})", flush=True)

p2["joint_23"] = {
    "M_trig": M_96,
    "w_den": 256,
    "u1_sec": [[f2p(v[0]), f2p(v[1])] for v in u1_sec23],
    "R_joint_23_exact": f2p(R_joint_23_F),
    "R_joint_23_cap": f2p(R_joint_23_cap),
    "cells": joint23_cells,
}
p2["tripling_13_dir_uy"] = {
    "M_trig": M_192,
    "c_sec": f2p(C_SEC_F),
    "cos_delta_lb": f2p(COS_D_F),
    "sin_2delta_ub": f2p(SIN_2D_F),
    "sec8_v": [[f2p(v[0]), f2p(v[1])] for v in SEC8_V],
    "polys": tripling_dir_uy,
}
p2["summary_bounds"]["R_joint_23"] = f2p(R_joint_23_cap)
p2["summary_bounds"]["b3_14"] = f2p(b3_14_F)

print(f"  Step 0 micro-bounds verified against cert/pillar2.json ({time.time()-t0:.1f}s)", flush=True)

# =========================================================================
# STEP 1: LOAD EXACT PILLAR 2 & PILLAR 3 BOUNDS AND BUILD L=2 QUADTREE
# =========================================================================
print("\n=== STEP 1: UPPER HALF-PLANE QUADTREE FOR L=2 (w in [-1,1] x [0,1]) ===", flush=True)
sb = p2["summary_bounds"]
beta_F    = p2f(sb["beta_max"])
Suv_gen_F = p2f(sb["S_uv_gen"])
M_gen_F   = p2f(sb["M_non2_gen"])
M_2314_F  = p2f(sb["M_2314"])
b3_main_F = p2f(sb["b3_main"])
b3_2314_F = p2f(sb["b3_2314"])
b4_std_F  = p2f(sb["b4_std"])
b4_2314_F = p2f(sb["b4_2314"])
u13_F     = p2f(sb["u_13"])
Suv13_F   = p2f(sb["Suv_13"])
M13_F     = p2f(sb["M_13"])
b3_13_F   = p2f(sb["b3_13"])
b4_13_F   = p2f(sb["b4_13"])
Rj13_F    = p2f(sb["R_joint_13"])
Rj23_F    = R_joint_23_cap

# Build exact-Q Mid3 bank on pyth16 unit vectors with c in {5/8, 7/8, 9/8}
mid3_bank = []
for (ux, uy) in pyth16_sorted:
    for c_num in (5, 7, 9):
        c_F = Fraction(c_num, 8)
        coeffs = {
            0: (Fraction(1), Fraction(0)),
            1: (c_F, Fraction(0)),
            -1: (c_F * ux, -c_F * uy),
        }
        U_F, ws = auto_L1_opt(coeffs, M=M_96, w_den=256)
        mid3_bank.append({
            "ux": ux, "uy": uy, "c": c_F, "U": U_F, "ws": ws,
            "rhs": gamma0_F * U_F,
        })

def try_kill_box_mid3(cx, cy, h):
    dx_min = max(Fraction(0), abs(cx) - h)
    dy_min = max(Fraction(0), abs(cy) - h)
    rmin_sq = dx_min * dx_min + dy_min * dy_min
    if rmin_sq > P_lim_F:
        return ("parseval", -1)
    if rmin_sq == 0:
        return None
    dx_max = abs(cx) + h
    dy_max = abs(cy) + h
    rmax_sq = dx_max * dx_max + dy_max * dy_max
    sr_min = rat_lower_sqrt(rmin_sq)
    sr_max = rat_upper_sqrt(rmax_sq)
    if sr_min <= 0:
        return None
    for idx, m in enumerate(mid3_bank):
        lre = m["ux"] * cx + m["uy"] * cy - h * (abs(m["ux"]) + abs(m["uy"]))
        ratio = lre / sr_max if lre >= 0 else lre / sr_min
        if Fraction(1) + m["c"] * sr_min + m["c"] * ratio > m["rhs"]:
            return ("mid3", idx)
    return None

quad_dead = []
alive_32 = []
stack = [
    (Fraction(-1, 2), Fraction(1, 2), Fraction(1, 2)),
    (Fraction(1, 2),  Fraction(1, 2), Fraction(1, 2)),
]
while stack:
    cx, cy, h = stack.pop()
    kres = try_kill_box_mid3(cx, cy, h)
    if kres is not None:
        quad_dead.append((cx, cy, h, kres[0], kres[1]))
    elif h > Fraction(1, 32):
        h2 = h / 2
        for sx in (-1, 1):
            for sy in (-1, 1):
                stack.append((cx + sx * h2, cy + sy * h2, h2))
    else:
        alive_32.append((cx, cy, h))

# Verify exact area sum == 2!
area_tot = sum(4 * h * h for (_, _, h, _, _) in quad_dead) + sum(4 * h * h for (_, _, h) in alive_32)
assert area_tot == Fraction(2), f"Area mismatch: {area_tot}"
print(f"  Upper half-plane quadtree: {len(quad_dead)} dead + {len(alive_32)} alive h=1/32 boxes (exact area = {area_tot})", flush=True)

# =========================================================================
# STEP 2: EXACT-Q HIERARCHICAL NON-DOUBLING PROFILE TREE (100% PARTITION)
# =========================================================================
print("\n=== STEP 2: BUILDING EXACT NON-DOUBLING PROFILE TREE ===", flush=True)

# Exact cubic Bernstein upper bound for 2*(R*u^2 - u^3 - z*u) on [a, b]:
def exact_cubic_b3_cap(R_F, z_F, a_F, b_F, cap_F):
    # Compute value on dense grid to pick tight rational B, then CERTIFY B - 2*(R*u^2 - u^3 - z*u) >= 0 via Bernstein on [a, b]!
    us = np.linspace(float(a_F), float(b_F), 200)
    mx = max(2.0 * (float(R_F) * u * u - u ** 3 - float(z_F) * u) for u in us)
    B_F = Fraction(math.ceil(mx * 100000) + 5, 100000)
    while True:
        # P(u) = B - 2*z*u + 2*R*u^2 - 2*u^3 -> wait: we want B - 2*(R*u^2 - u^3 - z*u) = B + 2*z*u - 2*R*u^2 + 2*u^3 >= 0!
        poly = [B_F, 2 * z_F, -2 * R_F, Fraction(2)]
        # Subdivide [a, b] into 4 sub-intervals for sharp Bernstein positivity
        ok = True
        for i in range(4):
            lo = a_F + (b_F - a_F) * Fraction(i, 4)
            hi = a_F + (b_F - a_F) * Fraction(i + 1, 4)
            bc = bernstein_on_interval(poly, lo, hi)
            if min(bc) < 0:
                ok = False
                break
        if ok:
            break
        B_F += Fraction(1, 10000)
    return min(cap_F, B_F)

# Exact Bernstein-certified bounds:
z_23_F = Fraction(115, 1000)
b3_23_hi_F = exact_cubic_b3_cap(Rj23_F, z_23_F, Fraction(0), Fraction(1), b3_2314_F)
print(f"  Exact Bernstein (2,3) high-|uv| b3 <= {float(b3_23_hi_F):.6f}", flush=True)

z_13_F = Fraction(12, 100)
u_t1 = Fraction(36, 100)
u_t2a = Fraction(395, 1000)
u_t2 = Fraction(43, 100)
u_t3 = Fraction(47, 100)
u_lo0 = Fraction(34, 100)
u_lo1 = Fraction(40, 100)
u_lo2 = Fraction(46, 100)
S2uy13_F = p2f(sb["S2uy_13"])
assert u_lo0 <= S2uy13_F / 3
assert u_lo1 <= S2uy13_F / 3
b3_TloA0_F = u_lo0 * u_lo0 * (S2uy13_F - 2 * u_lo0)
b3_TloA1_F = u_lo1 * u_lo1 * (S2uy13_F - 2 * u_lo1)
b3_Th1_F  = exact_cubic_b3_cap(Rj13_F, z_13_F, Fraction(0), u_t1, b3_13_F)
b3_Th2a_F = exact_cubic_b3_cap(Rj13_F, z_13_F, u_t1, u_t2a, b3_13_F)
b3_Th2b_F = exact_cubic_b3_cap(Rj13_F, z_13_F, u_t2a, u_t2, b3_13_F)
b3_Th3_F  = exact_cubic_b3_cap(Rj13_F, z_13_F, u_t2, u_t3, b3_13_F)
print(f"  Exact Bernstein Tripling b3: Th1<={float(b3_Th1_F):.5f}, Th2a<={float(b3_Th2a_F):.5f}, Th2b<={float(b3_Th2b_F):.5f}, Th3<={float(b3_Th3_F):.5f}, TloA0<={float(b3_TloA0_F):.5f}, TloA1<={float(b3_TloA1_F):.5f}", flush=True)

# Check u*(S - u) monotonicity for u >= S/2:
uG = Fraction(45, 100)
assert uG >= Suv_gen_F / 2
assert u_t2 >= Suv13_F / 2
assert u_t3 >= Suv13_F / 2

C_ZERO = {k: (Fraction(0), Fraction(0)) for k in (2, 3, 4, 5)}

# Build exact sector + truncated b(3) disc sub-profiles for Tripling tiers (T_h2, T_h3, T_h4):
def exact_annulus_sector_disc(r1_F, r2_F, vk):
    # Convex quadratic f(r) = r^2 - 2*c0*c_sec*r + c0^2 on [r1, r2]:
    c0_F = Fraction(round(float((r1_F * C_SEC_F + r2_F) / 2) * 1000), 1000)
    sq1 = r1_F * r1_F - 2 * c0_F * r1_F * C_SEC_F + c0_F * c0_F
    sq2 = r2_F * r2_F - 2 * c0_F * r2_F * C_SEC_F + c0_F * c0_F
    R4_F = rat_upper_sqrt(max(sq1, sq2), D=10000)
    c4 = (c0_F * vk[0], c0_F * vk[1])
    return c4, R4_F

def exact_trunc_b3_2discs(R3_F, X_F):
    # Exact algebraic 2-disc cover of {x^2+y^2 <= R3^2, x <= X}:
    # Upper (y >= 0): center (cx, +cy); Lower (y <= 0): center (cx, -cy).
    # For any (x, y) with x^2+y^2 <= R3^2, x <= X, y >= 0:
    #   |(x,y)-(cx,cy)|^2 <= max( (-R3-cx)^2 + cy^2, (X-cx)^2 + cy^2, (X-cx)^2 + (yX - cy)^2 )
    # where yX = sqrt(R3^2 - X^2) (using exact rational interval [yX_lo, yX_hi] for (yX - cy)^2)!
    cx_F = Fraction(round(float((X_F - R3_F) / 2) * 1000), 1000)
    cy_F = Fraction(round(float(R3_F * Fraction(43, 100)) * 1000), 1000)
    d1 = (-R3_F - cx_F) ** 2 + cy_F ** 2
    d2 = (X_F - cx_F) ** 2 + cy_F ** 2
    if X_F >= R3_F:
        d3 = d2
    else:
        yX_sq = R3_F * R3_F - X_F * X_F
        yX_lo = rat_lower_sqrt(yX_sq, D=10000)
        yX_hi = rat_upper_sqrt(yX_sq, D=10000)
        d3 = (X_F - cx_F) ** 2 + max((yX_lo - cy_F) ** 2, (yX_hi - cy_F) ** 2)
    # Also check (0, R3) just in case? Wait: by concavity of cx*x + cy*sqrt(R^2-x^2),
    # min over [-R, X] is ALWAYS at -R or X! Still, verify explicitly that (-cx)^2 + (R3-cy)^2 <= max(d1,d2,d3)
    d_top = cx_F ** 2 + (R3_F - cy_F) ** 2
    rad_F = rat_upper_sqrt(max(d1, d2, d3, d_top), D=10000)
    return ((cx_F, cy_F), rad_F), ((cx_F, -cy_F), rad_F)

PROFILES = {}
CHILDREN = {}

def reg_prof(name, c_dict, r_dict, children=None):
    PROFILES[name] = (c_dict, r_dict)
    if children is not None:
        CHILDREN[name] = children

# Root unified ND profile
reg_prof("ANY_ND", C_ZERO, {
    2: M_gen_F, 3: b3_13_F, 4: b4_13_F, 5: beta_F ** 4
}, ["G_std", "G_2314", "T_lo", "T_hi"])

# Level 1 -> Level 2
reg_prof("G_std", C_ZERO, {
    2: M_gen_F, 3: b3_main_F, 4: b4_std_F, 5: beta_F ** 4
}, ["GenA", "GenB"])
reg_prof("GenA", C_ZERO, {
    2: M_gen_F, 3: b3_main_F, 4: b4_std_F, 5: uG ** 4
})
reg_prof("GenB", C_ZERO, {
    2: uG * (Suv_gen_F - uG), 3: b3_main_F, 4: b4_std_F, 5: beta_F ** 4
})

reg_prof("G_2314", C_ZERO, {
    2: M_2314_F, 3: b3_2314_F, 4: b4_2314_F, 5: beta_F ** 4
}, ["P14", "P23_lo", "P23_hi"])
reg_prof("P14", C_ZERO, {
    2: M_2314_F, 3: b3_14_F, 4: b4_2314_F, 5: beta_F ** 4
})
reg_prof("P23_lo", C_ZERO, {
    2: z_23_F, 3: b3_2314_F, 4: b4_2314_F, 5: beta_F ** 4
})
reg_prof("P23_hi", C_ZERO, {
    2: M_2314_F, 3: b3_23_hi_F, 4: b4_2314_F, 5: beta_F ** 4
})

reg_prof("T_lo", C_ZERO, {
    2: z_13_F, 3: b3_13_F, 4: b4_13_F, 5: (u13_F ** 4) * beta_F
}, ["T_loA0", "T_loA1", "T_loB1", "T_loB2"])
reg_prof("T_loA0", C_ZERO, {
    2: z_13_F, 3: b3_TloA0_F, 4: u_lo0 ** 3, 5: (u_lo0 ** 4) * beta_F
})
reg_prof("T_hi", C_ZERO, {
    2: M13_F, 3: b3_13_F, 4: b4_13_F, 5: (u13_F ** 4) * beta_F
}, ["T_h1", "T_h2a", "T_h2b", "T_h3", "T_h4"])

reg_prof("T_h1", C_ZERO, {
    2: M13_F, 3: b3_Th1_F, 4: u_t1 ** 3, 5: (u_t1 ** 4) * beta_F
})

# Tripling high tiers + T_loA1/T_loB1/T_loB2 with 8-sector + truncated b(3) refinement
t_tiers = [
    ("T_loA1", u_lo0, u_lo1, z_13_F,                 b3_TloA1_F, u_lo1 ** 3, (u_lo1 ** 4) * beta_F),
    ("T_loB1", u_lo1, u_lo2, z_13_F,                 b3_13_F,    u_lo2 ** 3, (u_lo2 ** 4) * beta_F),
    ("T_loB2", u_lo2, u13_F, z_13_F,                 b3_13_F,    b4_13_F,    (u13_F ** 4) * beta_F),
    ("T_h2a",  u_t1,  u_t2a, M13_F,                  b3_Th2a_F,  u_t2a ** 3, (u_t2a ** 4) * beta_F),
    ("T_h2b",  u_t2a, u_t2,  M13_F,                  b3_Th2b_F,  u_t2 ** 3,  (u_t2 ** 4) * beta_F),
    ("T_h3",   u_t2,  u_t3,  u_t2 * (Suv13_F - u_t2),b3_Th3_F,   u_t3 ** 3,  (u_t3 ** 4) * beta_F),
    ("T_h4",   u_t3,  u13_F, u_t3 * (Suv13_F - u_t3),b3_13_F,    b4_13_F,    (u13_F ** 4) * beta_F),
]
for tname, a_F, b_F, r2_F, r3_F, r4_F, r5_F in t_tiers:
    sec_names = [f"{tname}_s{k}" for k in range(8)]
    reg_prof(tname, C_ZERO, {2: r2_F, 3: r3_F, 4: r4_F, 5: r5_F}, sec_names)
    for k in range(8):
        c4_k, R4_k = exact_annulus_sector_disc(a_F ** 3, b_F ** 3, SEC8_V[k])
        c_sec = dict(C_ZERO)
        c_sec[4] = c4_k
        r_sec = {2: r2_F, 3: r3_F, 4: R4_k, 5: r5_F}
        if k in (3, 4, 5):
            reg_prof(f"{tname}_s{k}", c_sec, r_sec)
        else:
            # Map k in {0,1,2,6,7} -> k_sym in {0,1,2} (by conjugation, k=7 mirrors k=1, k=6 mirrors k=2)
            k_sym = k if k <= 2 else (8 - k)
            d_info = tripling_dir_uy[str(k_sym)]
            cu_F = p2f(d_info["cu"])
            rhs_F = p2f(d_info["rhs_bound"])
            # Re(e_k^2 y) <= rhs_F - cu_F * a_F * COS_D_F
            ry_ub = max(Fraction(0), rhs_F - cu_F * a_F * COS_D_F)
            X_real = b_F * b_F * ry_ub + SIN_2D_F * r3_F
            (c3_p, R3_sub), (c3_m, _) = exact_trunc_b3_2discs(r3_F, X_real)
            c_p = dict(c_sec); c_p[3] = c3_p
            c_m = dict(c_sec); c_m[3] = c3_m
            r_sub = dict(r_sec); r_sub[3] = R3_sub
            # Also prepare 2-rectangle sub-split of lower half just in case any leaf needs it
            xm_F = (X_real - r3_F) / 2
            c_mL = dict(c_sec); c_mL[3] = ((-r3_F + xm_F) / 2, -r3_F / 2)
            c_mR = dict(c_sec); c_mR[3] = ((xm_F + X_real) / 2, -r3_F / 2)
            rad_rect = rat_upper_sqrt(((xm_F - (-r3_F)) / 2) ** 2 + (r3_F / 2) ** 2, D=10000)
            r_rect = dict(r_sec); r_rect[3] = rad_rect

            reg_prof(f"{tname}_s{k}", c_sec, r_sec, [f"{tname}_s{k}_p", f"{tname}_s{k}_m"])
            reg_prof(f"{tname}_s{k}_p", c_p, r_sub)
            reg_prof(f"{tname}_s{k}_m", c_m, r_sub, [f"{tname}_s{k}_mL", f"{tname}_s{k}_mR"])
            reg_prof(f"{tname}_s{k}_mL", c_mL, r_rect)
            reg_prof(f"{tname}_s{k}_mR", c_mR, r_rect)

print(f"  Registered {len(PROFILES)} hierarchical ND profiles ({len(CHILDREN)} internal nodes)", flush=True)

# =========================================================================
# 2-JUMP EXACT-Q VERIFIER & SHARED BANK + LP SOLVER
# =========================================================================
def verify_2jump_Q(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, t1_F, t2_F, U1_F, U2_F, K=5):
    wp = {1: (wc_r, wc_i)}
    Rp = {1: rw_F}
    aw = cplx_abs_upper(wc_r, wc_i)
    for k in range(2, K + 1):
        pr, pi = wp[k - 1]
        wp[k] = (pr * wc_r - pi * wc_i, pr * wc_i + pi * wc_r)
        Rp[k] = cplx_abs_upper(pr, pi) * rw_F + aw * Rp[k - 1] + rw_F * Rp[k - 1]
    lb = t1_F.get(0, (Fraction(0), Fraction(0)))[0] + t1_F.get(1, (Fraction(0), Fraction(0)))[0] \
       + t2_F.get(0, (Fraction(0), Fraction(0)))[0] + t2_F.get(1, (Fraction(0), Fraction(0)))[0]
    t1m1 = t1_F.get(-1, (Fraction(0), Fraction(0)))
    t2p2 = t2_F.get(2, (Fraction(0), Fraction(0)))
    cwr = t1m1[0] + t2p2[0]
    cwi = t1m1[1] + t2p2[1]
    lb += (cwr * wc_r - cwi * wc_i) - cplx_abs_upper(cwr, cwi) * rw_F
    for k in range(2, K + 1):
        wkr, wki = wp[k]
        t1kr, t1ki = t1_F.get(k, (Fraction(0), Fraction(0)))
        t2r, t2i = t2_F.get(k + 1, (Fraction(0), Fraction(0)))
        mRr = t1kr + (t2r * wkr - t2i * wki)
        mRi = t1ki + (t2r * wki + t2i * wkr)
        cRr, cRi = cR_F.get(k, (Fraction(0), Fraction(0)))
        rRk = rR_F[k]
        lb += (mRr * cRr - mRi * cRi) - cplx_abs_upper(mRr, mRi) * rRk \
            - cplx_abs_upper(t2r, t2i) * Rp[k] * (cplx_abs_upper(cRr, cRi) + rRk)

        t1mr, t1mi = t1_F.get(-k, (Fraction(0), Fraction(0)))
        t2mr, t2mi = t2_F.get(-(k - 1), (Fraction(0), Fraction(0)))
        mLr = (t1mr * wkr - t1mi * wki) + t2mr
        mLi = (t1mr * wki + t1mi * wkr) + t2mi
        cLr, cLi = cL_F.get(k, (Fraction(0), Fraction(0)))
        rLk = rL_F[k]
        lb += (mLr * cLr - mLi * cLi) - cplx_abs_upper(mLr, mLi) * rLk \
            - cplx_abs_upper(t1mr, t1mi) * Rp[k] * (cplx_abs_upper(cLr, cLi) + rLk)
    rhs = gamma0_F * (U1_F + U2_F)
    return lb > rhs, lb - rhs

def fast_float_check_2jump(wc, rw, w_pow, R_pow, cR_c, rR_f, cL_c, rL_f, entry):
    K = entry["K"]
    t1 = entry["t1_c"]; t2 = entry["t2_c"]
    lb = entry["const_f"]
    cw = t1.get(-1, 0j) + t2.get(2, 0j)
    lb += (cw * wc).real - abs(cw) * rw
    for k in range(2, K + 1):
        wk = w_pow[k]; Rk = R_pow[k]
        t2k = t2.get(k + 1, 0j)
        mR = t1.get(k, 0j) + t2k * wk
        cRk = cR_c.get(k, 0j); rRk = rR_f[k]
        lb += (mR * cRk).real - abs(mR) * rRk - abs(t2k) * Rk * (abs(cRk) + rRk)
        t1mk = t1.get(-k, 0j)
        mL = t1mk * wk + t2.get(-(k - 1), 0j)
        cLk = cL_c.get(k, 0j); rLk = rL_f[k]
        lb += (mL * cLk).real - abs(mL) * rLk - abs(t1mk) * Rk * (abs(cLk) + rLk)
    return lb - entry["rhs_f"]

bank_2j = []

def add_to_bank_2j(K, t1_F, t2_F, U1_F, ws1, U2_F, ws2):
    wid = len(bank_2j)
    t1_c = {k: complex(float(kr), float(ki)) for k, (kr, ki) in t1_F.items()}
    t2_c = {k: complex(float(kr), float(ki)) for k, (kr, ki) in t2_F.items()}
    const_f = float(t1_F.get(0, (Fraction(0), Fraction(0)))[0] + t1_F.get(1, (Fraction(0), Fraction(0)))[0]
                  + t2_F.get(0, (Fraction(0), Fraction(0)))[0] + t2_F.get(1, (Fraction(0), Fraction(0)))[0])
    bank_2j.append({
        "K": K,
        "t1_F": t1_F, "t2_F": t2_F,
        "U1_F": U1_F, "ws1": ws1,
        "U2_F": U2_F, "ws2": ws2,
        "t1_c": t1_c, "t2_c": t2_c,
        "const_f": const_f,
        "rhs_f": float(gamma0_F * (U1_F + U2_F)),
    })
    return wid

_BANK_CACHE = {"n": 0}
def _sync_bank_np():
    n = len(bank_2j)
    if _BANK_CACHE["n"] == n:
        return _BANK_CACHE
    Ks = np.array([e["K"] for e in bank_2j], dtype=np.int32)
    consts = np.array([e["const_f"] - e["rhs_f"] for e in bank_2j], dtype=np.float64)
    cw = np.array([e["t1_c"].get(-1, 0j) + e["t2_c"].get(2, 0j) for e in bank_2j], dtype=np.complex128)
    t1p = np.zeros((n, 6), dtype=np.complex128)
    t2p = np.zeros((n, 6), dtype=np.complex128)
    t1m = np.zeros((n, 6), dtype=np.complex128)
    t2m = np.zeros((n, 6), dtype=np.complex128)
    for i, e in enumerate(bank_2j):
        for k in range(2, e["K"] + 1):
            t1p[i, k] = e["t1_c"].get(k, 0j)
            t2p[i, k] = e["t2_c"].get(k + 1, 0j)
            t1m[i, k] = e["t1_c"].get(-k, 0j)
            t2m[i, k] = e["t2_c"].get(-(k - 1), 0j)
    _BANK_CACHE.update({"n": n, "Ks": Ks, "consts": consts, "cw": cw,
                        "t1p": t1p, "t2p": t2p, "t1m": t1m, "t2m": t2m})
    return _BANK_CACHE

def try_bank_2j(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, max_K=5, recent_first=True):
    n = len(bank_2j)
    if n == 0:
        return -1
    bc = _sync_bank_np()
    wc = complex(float(wc_r), float(wc_i)); rw = float(rw_F)
    w_pow = {1: wc}; R_pow = {1: rw}
    for k in range(2, max_K + 1):
        w_pow[k] = w_pow[k - 1] * wc
        R_pow[k] = abs(w_pow[k - 1]) * rw + abs(wc) * R_pow[k - 1] + rw * R_pow[k - 1]
    margin = bc["consts"] + np.real(bc["cw"] * wc) - np.abs(bc["cw"]) * rw
    for k in range(2, max_K + 1):
        wk = w_pow[k]; Rk = R_pow[k]
        vR = cR_F.get(k); cr = complex(float(vR[0]), float(vR[1])) if vR else 0j
        rr = float(rR_F[k])
        mR = bc["t1p"][:, k] + bc["t2p"][:, k] * wk
        if cr != 0j:
            margin = margin + np.real(mR * cr)
        margin = margin - np.abs(mR) * rr - np.abs(bc["t2p"][:, k]) * (Rk * (abs(cr) + rr))
        vL = cL_F.get(k); cl = complex(float(vL[0]), float(vL[1])) if vL else 0j
        rl = float(rL_F[k])
        mL = bc["t1m"][:, k] * wk + bc["t2m"][:, k]
        if cl != 0j:
            margin = margin + np.real(mL * cl)
        margin = margin - np.abs(mL) * rl - np.abs(bc["t1m"][:, k]) * (Rk * (abs(cl) + rl))
    mask = (bc["Ks"] <= max_K) & (margin > 1e-6)
    cands = np.flatnonzero(mask)
    if len(cands) == 0:
        return -1
    # Check best-margin candidate first!
    cands = cands[np.argsort(-margin[cands])]
    for wid in cands:
        wid = int(wid)
        ent = bank_2j[wid]
        ok, _ = verify_2jump_Q(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F,
                               ent["t1_F"], ent["t2_F"], ent["U1_F"], ent["U2_F"], K=ent["K"])
        if ok:
            return wid
    return -1

_TH192 = np.linspace(0, 2 * np.pi, 192, endpoint=False)
_EXP192 = {k: np.exp(1j * k * _TH192) for k in range(-7, 8)}

def _fast_L1_192(t_F):
    vals = np.zeros(192, dtype=np.complex128)
    for k, (kr, ki) in t_F.items():
        if kr != 0 or ki != 0:
            vals += complex(float(kr), float(ki)) * _EXP192[k]
    return float(np.mean(np.abs(vals)))

def solve_2jump_LP(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, K=5, den=256, thorough=True, ultra=False):
    wc = complex(float(wc_r), float(wc_i)); rw = float(rw_F)
    w_pow = {1: wc}; R_pow = {1: rw}
    for k in range(2, K + 1):
        w_pow[k] = w_pow[k - 1] * wc
        R_pow[k] = abs(w_pow[k - 1]) * rw + abs(wc) * R_pow[k - 1] + rw * R_pow[k - 1]
    k1s = list(range(-K, K + 1)); k2s = list(range(-(K - 1), K + 2))
    n1 = len(k1s); n2 = len(k2s)
    i1 = {k: idx for idx, k in enumerate(k1s)}; i2 = {k: idx for idx, k in enumerate(k2s)}

    def run_lp(N_th, n_gon):
        c_gon = np.cos(np.pi / n_gon)
        phis = np.linspace(0, 2 * np.pi, n_gon, endpoint=False)
        th = np.linspace(0, 2 * np.pi, N_th, endpoint=False)
        off_t2 = 2 * n1; off_acw = off_t2 + 2 * n2; off_R = off_acw + 1
        off_L = off_R + 2 * (K - 1); off_m1 = off_L + 2 * (K - 1); off_m2 = off_m1 + N_th
        nv = off_m2 + N_th
        A_rows = []; b_rows = []
        def add_nb(clist, va):
            for phi in phis:
                ep = np.exp(1j * phi); row = np.zeros(nv)
                for (ir, ii, mult) in clist:
                    c = ep * mult; row[ir] += c.real; row[ii] += -c.imag
                row[va] = -c_gon; A_rows.append(row); b_rows.append(0.0)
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
        A_eq[0, i1[0]] += 1.0; A_eq[0, i1[1]] += 1.0
        A_eq[0, off_t2 + i2[0]] += 1.0; A_eq[0, off_t2 + i2[1]] += 1.0
        A_eq[0, i1[-1]] += wc.real; A_eq[0, n1 + i1[-1]] += -wc.imag
        A_eq[0, off_t2 + i2[2]] += wc.real; A_eq[0, off_t2 + n2 + i2[2]] += -wc.imag
        A_eq[0, off_acw] = -rw
        for idx_k, k in enumerate(range(2, K + 1)):
            cRr, cRi = cR_F.get(k, (Fraction(0), Fraction(0)))
            cr = complex(float(cRr), float(cRi)); rr = float(rR_F[k])
            if cr != 0j:
                A_eq[0, i1[k]] += cr.real; A_eq[0, n1 + i1[k]] += -cr.imag
                m2 = w_pow[k] * cr
                A_eq[0, off_t2 + i2[k + 1]] += m2.real; A_eq[0, off_t2 + n2 + i2[k + 1]] += -m2.imag
            A_eq[0, off_R + 2 * idx_k] = -rr
            A_eq[0, off_R + 2 * idx_k + 1] = -R_pow[k] * (abs(cr) + rr)
            cLr, cLi = cL_F.get(k, (Fraction(0), Fraction(0)))
            cl = complex(float(cLr), float(cLi)); rl = float(rL_F[k])
            if cl != 0j:
                m1 = w_pow[k] * cl
                A_eq[0, i1[-k]] += m1.real; A_eq[0, n1 + i1[-k]] += -m1.imag
                A_eq[0, off_t2 + i2[-(k - 1)]] += cl.real; A_eq[0, off_t2 + n2 + i2[-(k - 1)]] += -cl.imag
            A_eq[0, off_L + 2 * idx_k] = -rl
            A_eq[0, off_L + 2 * idx_k + 1] = -R_pow[k] * (abs(cl) + rl)

        c_obj = np.zeros(nv); c_obj[off_m1:] = 1.0 / N_th
        return linprog(c_obj, A_ub=np.array(A_rows), b_ub=np.array(b_rows), A_eq=A_eq, b_eq=np.array([1.0]),
                       bounds=[(None, None)] * off_acw + [(0.0, None)] * (nv - off_acw), method="highs"), off_acw, off_t2

    if ultra:
        cfgs = ((32, 16, 256), (64, 24, 512), (96, 36, 1024))
    elif thorough:
        cfgs = ((32, 16, 256), (64, 24, 512))
    else:
        cfgs = ((32, 16, 256),)
    cR_c = {k: complex(float(v[0]), float(v[1])) for k, v in cR_F.items()}
    rR_f = {k: float(v) for k, v in rR_F.items()}
    cL_c = {k: complex(float(v[0]), float(v[1])) for k, v in cL_F.items()}
    rL_f = {k: float(v) for k, v in rL_F.items()}
    for (N_th, n_gon, den_cur) in cfgs:
        res, off_acw, off_t2 = run_lp(N_th, n_gon)
        if not res.success:
            return -1
        c_gon = math.cos(math.pi / n_gon)
        # Strict lower bound: res.fun * c_gon <= true_L1 (up to ~1e-4 trapezoidal quadrature)!
        if res.fun * c_gon >= 1.0 / gamma0 + 0.0003:
            return -1
        sc = max(1e-6, float(np.max(np.abs(res.x[:off_acw]))))
        x = res.x / sc
        t1_F = {k: (Fraction(round(x[i1[k]] * den_cur), den_cur), Fraction(round(x[n1 + i1[k]] * den_cur), den_cur)) for k in k1s}
        t2_F = {k: (Fraction(round(x[off_t2 + i2[k]] * den_cur), den_cur), Fraction(round(x[off_t2 + n2 + i2[k]] * den_cur), den_cur)) for k in k2s}
        # Fast float M=192 pre-check BEFORE exact Fraction auto_L1_opt!
        t1_c = {k: complex(float(v[0]), float(v[1])) for k, v in t1_F.items()}
        t2_c = {k: complex(float(v[0]), float(v[1])) for k, v in t2_F.items()}
        const_f = (t1_c.get(0, 0j) + t1_c.get(1, 0j) + t2_c.get(0, 0j) + t2_c.get(1, 0j)).real
        U1_est = _fast_L1_192(t1_F)
        U2_est = _fast_L1_192(t2_F)
        est_ent = {"K": K, "t1_c": t1_c, "t2_c": t2_c, "const_f": const_f, "rhs_f": gamma0 * (U1_est + U2_est)}
        if fast_float_check_2jump(wc, rw, w_pow, R_pow, cR_c, rR_f, cL_c, rL_f, est_ent) <= -1e-4:
            continue
        U1_F, ws1 = auto_L1_opt(t1_F, M=M_192, w_den=2048)
        U2_F, ws2 = auto_L1_opt(t2_F, M=M_192, w_den=2048)
        ok, _ = verify_2jump_Q(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, t1_F, t2_F, U1_F, U2_F, K=K)
        if ok:
            wid = add_to_bank_2j(K, t1_F, t2_F, U1_F, ws1, U2_F, ws2)
            t1_sw = {k: t2_F.get(1 - k, (Fraction(0), Fraction(0))) for k in k1s}
            t2_sw = {k: t1_F.get(1 - k, (Fraction(0), Fraction(0))) for k in k2s}
            if t1_sw != t1_F or t2_sw != t2_F:
                U1s, ws1s = auto_L1_opt(t1_sw, M=M_192, w_den=2048)
                U2s, ws2s = auto_L1_opt(t2_sw, M=M_192, w_den=2048)
                add_to_bank_2j(K, t1_sw, t2_sw, U1s, ws1s, U2s, ws2s)
            return wid
    return -1

def kill_or_solve(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, K=5, thorough=True, ultra=False):
    wid = try_bank_2j(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, max_K=K)
    if wid >= 0:
        return wid
    return solve_2jump_LP(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, K=K, thorough=thorough, ultra=ultra)

# =========================================================================
# STEP 3: CLOSE 100% OF L=2 (NON-DOUBLING + NON-DOUBLING)
# =========================================================================
print("\n=== STEP 3: CLOSING 100% OF L=2 (ND + ND) ACROSS ALL 211 UPPER-HALF BOXES ===", flush=True)
r_by_h = {
    Fraction(1, 32):  rat_upper_sqrt(Fraction(2, 32 * 32), D=10000),
    Fraction(1, 64):  rat_upper_sqrt(Fraction(2, 64 * 64), D=10000),
    Fraction(1, 128): rat_upper_sqrt(Fraction(2, 128 * 128), D=10000),
    Fraction(1, 256): rat_upper_sqrt(Fraction(2, 256 * 256), D=10000),
    Fraction(1, 512): rat_upper_sqrt(Fraction(2, 512 * 512), D=10000),
}

# Depth of a profile node in the ND tree (used to pick which side to expand next)
PROF_DEPTH = {}
def compute_depth(name, d=0):
    PROF_DEPTH[name] = d
    for ch in CHILDREN.get(name, []):
        compute_depth(ch, d + 1)
compute_depth("ANY_ND")

def solve_nd_pair(cx, cy, h, pR, pL):
    rw_F = r_by_h[h]
    cR, rR = PROFILES[pR]
    cL, rL = PROFILES[pL]
    canR = pR in CHILDREN
    canL = pL in CHILDREN
    is_leaf_prof = (not canR) and (not canL)
    # Fast path: ALWAYS try existing shared bank first!
    wid = try_bank_2j(cx, cy, rw_F, cR, rR, cL, rL, max_K=5)
    if wid >= 0:
        return {"type": "leaf", "pR": pR, "pL": pL, "wid": wid}
    # Only run LP thoroughly on leaf profiles (or h=1/128/256), and use fast (32,16) LP on internal nodes!
    # Also skip LP completely on depth-3 sector parents (_s0, _s1, _s2, _s6, _s7) when BOTH sides can still split to _p/_m!
    dR = PROF_DEPTH[pR]; dL = PROF_DEPTH[pL]
    skip_lp = (dR == 3 and canR) or (dL == 3 and canL)
    if not skip_lp:
        thorough = (h <= Fraction(1, 128)) and ((not canR) or dR >= 4) and ((not canL) or dL >= 4)
        wid = solve_2jump_LP(cx, cy, rw_F, cR, rR, cL, rL, K=5, thorough=thorough)
        if wid >= 0:
            return {"type": "leaf", "pR": pR, "pL": pL, "wid": wid}
    # Strategy:
    # 1. If h == 1/32 and pR == pL == ANY_ND, first subdivide box to h=1/64!
    if h == Fraction(1, 32) and pR == "ANY_ND" and pL == "ANY_ND":
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kres = try_kill_box_mid3(bx, by, h2)
                if kres is not None:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": kres[0], "mid3_id": kres[1]})
                else:
                    sub = solve_nd_pair(bx, by, h2, "ANY_ND", "ANY_ND")
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": "sub", "tree": sub})
        return {"type": "split_box", "kids": kids}

    # 2. If pR or pL can be expanded at depth < 2 (ANY_ND -> G/T -> GenA/P14/Th*), expand the shallower one!
    if (canR and dR < 2) or (canL and dL < 2):
        if canR and (not canL or dR <= dL):
            return {"type": "split_R", "pR": pR, "pL": pL,
                    "subs": [solve_nd_pair(cx, cy, h, ch, pL) for ch in CHILDREN[pR]]}
        else:
            return {"type": "split_L", "pR": pR, "pL": pL,
                    "subs": [solve_nd_pair(cx, cy, h, pR, ch) for ch in CHILDREN[pL]]}

    # 3. If box is still h=1/64, subdivide box to h=1/128 BEFORE expanding sectors!
    if h == Fraction(1, 64):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kres = try_kill_box_mid3(bx, by, h2)
                if kres is not None:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": kres[0], "mid3_id": kres[1]})
                else:
                    sub = solve_nd_pair(bx, by, h2, pR, pL)
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": "sub", "tree": sub})
        return {"type": "split_box", "kids": kids}

    # 4. At h=1/128, expand remaining profile children (sectors -> 2-disc -> rect)!
    if canR or canL:
        if canR and (not canL or dR <= dL):
            return {"type": "split_R", "pR": pR, "pL": pL,
                    "subs": [solve_nd_pair(cx, cy, h, ch, pL) for ch in CHILDREN[pR]]}
        else:
            return {"type": "split_L", "pR": pR, "pL": pL,
                    "subs": [solve_nd_pair(cx, cy, h, pR, ch) for ch in CHILDREN[pL]]}

    # 5. Last resort: subdivide h=1/128 -> h=1/256
    if h == Fraction(1, 128):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                sub = solve_nd_pair(bx, by, h2, pR, pL)
                kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": "sub", "tree": sub})
        return {"type": "split_box", "kids": kids}

    raise RuntimeError(f"FAILED to close ND pair ({pR}, {pL}) at box ({cx}, {cy}, h={h})!")

import pickle, os as _os
_CKPT = "/tmp/p4_step3_v2.pkl"
if _os.path.exists(_CKPT):
    with open(_CKPT, "rb") as _f:
        _ck = pickle.load(_f)
    nd_box_certs = _ck["nd_box_certs"]
    bank_2j[:] = _ck["bank_2j"]
    _BANK_CACHE["n"] = 0
    print(f"  ==> Loaded Step 3 cache: {len(nd_box_certs)} ND boxes, bank_2j={len(bank_2j)} ({time.time()-t0:.1f}s)", flush=True)
else:
    nd_box_certs = []
    n_easy32 = 0
    for idx, (cx, cy, h) in enumerate(alive_32):
        tree = solve_nd_pair(cx, cy, h, "ANY_ND", "ANY_ND")
        if tree["type"] == "leaf":
            n_easy32 += 1
        nd_box_certs.append({"cx": f2p(cx), "cy": f2p(cy), "h": f2p(h), "tree": tree})
        if (idx + 1) % 30 == 0 or tree["type"] != "leaf":
            print(f"  ND box {idx+1:3d}/{len(alive_32)} ({float(cx):+.4f},{float(cy):+.4f}): {tree['type']:9s} | bank_2j={len(bank_2j)} ({time.time()-t0:.1f}s)", flush=True)
    with open(_CKPT, "wb") as _f:
        pickle.dump({"nd_box_certs": nd_box_certs, "bank_2j": list(bank_2j)}, _f)
    print(f"  ==> L=2 (ND + ND) 100% CLOSED! ({n_easy32}/{len(alive_32)} single-leaf at h=1/32, bank_2j={len(bank_2j)}, {time.time()-t0:.1f}s)", flush=True)

# =========================================================================
# STEP 4: CLOSE 100% OF L=2 (ANY-LEFT + DOUBLING-RIGHT)
#   Covers BOTH (ND + Doubling) AND (Doubling + Doubling) simultaneously!
# =========================================================================
print("\n=== STEP 4: CLOSING 100% OF L=2 (ANY-LEFT + DOUBLING-RIGHT) ===", flush=True)
with open("cert/pillar3_L1.json") as f:
    p3 = json.load(f)
d4 = p3["doubling_4d"]

coarse_q1 = [tuple(p2f(v) for v in c) for c in d4["coarse_q1"]]
fine_q1   = [tuple(p2f(v) for v in c) for c in d4["fine_q1"]]
n_cq1 = len(coarse_q1)
n_fq1 = len(fine_q1)
coarse_full = list(coarse_q1) + [(czr, -czi, Rz, cu2r, -cu2i, Ru2) for (czr, czi, Rz, cu2r, cu2i, Ru2) in coarse_q1]
fine_full   = list(fine_q1)   + [(czr, -czi, Rz, cu2r, -cu2i, Ru2) for (czr, czi, Rz, cu2r, cu2i, Ru2) in fine_q1]

# Reconstruct exact surviving 5762 raw h=1/32 boxes from pillar3_L1.json!
r32_F = p2f(d4["r32"])
h16_F = Fraction(1, 16)
h32_F = Fraction(1, 32)
u_all = [(p2f(a), p2f(b)) for a, b in d4["u_all"]]
v_all = [(p2f(a), p2f(b)) for a, b in d4["v_all"]]
u_surv = [u_all[i] for i in range(len(u_all)) if d4["wit_u"][i] == -1]
v_surv = [v_all[i] for i in range(len(v_all)) if d4["wit_v"][i] == -1]
uv16 = []
for (ux, uy) in u_surv:
    dxu = max(Fraction(0), abs(ux) - h16_F); dyu = max(Fraction(0), abs(uy) - h16_F)
    r2u = dxu * dxu + dyu * dyu
    for (vx, vy) in v_surv:
        dxv = max(Fraction(0), abs(vx) - h16_F); dyv = max(Fraction(0), abs(vy) - h16_F)
        if r2u + dxv * dxv + dyv * dyv <= P_lim_F:
            uv16.append((ux, uy, vx, vy))
assert len(uv16) == len(d4["wit_uv16"])
uv16_surv = [uv16[i] for i in range(len(uv16)) if d4["wit_uv16"][i] == -1]
uv32 = []
for (ux, uy, vx, vy) in uv16_surv:
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            ux2 = ux + s1 * h32_F; uy2 = uy + s2 * h32_F
            dxu = max(Fraction(0), abs(ux2) - h32_F); dyu = max(Fraction(0), abs(uy2) - h32_F)
            r2u = dxu * dxu + dyu * dyu
            for s3 in (-1, 1):
                for s4 in (-1, 1):
                    vx2 = vx + s3 * h32_F; vy2 = vy + s4 * h32_F
                    dxv = max(Fraction(0), abs(vx2) - h32_F); dyv = max(Fraction(0), abs(vy2) - h32_F)
                    if r2u + dxv * dxv + dyv * dyv <= P_lim_F:
                        uv32.append((ux2, uy2, vx2, vy2))
assert len(uv32) == len(d4["wit_uv32"])
uv32_surv = [uv32[i] for i in range(len(uv32)) if d4["wit_uv32"][i] == -1]
n_raw_q1 = len(uv32_surv)
assert n_raw_q1 == len(d4["box2fine"])

def box_z_u2_exact(ux, uy, vx, vy, r_F):
    zr = ux * vx - uy * vy; zi = ux * vy + uy * vx
    au = cplx_abs_upper(ux, uy); av = cplx_abs_upper(vx, vy)
    Rz = au * r_F + av * r_F + r_F * r_F
    u2r = ux * ux - uy * uy; u2i = 2 * ux * uy
    Ru2 = r_F * (2 * au + r_F)
    return (zr, zi, Rz, u2r, u2i, Ru2)

raw_q1_zu2 = [box_z_u2_exact(ux, uy, vx, vy, r32_F) for (ux, uy, vx, vy) in uv32_surv]
raw_full_zu2 = list(raw_q1_zu2) + [(zr, -zi, Rz, u2r, -u2i, Ru2) for (zr, zi, Rz, u2r, u2i, Ru2) in raw_q1_zu2]

# Build coarse_full -> fine_full and fine_full -> raw_full mappings!
coarse_to_fine = [set() for _ in range(2 * n_cq1)]
fine_to_raw = [[] for _ in range(2 * n_fq1)]
for bi in range(n_raw_q1):
    ci = d4["box2coarse"][bi]
    fi = d4["box2fine"][bi]
    coarse_to_fine[ci].add(fi)
    coarse_to_fine[ci + n_cq1].add(fi + n_fq1)
    fine_to_raw[fi].append(bi)
    fine_to_raw[fi + n_fq1].append(bi + n_raw_q1)
coarse_to_fine = [sorted(s) for s in coarse_to_fine]

# Exact Pillar 2 hard_2A bounds for Doubling (1, 2): (-1, 2) => |u| <= beta_m12, (3, 2) => |c(3)| <= beta_32!
w_den2 = int(p2["w_den"])
beta_m12_F = Fraction(0)
beta_32_F = Fraction(0)
for e in p2["hard_2A"]:
    if (e["s"], e["q"]) in ((-1, 2), (3, 2)):
        cs = {int(k): (p2f(v[0]), p2f(v[1])) for k, v in e["coeffs"].items()}
        ws = [Fraction(n, w_den2) for n in e["ws"]]
        U_tmp = exact_L1_upper_bound_fast(cs, ws, cos96, sin96, sinc96, D=D_TRIG)
        val_tmp = (gamma0_F * U_tmp - cs[0][0] - cs[2][0]) / c28_F
        if e["s"] == -1 and val_tmp > beta_m12_F:
            beta_m12_F = val_tmp
        elif e["s"] == 3 and val_tmp > beta_32_F:
            beta_32_F = val_tmp

# Unified ANY_ALL left caps (covers ALL non-doubling AND ALL doubling boundaries!)
max_b2_d = max(cplx_abs_upper(r[0], r[1]) + r[2] for r in raw_q1_zu2)
max_b3_d = beta_m12_F * beta_m12_F
max_b4_d = (beta_m12_F ** 3) * beta_32_F
C0_4 = {2: (Fraction(0), Fraction(0)), 3: (Fraction(0), Fraction(0)), 4: (Fraction(0), Fraction(0))}
R_ANY_ALL_4 = {
    2: max(M_gen_F, max_b2_d),
    3: max(b3_13_F, max_b3_d),
    4: max(b4_13_F, max_b4_d),
}
R_ANY_DOUB_4 = {2: max_b2_d, 3: max_b3_d, 4: max_b4_d}
print(f"  Tight Pillar 2 (-1,2)/(3,2) Doubling caps: b2<={float(max_b2_d):.5f}, b3<={float(max_b3_d):.5f}, b4<={float(max_b4_d):.5f}", flush=True)
print(f"  ANY_ALL caps (K=4): b2<={float(R_ANY_ALL_4[2]):.5f}, b3<={float(R_ANY_ALL_4[3]):.5f}, b4<={float(R_ANY_ALL_4[4]):.5f}", flush=True)

def cluster_cR_rR_K4(cl):
    czr, czi, Rz, cu2r, cu2i, Ru2 = cl
    u2m = min(max_b3_d, cplx_abs_upper(cu2r, cu2i) + Ru2)
    b4m = min(max_b4_d, u2m * rat_upper_sqrt(u2m) * beta_32_F)
    return {2: (czr, czi), 3: (cu2r, cu2i), 4: (Fraction(0), Fraction(0))}, {2: Rz, 3: Ru2, 4: b4m}

bank_uv32_chk = []
for e in d4["bank_uv32"]:
    cs = {int(k): (p2f(v[0]), p2f(v[1])) for k, v in e["coeffs"].items()}
    t0_ = cs.get(0, (Fraction(0), Fraction(0)))[0]
    t2_ = cs.get(2, (Fraction(0), Fraction(0)))[0]
    tm1r, tm1i = cs.get(-1, (Fraction(0), Fraction(0)))
    t1r, t1i = cs.get(1, (Fraction(0), Fraction(0)))
    bank_uv32_chk.append((t0_ + t2_, tm1r, tm1i, t1r, t1i, cplx_abs_upper(tm1r, tm1i) + cplx_abs_upper(t1r, t1i), gamma0_F * p2f(e["L1_ub"])))

r64_uv_F = rat_upper_sqrt(Fraction(2, 64 * 64), D=10000)
h64_F = Fraction(1, 64)
_kids64_cache = {}

def raw_uv_children_64(ri):
    if ri in _kids64_cache:
        return _kids64_cache[ri]
    conj = (ri >= n_raw_q1)
    base_i = ri - n_raw_q1 if conj else ri
    ux, uy, vx, vy = uv32_surv[base_i]
    kids = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            ux2 = ux + s1 * h64_F; uy2 = uy + s2 * h64_F
            dxu = max(Fraction(0), abs(ux2) - h64_F); dyu = max(Fraction(0), abs(uy2) - h64_F)
            r2u = dxu * dxu + dyu * dyu
            for s3 in (-1, 1):
                for s4 in (-1, 1):
                    vx2 = vx + s3 * h64_F; vy2 = vy + s4 * h64_F
                    dxv = max(Fraction(0), abs(vx2) - h64_F); dyv = max(Fraction(0), abs(vy2) - h64_F)
                    if r2u + dxv * dxv + dyv * dyv > P_lim_F:
                        kids.append(None)  # Parseval-dead!
                    else:
                        dead4d = False
                        for (c02, tm1r, tm1i, t1r, t1i, abs_sum, rhs_u) in bank_uv32_chk:
                            if c02 + (tm1r * ux2 - tm1i * uy2) + (t1r * vx2 - t1i * vy2) - abs_sum * r64_uv_F > rhs_u:
                                dead4d = True
                                break
                        if dead4d:
                            kids.append(None)  # 4D-doubling-dead by Pillar 3 bank_uv32!
                        else:
                            cl = box_z_u2_exact(ux2, uy2, vx2, vy2, r64_uv_F)
                            if conj:
                                cl = (cl[0], -cl[1], cl[2], cl[3], -cl[4], cl[5])
                            kids.append(cl)
    _kids64_cache[ri] = kids
    return kids

def solve_doub_raw_vs_nd(cx, cy, h, ri, pL):
    cR, rR = cluster_cR_rR_K4(raw_full_zu2[ri])
    cL5, rL5 = PROFILES[pL]
    cL = {k: cL5[k] for k in (2, 3, 4)}
    rL = {k: rL5[k] for k in (2, 3, 4)}
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=(h <= Fraction(1, 64)))
    if wid >= 0:
        return {"type": "rd_nd_leaf", "pL": pL, "wid": wid}
    if pL in CHILDREN and PROF_DEPTH[pL] < 2:
        return {"type": "rd_nd_split_L", "pL": pL,
                "subs": [solve_doub_raw_vs_nd(cx, cy, h, ri, ch) for ch in CHILDREN[pL]]}
    if h > Fraction(1, 128):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "tree": solve_doub_raw_vs_nd(bx, by, h2, ri, pL)})
        return {"type": "rd_nd_split_box", "pL": pL, "kids": kids}
    if pL in CHILDREN:
        return {"type": "rd_nd_split_L", "pL": pL,
                "subs": [solve_doub_raw_vs_nd(cx, cy, h, ri, ch) for ch in CHILDREN[pL]]}
    raise RuntimeError(f"FAILED raw doub ri={ri} vs ND {pL} at ({cx},{cy},h={h})")

def uv_box_to_cl(ux, uy, vx, vy, huv, conj):
    r_uv = r_by_h[huv]
    cl = box_z_u2_exact(ux, uy, vx, vy, r_uv)
    if conj:
        cl = (cl[0], -cl[1], cl[2], cl[3], -cl[4], cl[5])
    return cluster_cR_rR_K4(cl)

def uv_box_children(ux, uy, vx, vy, huv, conj):
    h2 = huv / 2
    r2 = r_by_h[h2]
    kids = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            ux2 = ux + s1 * h2; uy2 = uy + s2 * h2
            dxu = max(Fraction(0), abs(ux2) - h2); dyu = max(Fraction(0), abs(uy2) - h2)
            r2u = dxu * dxu + dyu * dyu
            for s3 in (-1, 1):
                for s4 in (-1, 1):
                    vx2 = vx + s3 * h2; vy2 = vy + s4 * h2
                    dxv = max(Fraction(0), abs(vx2) - h2); dyv = max(Fraction(0), abs(vy2) - h2)
                    if r2u + dxv * dxv + dyv * dyv > P_lim_F:
                        kids.append(None)
                    else:
                        dead4d = False
                        for (c02, tm1r, tm1i, t1r, t1i, abs_sum, rhs_u) in bank_uv32_chk:
                            if c02 + (tm1r * ux2 - tm1i * uy2) + (t1r * vx2 - t1i * vy2) - abs_sum * r2 > rhs_u:
                                dead4d = True
                                break
                        kids.append(None if dead4d else (ux2, uy2, vx2, vy2, h2, conj))
    return kids

def solve_uv_pair(cx, cy, h, boxR, boxL):
    cR_b, rR_b = uv_box_to_cl(*boxR)
    cL_b, rL_b = uv_box_to_cl(*boxL)
    huvR = boxR[4]; huvL = boxL[4]
    w = kill_or_solve(cx, cy, r_by_h[h], cR_b, rR_b, cL_b, rL_b, K=4, thorough=True, ultra=(huvR <= Fraction(1, 64) and huvL <= Fraction(1, 64)))
    if w >= 0:
        return w
    # 1. First split h_uv = 1/32 -> 1/64 (bank_uv32 kills ~12-15/16 children immediately!)
    if huvR >= huvL and huvR > Fraction(1, 64):
        kids = uv_box_children(*boxR)
        return {"s": "R", "k": [-1 if kb is None else solve_uv_pair(cx, cy, h, kb, boxL) for kb in kids]}
    if huvL > Fraction(1, 64):
        kids = uv_box_children(*boxL)
        return {"s": "L", "k": [-1 if kb is None else solve_uv_pair(cx, cy, h, boxR, kb) for kb in kids]}
    # 2. At h_uv = 1/64, split W (h_w = 1/128 -> 1/256, only 4 kids!) BEFORE h_uv -> 1/128!
    if h > Fraction(1, 256):
        h2 = h / 2
        return {"s": "W", "k": [solve_uv_pair(cx + sx * h2, cy + sy * h2, h2, boxR, boxL) for sx in (-1, 1) for sy in (-1, 1)]}
    # 3. Only at h_w <= 1/256, split h_uv = 1/64 -> 1/128 (bank_uv32 kills ~14/16!)
    if huvR >= huvL and huvR > Fraction(1, 128):
        kids = uv_box_children(*boxR)
        return {"s": "R", "k": [-1 if kb is None else solve_uv_pair(cx, cy, h, kb, boxL) for kb in kids]}
    if huvL > Fraction(1, 128):
        kids = uv_box_children(*boxL)
        return {"s": "L", "k": [-1 if kb is None else solve_uv_pair(cx, cy, h, boxR, kb) for kb in kids]}
    # 4. Last resort: split W to 1/512 then h_uv to 1/256!
    if h > Fraction(1, 512):
        h2 = h / 2
        return {"s": "W", "k": [solve_uv_pair(cx + sx * h2, cy + sy * h2, h2, boxR, boxL) for sx in (-1, 1) for sy in (-1, 1)]}
    if huvR >= huvL and huvR > Fraction(1, 256):
        kids = uv_box_children(*boxR)
        return {"s": "R", "k": [-1 if kb is None else solve_uv_pair(cx, cy, h, kb, boxL) for kb in kids]}
    if huvL > Fraction(1, 256):
        kids = uv_box_children(*boxL)
        return {"s": "L", "k": [-1 if kb is None else solve_uv_pair(cx, cy, h, boxR, kb) for kb in kids]}
    raise RuntimeError(f"FAILED uv_pair at ({cx},{cy},h={h}) boxR={boxR} boxL={boxL}")

def solve_doub_raw_vs_fineL(cx, cy, h, ri, fiL):
    cR, rR = cluster_cR_rR_K4(raw_full_zu2[ri])
    cL, rL = cluster_cR_rR_K4(fine_full[fiL])
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=(h <= Fraction(1, 128)))
    if wid >= 0:
        return {"type": "rd_fineL_leaf", "fiL": fiL, "wid": wid}
    if h > Fraction(1, 128):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "tree": solve_doub_raw_vs_fineL(bx, by, h2, ri, fiL)})
        return {"type": "rd_fineL_split_box", "fiL": fiL, "kids": kids}
    conjR = (ri >= n_raw_q1); bR = uv32_surv[ri - n_raw_q1 if conjR else ri]
    boxR0 = (bR[0], bR[1], bR[2], bR[3], Fraction(1, 32), conjR)
    raws = []
    for riL in fine_to_raw[fiL]:
        cLr, rLr = cluster_cR_rR_K4(raw_full_zu2[riL])
        w2 = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cLr, rLr, K=4, thorough=True, ultra=False)
        if w2 >= 0:
            raws.append({"riL": riL, "wid": w2})
        else:
            conjL = (riL >= n_raw_q1); bL = uv32_surv[riL - n_raw_q1 if conjL else riL]
            boxL0 = (bL[0], bL[1], bL[2], bL[3], Fraction(1, 32), conjL)
            # Recursive 4D + W refinement (bank_uv32 kills phantom children instantly!)
            tree = solve_uv_pair(cx, cy, h, boxR0, boxL0)
            if isinstance(tree, int):
                raws.append({"riL": riL, "wid": tree})
            else:
                raws.append({"riL": riL, "wid": -3, "tree": tree})
    return {"type": "rd_fineL_to_rawL", "fiL": fiL, "raws": raws}

def solve_doub_raw_vs_coarseL(cx, cy, h, ri, ciL):
    cR, rR = cluster_cR_rR_K4(raw_full_zu2[ri])
    cL, rL = cluster_cR_rR_K4(coarse_full[ciL])
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=False)
    if wid >= 0:
        return {"type": "rd_coarseL_leaf", "ciL": ciL, "wid": wid}
    return {"type": "rd_coarseL_to_fineL", "ciL": ciL,
            "fines": [solve_doub_raw_vs_fineL(cx, cy, h, ri, fiL) for fiL in coarse_to_fine[ciL]]}

def solve_doub_raw(cx, cy, h, ri):
    cR, rR = cluster_cR_rR_K4(raw_full_zu2[ri])
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, C0_4, R_ANY_ALL_4, K=4, thorough=(h <= Fraction(1, 64)))
    if wid >= 0:
        return {"type": "raw_leaf", "ri": ri, "wid": wid}
    # Split Left into (ANY_ND) U (all 298 coarse_full doubling clusters) at current h (usually h=1/64)!
    nd_cert = solve_doub_raw_vs_nd(cx, cy, h, ri, "ANY_ND")
    doub_L_certs = [None] * len(coarse_full)
    rem = []
    for ciL in range(len(coarse_full)):
        cL, rL = cluster_cR_rR_K4(coarse_full[ciL])
        w = try_bank_2j(cx, cy, r_by_h[h], cR, rR, cL, rL, max_K=4)
        if w >= 0:
            doub_L_certs[ciL] = {"type": "rd_coarseL_leaf", "ciL": ciL, "wid": w}
        else:
            rem.append(ciL)
    for ciL in rem:
        doub_L_certs[ciL] = solve_doub_raw_vs_coarseL(cx, cy, h, ri, ciL)
    return {"type": "raw_split_left", "ri": ri, "nd": nd_cert, "doub_L": doub_L_certs}

def solve_doub_fine_vs_nd(cx, cy, h, fi, pL):
    cR, rR = cluster_cR_rR_K4(fine_full[fi])
    cL5, rL5 = PROFILES[pL]
    cL = {k: cL5[k] for k in (2, 3, 4)}
    rL = {k: rL5[k] for k in (2, 3, 4)}
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=False)
    if wid >= 0:
        return {"type": "fd_nd_leaf", "pL": pL, "wid": wid}
    if pL in CHILDREN and PROF_DEPTH[pL] < 2:
        return {"type": "fd_nd_split_L", "pL": pL,
                "subs": [solve_doub_fine_vs_nd(cx, cy, h, fi, ch) for ch in CHILDREN[pL]]}
    return {"type": "fd_nd_to_raw", "pL": pL,
            "raws": [{"ri": ri, "tree": solve_doub_raw_vs_nd(cx, cy, h, ri, pL)} for ri in fine_to_raw[fi]]}

def solve_doub_fine_vs_fineL(cx, cy, h, fi, fiL):
    cR, rR = cluster_cR_rR_K4(fine_full[fi])
    cL, rL = cluster_cR_rR_K4(fine_full[fiL])
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=False)
    if wid >= 0:
        return {"type": "fd_fineL_leaf", "fiL": fiL, "wid": wid}
    return {"type": "fd_fineL_to_rawR", "fiL": fiL,
            "raws": [{"ri": ri, "tree": solve_doub_raw_vs_fineL(cx, cy, h, ri, fiL)} for ri in fine_to_raw[fi]]}

def solve_doub_fine_vs_coarseL(cx, cy, h, fi, ciL):
    cR, rR = cluster_cR_rR_K4(fine_full[fi])
    cL, rL = cluster_cR_rR_K4(coarse_full[ciL])
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=False)
    if wid >= 0:
        return {"type": "fd_coarseL_leaf", "ciL": ciL, "wid": wid}
    # Expand ciL -> ~3 fineL FIRST (4x fewer branches than fi -> ~12 rawR)!
    return {"type": "fd_coarseL_to_fineL", "ciL": ciL,
            "fines": [solve_doub_fine_vs_fineL(cx, cy, h, fi, fiL) for fiL in coarse_to_fine[ciL]]}

def solve_doub_fine(cx, cy, h, fi):
    cR, rR = cluster_cR_rR_K4(fine_full[fi])
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, C0_4, R_ANY_ALL_4, K=4, thorough=False)
    if wid >= 0:
        return {"type": "fine_leaf", "fi": fi, "wid": wid}
    # If h == 1/32, subdivide box to h=1/64 before splitting Left!
    if h == Fraction(1, 32):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "tree": solve_doub_fine(bx, by, h2, fi)})
        return {"type": "fine_split_box", "fi": fi, "kids": kids}
    # At h <= 1/64: split Left into (ANY_ND) U (298 coarse_full) AT THE FINE LEVEL (50x faster than raw x 298)!
    nd_cert = solve_doub_fine_vs_nd(cx, cy, h, fi, "ANY_ND")
    doub_L_certs = [None] * len(coarse_full)
    rem = []
    for ciL in range(len(coarse_full)):
        cL, rL = cluster_cR_rR_K4(coarse_full[ciL])
        w = try_bank_2j(cx, cy, r_by_h[h], cR, rR, cL, rL, max_K=4)
        if w >= 0:
            doub_L_certs[ciL] = {"type": "fd_coarseL_leaf", "ciL": ciL, "wid": w}
        else:
            rem.append(ciL)
    for ciL in rem:
        doub_L_certs[ciL] = solve_doub_fine_vs_coarseL(cx, cy, h, fi, ciL)
    return {"type": "fine_split_left", "fi": fi, "nd": nd_cert, "doub_L": doub_L_certs}

coarse_cl_cache = [cluster_cR_rR_K4(cl) for cl in coarse_full]
fine_cl_cache   = [cluster_cR_rR_K4(cl) for cl in fine_full]
raw_cl_cache    = [cluster_cR_rR_K4(cl) for cl in raw_full_zu2]

cND4 = {k: PROFILES["ANY_ND"][0][k] for k in (2, 3, 4)}
rND4 = {k: PROFILES["ANY_ND"][1][k] for k in (2, 3, 4)}

def solve_4a_coarse(cx, cy, h, ci, pL):
    cR, rR = coarse_cl_cache[ci]
    cL5, rL5 = PROFILES[pL]
    cL = {k: cL5[k] for k in (2, 3, 4)}
    rL = {k: rL5[k] for k in (2, 3, 4)}
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=True)
    if wid >= 0:
        return {"type": "c4a_leaf", "ci": ci, "pL": pL, "wid": wid}
    if pL in CHILDREN and PROF_DEPTH[pL] < 1:
        return {"type": "c4a_split_L", "ci": ci, "pL": pL,
                "subs": [solve_4a_coarse(cx, cy, h, ci, ch) for ch in CHILDREN[pL]]}
    return {"type": "c4a_to_fine", "ci": ci, "pL": pL,
            "fines": [solve_doub_fine_vs_nd(cx, cy, h, fi, pL) for fi in coarse_to_fine[ci]]}

def solve_4a_box(cx, cy, h):
    wid = kill_or_solve(cx, cy, r_by_h[h], C0_4, R_ANY_DOUB_4, cND4, rND4, K=4, thorough=True)
    if wid >= 0:
        return {"type": "nd_doub_leaf", "wid": wid}
    if h == Fraction(1, 32):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kres = try_kill_box_mid3(bx, by, h2)
                if kres is not None:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": kres[0], "mid3_id": kres[1]})
                else:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": "sub", "tree": solve_4a_box(bx, by, h2)})
        return {"type": "nd_doub_split_box", "kids": kids}
    entries = []
    for ci in range(len(coarse_full)):
        entries.append(solve_4a_coarse(cx, cy, h, ci, "ANY_ND"))
    return {"type": "nd_doub_coarse_all", "entries": entries}

def solve_4b_ff(cx, cy, h, fiR, fiL):
    cR, rR = fine_cl_cache[fiR]
    cL, rL = fine_cl_cache[fiL]
    wid = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=True)
    if wid >= 0:
        return {"type": "dd_ff_leaf", "fiR": fiR, "fiL": fiL, "wid": wid}
    if h > Fraction(1, 128):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "tree": solve_4b_ff(bx, by, h2, fiR, fiL)})
        return {"type": "dd_ff_split_box", "fiR": fiR, "fiL": fiL, "kids": kids}
    return {"type": "dd_ff_to_raw", "fiR": fiR, "fiL": fiL,
            "raws": [{"ri": ri, "tree": solve_doub_raw_vs_fineL(cx, cy, h, ri, fiL)} for ri in fine_to_raw[fiR]]}

def solve_4b_box(cx, cy, h):
    wid = kill_or_solve(cx, cy, r_by_h[h], C0_4, R_ANY_DOUB_4, C0_4, R_ANY_DOUB_4, K=4, thorough=True)
    if wid >= 0:
        return {"type": "dd_all_leaf", "wid": wid}
    if h == Fraction(1, 32) and cx > Fraction(-1, 2) and cx < Fraction(-1, 8) and cy < Fraction(3, 16):
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kres = try_kill_box_mid3(bx, by, h2)
                if kres is not None:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": kres[0], "mid3_id": kres[1]})
                else:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": "sub", "tree": solve_4b_box(bx, by, h2)})
        return {"type": "dd_split_box", "kids": kids}
    # Symmetric Elimination Lemma (thorough=True so (64,24) closes feasible clusters immediately!)
    killed_coarse = []
    rem_c = []
    for ci in range(len(coarse_full)):
        cR, rR = coarse_cl_cache[ci]
        w = try_bank_2j(cx, cy, r_by_h[h], cR, rR, C0_4, R_ANY_DOUB_4, max_K=4)
        if w >= 0:
            killed_coarse.append([ci, w])
        else:
            rem_c.append(ci)
    surv_coarse = []
    for ci in rem_c:
        cR, rR = coarse_cl_cache[ci]
        w = kill_or_solve(cx, cy, r_by_h[h], cR, rR, C0_4, R_ANY_DOUB_4, K=4, thorough=True)
        if w >= 0:
            killed_coarse.append([ci, w])
        else:
            surv_coarse.append(ci)
    cand_fine = sorted({fi for ci in surv_coarse for fi in coarse_to_fine[ci]})
    killed_fine = []
    rem_f = []
    for fi in cand_fine:
        cR, rR = fine_cl_cache[fi]
        w = try_bank_2j(cx, cy, r_by_h[h], cR, rR, C0_4, R_ANY_DOUB_4, max_K=4)
        if w >= 0:
            killed_fine.append([fi, w])
        else:
            rem_f.append(fi)
    surv_fine = []
    for fi in rem_f:
        cR, rR = fine_cl_cache[fi]
        w = kill_or_solve(cx, cy, r_by_h[h], cR, rR, C0_4, R_ANY_DOUB_4, K=4, thorough=True)
        if w >= 0:
            killed_fine.append([fi, w])
        else:
            surv_fine.append(fi)
    # Adaptive split ONLY at h=1/64 -> h=1/128 (never 4x-blowup at h=1/128)!
    if h == Fraction(1, 64) and len(surv_fine) > 12:
        h2 = h / 2
        kids = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * h2, cy + sy * h2
                kres = try_kill_box_mid3(bx, by, h2)
                if kres is not None:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": kres[0], "mid3_id": kres[1]})
                else:
                    kids.append({"cx": f2p(bx), "cy": f2p(by), "h": f2p(h2), "kind": "sub", "tree": solve_4b_box(bx, by, h2)})
        return {"type": "dd_split_box", "kids": kids}
    # Coarse-first symmetric elimination: test surv_coarse x surv_coarse (ciR <= ciL) FIRST!
    kf_set = {fi for (fi, _) in killed_fine}
    cc_pairs = []
    n_cc_leaf = 0
    n_ff_exp = 0
    for a in range(len(surv_coarse)):
        ciR = surv_coarse[a]
        cR, rR = coarse_cl_cache[ciR]
        fRs = [fi for fi in coarse_to_fine[ciR] if fi not in kf_set]
        for b in range(a, len(surv_coarse)):
            ciL = surv_coarse[b]
            cL, rL = coarse_cl_cache[ciL]
            w = kill_or_solve(cx, cy, r_by_h[h], cR, rR, cL, rL, K=4, thorough=False)
            if w >= 0:
                cc_pairs.append({"type": "dd_cc_leaf", "ciR": ciR, "ciL": ciL, "wid": w})
                n_cc_leaf += 1
            else:
                fLs = [fi for fi in coarse_to_fine[ciL] if fi not in kf_set]
                sub_ff = []
                for fiR in fRs:
                    for fiL in fLs:
                        if ciR < ciL or fiR <= fiL:
                            sub_ff.append(solve_4b_ff(cx, cy, h, fiR, fiL))
                            n_ff_exp += 1
                cc_pairs.append({"type": "dd_cc_to_ff", "ciR": ciR, "ciL": ciL, "pairs": sub_ff})
    if len(surv_coarse) > 0:
        print(f"    4b ({float(cx):+.4f},{float(cy):+.4f},h={h}): surv_c={len(surv_coarse)} (cc_leaf={n_cc_leaf}/{len(cc_pairs)}, ff_exp={n_ff_exp}, bank={len(bank_2j)}, {time.time()-t0:.1f}s)", flush=True)
    return {"type": "dd_sym_elim_c", "killed_coarse": killed_coarse, "killed_fine": killed_fine, "cc_pairs": cc_pairs}



# === FAST ASSEMBLER FROM SEALED /tmp/p4_3j_box_*.pkl AND /tmp/p4_4j_box_*.pkl ===
import os as _os2
import sys as _sys
_sys.path.insert(0, "scripts")

def _count_4j_leaves(node):
    t = node["t"] if "t" in node else node["type"]
    if t == "leaf": return 1
    if t == "dead": return 0
    if t in ("dd_4jump_tree", "sym4"): return sum(_count_4j_leaves(s[2]) for s in node["subs"])
    return sum(_count_4j_leaves(k) for k in node["k"])

def _count_3j_leaves(node):
    t = node["t"] if "t" in node else node["type"]
    if t == "leaf": return 1
    if t == "dead": return 0
    if t == "spL": return sum(_count_3j_leaves(s) for s in node["subs"])
    return sum(_count_3j_leaves(k) for k in node["k"])

def _remap_4j_tree(node, id_map):
    t = node["t"] if "t" in node else node["type"]
    if t == "leaf": return {"t": "leaf", "w": id_map[node["w"]]}
    if t == "dead": return {"t": "dead"}
    if t in ("dd_4jump_tree", "sym4"):
        key = "type" if "type" in node else "t"
        return {key: t, "subs": [[s[0], s[1], _remap_4j_tree(s[2], id_map)] for s in node["subs"]]}
    return {"t": t, "k": [_remap_4j_tree(k, id_map) for k in node["k"]]}

def _remap_3j_tree(node, id_map):
    t = node["t"] if "t" in node else node["type"]
    if t == "leaf": return {"t": "leaf", "w": id_map[node["w"]]}
    if t == "dead": return {"t": "dead"}
    if t == "spL": return {"t": "spL", "pL": node["pL"], "subs": [_remap_3j_tree(s, id_map) for s in node["subs"]]}
    key = "type" if "type" in node else "t"
    return {key: t, "k": [_remap_3j_tree(k, id_map) for k in node["k"]]}

def _canon_key(e):
    return tuple(tuple(sorted((j, kr, ki) for j, (kr, ki) in d.items() if kr != 0 or ki != 0)) for d in e["ts_F"])

if __name__ == "__main__":
    with open("/tmp/p4_step4_v3.pkl", "rb") as _f:
        _c4 = pickle.load(_f)
    doub_box_certs = list(_c4["doub_box_certs"])
    bank_2j[:] = _c4["bank_2j"]
    _BANK_CACHE["n"] = 0
    print(f"Loaded Step 4 prefix: {len(doub_box_certs)}/{len(alive_32)} boxes (bank_2j={len(bank_2j)})", flush=True)

    bank_3j_global = []; k3_to_gid = {}; tot_3j_leaves = 0
    bank_4j_global = []; k4_to_gid = {}; tot_4j_leaves = 0
    cL5_nd, rL5_nd = PROFILES["ANY_ND"]
    cR5_d = dict(C0_4); cR5_d[5] = (Fraction(0), Fraction(0))
    rR5_d = dict(R_ANY_DOUB_4); rR5_d[5] = (beta_m12_F ** 4) * beta_F

    for idx in range(len(doub_box_certs), len(alive_32)):
        cx, cy, h = alive_32[idx]
        wid = kill_or_solve(cx, cy, r_by_h[h], C0_4, R_ANY_DOUB_4, C0_4, R_ANY_ALL_4, K=4, thorough=True)
        if wid >= 0:
            doub_box_certs.append({"cx": f2p(cx), "cy": f2p(cy), "h": f2p(h), "tree": {"type": "all_doub_leaf", "wid": wid}})
            continue
        # Branch 4A: 1-leaf or sealed 3-Jump checkpoint!
        w_nd = try_bank_2j(cx, cy, r_by_h[h], cR5_d, rR5_d, cL5_nd, rL5_nd, max_K=5)
        if w_nd >= 0:
            nd_doub = {"type": "nd_doub_leaf", "wid": w_nd}
        else:
            p3j = f"/tmp/p4_3j_box_{idx}.pkl"
            assert _os2.path.exists(p3j), f"Missing 3-jump checkpoint {p3j}!"
            with open(p3j, "rb") as _f: d3 = pickle.load(_f)
            imap3 = {}
            for lid, e in enumerate(d3["used_bank"]):
                k = _canon_key(e)
                if k not in k3_to_gid:
                    k3_to_gid[k] = len(bank_3j_global); bank_3j_global.append(e)
                imap3[lid] = k3_to_gid[k]
            nd_doub = _remap_3j_tree(d3["tree"], imap3)
            tot_3j_leaves += _count_3j_leaves(nd_doub)
        # Branch 4B: 1-leaf or sealed 4-Jump checkpoint!
        wid_4b = kill_or_solve(cx, cy, r_by_h[h], C0_4, R_ANY_DOUB_4, C0_4, R_ANY_DOUB_4, K=4, thorough=True)
        if wid_4b >= 0:
            doub_doub = {"type": "dd_all_leaf", "wid": wid_4b}
        else:
            p4j = f"/tmp/p4_4j_box_{idx}.pkl"
            assert _os2.path.exists(p4j), f"Missing 4-jump checkpoint {p4j}!"
            with open(p4j, "rb") as _f: d4 = pickle.load(_f)
            imap4 = {}
            for lid, e in enumerate(d4["used_bank"]):
                k = _canon_key(e)
                if k not in k4_to_gid:
                    k4_to_gid[k] = len(bank_4j_global); bank_4j_global.append(e)
                imap4[lid] = k4_to_gid[k]
            doub_doub = _remap_4j_tree(d4["tree"], imap4)
            tot_4j_leaves += _count_4j_leaves(doub_doub)
        doub_box_certs.append({
            "cx": f2p(cx), "cy": f2p(cy), "h": f2p(h),
            "tree": {"type": "split_4ab", "nd_doub": nd_doub, "doub_doub": doub_doub},
        })

    assert len(doub_box_certs) == len(alive_32)
    print(f"Assembled all {len(doub_box_certs)} boxes: bank_2j={len(bank_2j)}, bank_3j={len(bank_3j_global)} ({tot_3j_leaves} leaves), bank_4j={len(bank_4j_global)} ({tot_4j_leaves} leaves)!", flush=True)
    cert_out = {
        "beta0": [121, 200],
        "gamma0": [200, 121],
        "M_trig_mid3": M_96,
        "M_trig_2j": M_192,
        "D_trig": D_TRIG,
        "w_den_mid3": 256,
        "w_den_2j": 2048,
        "params": {
            "uG": f2p(uG), "z_23": f2p(z_23_F), "b3_23_hi": f2p(b3_23_hi_F), "z_13": f2p(z_13_F),
            "u_t1": f2p(u_t1), "u_t2a": f2p(u_t2a), "u_t2": f2p(u_t2), "u_t3": f2p(u_t3),
            "u_lo0": f2p(u_lo0), "u_lo1": f2p(u_lo1), "u_lo2": f2p(u_lo2),
            "b3_TloA0": f2p(b3_TloA0_F), "b3_TloA1": f2p(b3_TloA1_F),
            "b3_Th1": f2p(b3_Th1_F), "b3_Th2a": f2p(b3_Th2a_F), "b3_Th2b": f2p(b3_Th2b_F), "b3_Th3": f2p(b3_Th3_F),
            "R_ANY_ALL_4": {str(k): f2p(v) for k, v in R_ANY_ALL_4.items()},
            "R_ANY_DOUB_4": {str(k): f2p(v) for k, v in R_ANY_DOUB_4.items()},
        },
        "mid3_bank": [
            {"ux": f2p(m["ux"]), "uy": f2p(m["uy"]), "c": f2p(m["c"]), "ws_num": [int(w * 256) for w in m["ws"]], "U": f2p(m["U"])}
            for m in mid3_bank
        ],
        "quad_dead": [
            {"cx": f2p(cx), "cy": f2p(cy), "h": f2p(h), "kind": kind, "mid3_id": mid}
            for (cx, cy, h, kind, mid) in quad_dead
        ],
        "profiles": {
            name: {
                "c": {str(k): [f2p(v[0]), f2p(v[1])] for k, v in c_d.items()},
                "r": {str(k): f2p(v) for k, v in r_d.items()},
                "children": CHILDREN.get(name, []),
            }
            for name, (c_d, r_d) in PROFILES.items()
        },
        "bank_2j": [
            {"K": e["K"], "T1": serialize_poly(e["t1_F"], e["ws1"], e["U1_F"], w_den=2048), "T2": serialize_poly(e["t2_F"], e["ws2"], e["U2_F"], w_den=2048)}
            for e in bank_2j
        ],
        "bank_3j": [
            {f"T{r}": serialize_poly(e["ts_F"][r], e["ws_list"][r], e["Us_F"][r], w_den=2048) for r in range(3)}
            for e in bank_3j_global
        ],
        "bank_4j": [
            {f"T{r}": serialize_poly(e["ts_F"][r], e["ws_list"][r], e["Us_F"][r], w_den=2048) for r in range(4)}
            for e in bank_4j_global
        ],
        "nd_box_certs": nd_box_certs,
        "doub_box_certs": doub_box_certs,
    }
    tmp_out = "cert/pillar4_L2.json.tmp"
    with open(tmp_out, "w") as f:
        json.dump(cert_out, f, separators=(",", ":"))
    _os2.replace(tmp_out, "cert/pillar4_L2.json")
    sz_mb = _os2.path.getsize("cert/pillar4_L2.json") / (1024 * 1024)
    print(f"SEALED cert/pillar4_L2.json ({sz_mb:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)
