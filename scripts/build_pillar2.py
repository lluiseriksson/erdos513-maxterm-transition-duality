import json, math, time
from fractions import Fraction
from math import gcd
import numpy as np
from scipy.optimize import linprog
from exact_q_core import (
    build_trig_tables_int, exact_L1_upper_bound_fast, bernstein_on_interval,
    D_TRIG
)

t0 = time.time()
gamma0_F = Fraction(200, 121)  # beta0 = 121/200 = 0.605
gamma0 = 200.0 / 121.0

def frac_to_pair(f): return [f.numerator, f.denominator]

def mpoly_mul(p, q):
    res = {}
    for k1, c1 in p.items():
        for k2, c2 in q.items():
            k = tuple(a + b for a, b in zip(k1, k2))
            res[k] = res.get(k, Fraction(0)) + c1 * c2
    return {k: v for k, v in res.items() if v != 0}

def mpoly_conj(p):
    return {tuple(-a for a in k): c for k, c in p.items()}

def exact_T2_phase_moments(T_poly, d, r_inv=0):
    T2 = mpoly_mul(T_poly, mpoly_conj(T_poly))
    zero_key = (0,) * len(next(iter(T_poly.keys())))
    moms = [{0: Fraction(1)}]
    cur = {zero_key: Fraction(1)}
    for k in range(1, d + 1):
        cur = mpoly_mul(cur, T2)
        d_m = {}
        for key, val in cur.items():
            if key[0] == 0 and key[1] == 0:
                if r_inv == 0:
                    assert all(x == 0 for x in key[2:])
                    d_m[0] = d_m.get(0, Fraction(0)) + val
                else:
                    a1, a2 = key[2], key[3]
                    assert a1 == r_inv * a2
                    if a2 == 0: d_m[0] = d_m.get(0, Fraction(0)) + val
                    elif a2 > 0: d_m[a2] = d_m.get(a2, Fraction(0)) + 2 * val
        moms.append({m: v for m, v in d_m.items() if v != 0})
    return moms

def eval_cos_poly_at(d_m, psi):
    return sum(float(v) * math.cos(m * psi) for m, v in d_m.items())

def chebyshev_T(m):
    if m == 0: return [Fraction(1)]
    if m == 1: return [Fraction(0), Fraction(1)]
    t0_, t1_ = [Fraction(1)], [Fraction(0), Fraction(1)]
    for _ in range(2, m + 1):
        t2 = [Fraction(0)] * (len(t1_) + 1)
        for i, c in enumerate(t1_): t2[i + 1] += 2 * c
        for i, c in enumerate(t0_): t2[i] -= c
        t0_, t1_ = t1_, t2
    return t1_

def exact_upper_bound_cos_poly(d_m, n_sub=16):
    max_m = max(d_m.keys(), default=0)
    poly_x = [Fraction(0)] * (max_m + 1)
    for m, v in d_m.items():
        for i, c in enumerate(chebyshev_T(m)):
            poly_x[i] += v * c
    ub = None
    for i in range(n_sub):
        a = Fraction(-1) + Fraction(2 * i, n_sub)
        b = Fraction(-1) + Fraction(2 * (i + 1), n_sub)
        mb = max(bernstein_on_interval(poly_x, a, b))
        if ub is None or mb > ub: ub = mb
    return ub

def check_piecewise_bernstein_Q_norm(qt_coeffs, S_max_F, n_sub=32):
    d = len(qt_coeffs) - 1
    poly_p = [Fraction(0)] * (2*d + 1)
    for r, qr in enumerate(qt_coeffs): poly_p[2*r] += qr
    poly_p[1] -= S_max_F
    min_b = None
    for i in range(n_sub):
        mb = min(bernstein_on_interval(poly_p, Fraction(i, n_sub), Fraction(i + 1, n_sub)))
        if min_b is None or mb < min_b: min_b = mb
    return min_b

def fit_certified_Q_uniform_psi(phase_moms_F, S_max_F, d, n_sub=32, den=100000):
    S2 = S_max_F * S_max_F
    mn_phase = [{m: v / (S2 ** r) for m, v in phase_moms_F[r].items()} for r in range(d + 1)]
    S_max = float(S_max_F)
    us = np.linspace(0.0, 1.0, 700); zs = us * us
    psis = np.linspace(0.0, np.pi, 32)
    A1 = np.hstack([-np.column_stack([zs**r for r in range(d + 1)]), np.zeros((len(us), 1))])
    b1 = -S_max * us - 2e-4
    A2 = np.array([[eval_cos_poly_at(mn_phase[r], psi) for r in range(d + 1)] + [-1.0] for psi in psis])
    b2 = np.zeros(len(psis))
    res = linprog(np.array([0.0]*(d+1)+[1.0]), A_ub=np.vstack([A1, A2]), b_ub=np.concatenate([b1, b2]), bounds=(None, None), method='highs')
    assert res.success
    qtF = [Fraction(round(val * den), den) for val in res.x[:d + 1]]
    min_b = check_piecewise_bernstein_Q_norm(qtF, S_max_F, n_sub=n_sub)
    if min_b < 0:
        shift = (-min_b) + Fraction(1, den)
        s_num = (shift.numerator * den + shift.denominator - 1) // shift.denominator
        qtF[0] += Fraction(s_num, den)
        min_b = check_piecewise_bernstein_Q_norm(qtF, S_max_F, n_sub=n_sub)
    assert min_b >= 0
    d_m_tot = {}
    for r in range(d + 1):
        for m, v in mn_phase[r].items():
            d_m_tot[m] = d_m_tot.get(m, Fraction(0)) + qtF[r] * v
    L1_ub = exact_upper_bound_cos_poly(d_m_tot, n_sub=16)
    return qtF, L1_ub, min_b

def build_Q_laurent_expansion(T_poly, qtF, S_max_F):
    d = len(qtF) - 1
    S2 = S_max_F * S_max_F
    T2 = mpoly_mul(T_poly, mpoly_conj(T_poly))
    T2_norm = {k: v / S2 for k, v in T2.items()}
    zero_key = (0,) * len(next(iter(T_poly.keys())))
    cur = {zero_key: Fraction(1)}
    Q_exp = {zero_key: qtF[0]}
    for r in range(1, d + 1):
        cur = mpoly_mul(cur, T2_norm)
        qr = qtF[r]
        for k, v in cur.items():
            Q_exp[k] = Q_exp.get(k, Fraction(0)) + qr * v
    return {k: v for k, v in Q_exp.items() if v != 0}

def resonant_delta_Q(Q_exp, p, q):
    by_phase = {}
    for k, v in Q_exp.items():
        mq, mp = k[0], k[1]
        if mq != 0 and mq * q + mp * p == 0:
            ph = k[2:]
            by_phase[ph] = by_phase.get(ph, Fraction(0)) + v
    return sum(abs(v) for v in by_phase.values())

print('=== 1. UNIFORM-IN-PSI EXACT ALGEBRAIC Q_4 (2A) & Q_5 (2B/2C/2D) ===', flush=True)
aA = Fraction(8, 5); SA = 2*aA + 1
TA = {(0,0,0): aA, (-1,0,0): aA, (0,-1,1): Fraction(1)}
qtA, L1A, _ = fit_certified_Q_uniform_psi(exact_T2_phase_moments(TA, 4, 0), SA, d=4, n_sub=24)
QA_exp = build_Q_laurent_expansion(TA, qtA, SA)
beta_Q4_F = gamma0_F * L1A - 2*aA
print(f'  (2A) Q_4 univ beta_max <= {float(beta_Q4_F):.6f}', flush=True)

aB = Fraction(5, 2); SB = 2*aB + 2
TB = {(0,0,0,0): aB, (-1,0,0,0): aB, (0,1,1,0): Fraction(1), (0,-1,0,1): Fraction(1)}
qtB, L1B, _ = fit_certified_Q_uniform_psi(exact_T2_phase_moments(TB, 5, 1), SB, d=5, n_sub=32)
QB_exp = build_Q_laurent_expansion(TB, qtB, SB)
Suv_Q5_F = gamma0_F * L1B - 2*aB
print(f'  (2B) Q_5 univ S_uv     <= {float(Suv_Q5_F):.6f} -> M_non2 <= {float((Suv_Q5_F/2)**2):.6f}', flush=True)

aC = Fraction(5, 2); SC = 2*aC + 2
TC = {(0,0,0,0): aC, (-1,0,0,0): aC, (0,1,1,0): Fraction(1), (0,-2,0,1): Fraction(1)}
qtC, L1C, _ = fit_certified_Q_uniform_psi(exact_T2_phase_moments(TC, 5, 2), SC, d=5, n_sub=32)
QC_exp = build_Q_laurent_expansion(TC, qtC, SC)
Suy_Q5_F = gamma0_F * L1C - 2*aC
print(f'  (2C) Q_5 univ S_uy     <= {float(Suy_Q5_F):.6f} -> b3 <= {float(Fraction(4,27)*Suy_Q5_F**3):.6f}', flush=True)

aD = Fraction(5, 2); SD = 2*aD + 2
TD = {(0,0,0,0): aD, (-1,0,0,0): aD, (0,1,1,0): Fraction(1), (0,-3,0,1): Fraction(1)}
qtD, L1D, _ = fit_certified_Q_uniform_psi(exact_T2_phase_moments(TD, 5, 3), SD, d=5, n_sub=32)
QD_exp = build_Q_laurent_expansion(TD, qtD, SD)
Suw_Q5_F = gamma0_F * L1D - 2*aD
print(f'  (2D) Q_5 univ S_uw     <= {float(Suw_Q5_F):.6f} -> b4 <= {float(Fraction(27,256)*Suw_Q5_F**4):.6f} ({time.time()-t0:.1f}s)', flush=True)

print('\n=== 2. ALGEBRAIC Q + DELTA_RES CHECK FOR ALL RESONANT PAIRS ===', flush=True)
# Note exact non-resonance degree limits:
#   (2A) d=4: |s|+q <= 8
#   (2B) d=5: p+q <= 10
#   (2C) d=5: 2p+q <= 20
#   (2D) d=5: 3p+q <= 30
pairs_2A = [(s, q) for q in range(2, 8) for s in range(-(q-1), 8-q+1) if s != 0 and s != q and (s, q) != (1, 2) and gcd(abs(s), q) == 1 and abs(s) + q <= 8]
hard_2A = []; alg_2A = []; max_2A_alg = beta_Q4_F
for (s, q) in pairs_2A:
    val = gamma0_F * (L1A + resonant_delta_Q(QA_exp, s, q)) - 2*aA
    if val > Fraction(57, 100): hard_2A.append((s, q))
    else: alg_2A.append((s, q)); max_2A_alg = max(max_2A_alg, val)

pairs_2B = [(p, q) for q in range(3, 10) for p in range(1, q) if gcd(p, q) == 1 and q != 2*p and q != 3*p and p + q <= 10]
hard_2B = []; alg_2B = []; max_2B_alg = Suv_Q5_F
for (p, q) in pairs_2B:
    val = gamma0_F * (L1B + resonant_delta_Q(QB_exp, p, q)) - 2*aB
    if val > Fraction(772, 1000): hard_2B.append((p, q))
    else: alg_2B.append((p, q)); max_2B_alg = max(max_2B_alg, val)

pairs_2C = [(p, q) for q in range(3, 19) for p in range(1, q) if gcd(p, q) == 1 and q != 2*p and q != 3*p and 2*p + q <= 20]
hard_2C = []; alg_2C = []; max_2C_alg = Suy_Q5_F
for (p, q) in pairs_2C:
    val = gamma0_F * (L1C + resonant_delta_Q(QC_exp, p, q)) - 2*aC
    if val > Fraction(778, 1000): hard_2C.append((p, q))
    else: alg_2C.append((p, q)); max_2C_alg = max(max_2C_alg, val)

pairs_2D = [(p, q) for q in range(3, 28) for p in range(1, q) if gcd(p, q) == 1 and q != 2*p and q != 3*p and 3*p + q <= 30]
hard_2D = []; alg_2D = []; max_2D_alg = Suw_Q5_F
for (p, q) in pairs_2D:
    val = gamma0_F * (L1D + resonant_delta_Q(QD_exp, p, q)) - 2*aD
    if val > Fraction(785, 1000): hard_2D.append((p, q))
    else: alg_2D.append((p, q)); max_2D_alg = max(max_2D_alg, val)

print(f'  (2A) {len(pairs_2A)} pairs: alg={len(alg_2A)} (<={float(max_2A_alg):.5f}), hard={hard_2A}', flush=True)
print(f'  (2B) {len(pairs_2B)} pairs: alg={len(alg_2B)} (<={float(max_2B_alg):.5f}), hard={hard_2B}', flush=True)
print(f'  (2C) {len(pairs_2C)} pairs: alg={len(alg_2C)} (<={float(max_2C_alg):.5f}), hard={hard_2C}', flush=True)
print(f'  (2D) {len(pairs_2D)} pairs: alg={len(alg_2D)} (<={float(max_2D_alg):.5f}), hard={hard_2D}', flush=True)

# 3. Exact Pythagorean circles & tight optimal AM-GM L1
def make_pythagorean_circle(min_cos):
    pts = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))]
    for m in range(2, 16):
        for n in range(1, m):
            if gcd(m, n) == 1 and (m - n) % 2 == 1:
                a = m*m - n*n; b = 2*m*n; c = m*m + n*n
                if c <= 200:
                    pts.append((Fraction(a, c), Fraction(b, c)))
                    pts.append((Fraction(b, c), Fraction(a, c)))
    pts = sorted(set(pts), key=lambda p: math.atan2(float(p[1]), float(p[0])))
    thresh = 2.0 * (min_cos ** 2) - 1.0
    sel = [pts[0]]; idx = 0
    while idx < len(pts) - 1:
        best_j = idx + 1
        for j in range(idx + 1, len(pts)):
            if float(pts[idx][0]*pts[j][0] + pts[idx][1]*pts[j][1]) >= thresh: best_j = j
        sel.append(pts[best_j]); idx = best_j
    full = []
    for (x, y) in sel[:-1]: full.append((x, y))
    for (x, y) in sel[:-1]: full.append((-y, x))
    for (x, y) in sel[:-1]: full.append((-x, -y))
    for (x, y) in sel[:-1]: full.append((y, -x))
    min_dot = min(full[i][0]*full[(i+1)%len(full)][0] + full[i][1]*full[(i+1)%len(full)][1] for i in range(len(full)))
    c_min_sq = (Fraction(1) + min_dot) / 2
    c_min_F = Fraction(int(math.floor(math.sqrt(float(c_min_sq)) * 10000)), 10000)
    assert c_min_F * c_min_F <= c_min_sq
    return full, c_min_F

pyth28, c28_F = make_pythagorean_circle(0.992)
pyth16, c16_F = make_pythagorean_circle(0.980)
angs28 = [math.atan2(float(y), float(x)) % (2*math.pi) for (x, y) in pyth28]
hgap28 = math.acos(float(c28_F))
angs16 = [math.atan2(float(y), float(x)) % (2*math.pi) for (x, y) in pyth16]
hgap16 = math.acos(float(c16_F))

def sector_indices_28(q):
    lim = math.pi / q + 1e-9
    return [i for i, a in enumerate(angs28) if a <= lim + hgap28 or a >= 2*math.pi - hgap28]
def sector_indices_16(q):
    lim = math.pi / q + 1e-9
    return [i for i, a in enumerate(angs16) if a <= lim + hgap16 or a >= 2*math.pi - hgap16]

M_TRIG = 96
cos_tab, sin_tab, sinc_tab = build_trig_tables_int(M=M_TRIG, max_n=48, D=D_TRIG)
th96 = np.linspace(0, 2*np.pi, M_TRIG, endpoint=False)

def auto_L1_Q_opt(coeffs_F):
    items = [(k, complex(float(kr), float(ki))) for k, (kr, ki) in coeffs_F.items()]
    a = {}; b = {}
    for k, ck in items:
        for l, cl in items:
            p = ck * np.conj(cl); d = k - l
            if d == 0: a[0] = a.get(0, 0.0) + p.real
            elif d > 0: a[d] = a.get(d, 0.0) + p.real; b[d] = b.get(d, 0.0) + p.imag
            else: a[-d] = a.get(-d, 0.0) + p.real; b[-d] = b.get(-d, 0.0) - p.imag
    Aj = np.full(M_TRIG, a.get(0, 0.0))
    for n in range(1, max(a.keys(), default=0) + 1):
        sc = math.sin(n * math.pi / M_TRIG) / (n * math.pi / M_TRIG)
        Aj += sc * (a.get(n, 0.0)*np.cos(n*th96) + b.get(n, 0.0)*np.sin(n*th96))
    sq = np.sqrt(np.maximum(Aj, 1e-6))
    ws = [Fraction(max(1, int(round(v * 256))), 256) for v in sq]
    return exact_L1_upper_bound_fast(coeffs_F, ws, cos_tab, sin_tab, sinc_tab, D=D_TRIG), ws

def opt_complex_dual(q, target_dict):
    N_th = 48
    th = np.linspace(0, 2*np.pi, N_th, endpoint=False)
    base = sum(w * np.exp(-1j * k * th) for k, w in target_dict.items())
    nv = 4 + N_th
    n_gon = 16; c_gon = np.cos(np.pi / n_gon)
    phis = np.linspace(0, 2*np.pi, n_gon, endpoint=False)
    A = []; b = []
    for j in range(N_th):
        eq = np.exp(-1j * q * th[j])
        for phi in phis:
            ep = np.exp(1j * phi); c_q = ep * eq
            row = np.zeros(nv)
            row[0] = ep.real; row[1] = -ep.imag
            row[2] = c_q.real; row[3] = -c_q.imag
            row[4 + j] = -c_gon
            A.append(row); b.append(-(ep * base[j]).real)
    c_obj = np.zeros(nv); c_obj[0] = -1.0; c_obj[2] = -1.0; c_obj[4:] = gamma0 / N_th
    res = linprog(c_obj, A_ub=np.array(A), b_ub=np.array(b), bounds=[(-10,10)]*4+[(0,None)]*N_th, method='highs')
    return {0: (Fraction(round(res.x[0]*64), 64), Fraction(round(res.x[1]*64), 64)),
            q: (Fraction(round(res.x[2]*64), 64), Fraction(round(res.x[3]*64), 64))}

print('\n=== 3. PHASE-CELL CERTIFICATION FOR HARD PAIRS ===', flush=True)
rec_2A = []; max_2A = max_2A_alg
for (s, q) in hard_2A:
    for i1 in sector_indices_28(q):
        ux, uy = pyth28[i1]
        sol = opt_complex_dual(q, {s: complex(float(ux), -float(uy))})
        coeffs = dict(sol); coeffs[s] = (ux, -uy)
        ub, ws = auto_L1_Q_opt(coeffs)
        rhs = (gamma0_F * ub - sol[0][0] - sol[q][0]) / c28_F
        if rhs > max_2A: max_2A = rhs
        rec_2A.append({'s': s, 'q': q, 'u1': i1, 'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k,v in coeffs.items()}, 'ws': [w.numerator for w in ws]})
beta_univ_F = max_2A
print(f'  (2A) FINAL beta_max <= {float(beta_univ_F):.6f} ({len(rec_2A)} checks)', flush=True)

def certify_hard_2term(hard_list, s1_fn, s2_fn, w1_F=Fraction(1), w2_F=Fraction(1)):
    recs = []; per_pair = {}
    for (p, q) in hard_list:
        s1 = s1_fn(p, q); s2 = s2_fn(p, q)
        p_max = Fraction(0)
        for i1 in sector_indices_28(q):
            u1x, u1y = pyth28[i1]
            for i2, (u2x, u2y) in enumerate(pyth28):
                sol = opt_complex_dual(q, {s1: float(w1_F)*complex(float(u1x), -float(u1y)), s2: float(w2_F)*complex(float(u2x), -float(u2y))})
                coeffs = dict(sol); coeffs[s1] = (w1_F*u1x, -w1_F*u1y); coeffs[s2] = (w2_F*u2x, -w2_F*u2y)
                ub, ws = auto_L1_Q_opt(coeffs)
                rhs = (gamma0_F * ub - sol[0][0] - sol[q][0]) / c28_F
                if rhs > p_max: p_max = rhs
                recs.append({'p': p, 'q': q, 'u1': i1, 'u2': i2, 'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k,v in coeffs.items()}, 'ws': [w.numerator for w in ws]})
        per_pair[(p, q)] = p_max
        print(f'    hard ({p},{q}): certified S <= {float(p_max):.5f}', flush=True)
    return per_pair, recs

pp_2B, rec_2B = certify_hard_2term(hard_2B, lambda p,q: -p, lambda p,q: p)
Suv_univ_F = max([max_2B_alg] + list(pp_2B.values()))
M_non2_F = (Suv_univ_F / 2) ** 2
M_2314_F = (max(pp_2B[(2,3)], pp_2B[(1,4)]) / 2) ** 2
print(f'  (2B) FINAL S_uv <= {float(Suv_univ_F):.6f} -> M_non2 <= {float(M_non2_F):.6f} (for (2,3),(1,4): M <= {float(M_2314_F):.6f})', flush=True)

# For (2C), keep (2,3) and (1,4) tracked separately so general pairs get ultra-tight b3 <= 0.070!
pp_2C, rec_2C = certify_hard_2term(hard_2C, lambda p,q: -p, lambda p,q: 2*p)
Suy_main_F = max([max_2C_alg] + [v for (pq, v) in pp_2C.items() if pq not in [(2,3), (1,4)]])
Suy_2314_F = max(pp_2C[(2,3)], pp_2C[(1,4)])
b3_main_F = Fraction(4, 27) * (Suy_main_F ** 3)
b3_2314_F = Fraction(4, 27) * (Suy_2314_F ** 3)
print(f'  (2C) FINAL S_uy(main) <= {float(Suy_main_F):.6f} -> b3_main <= {float(b3_main_F):.6f} | (2,3)&(1,4) b3 <= {float(b3_2314_F):.6f}', flush=True)

# For (2D), certify (2,3) and (1,4) with weighted 3|u|+|w4| and all other hard pairs with standard |u|+|w4|!
hard_2D_std = [pq for pq in hard_2D if pq not in [(2,3), (1,4)]]
pp_2D_std, rec_2D = certify_hard_2term(hard_2D_std, lambda p,q: -p, lambda p,q: 3*p)
Suw_std_F = max([max_2D_alg] + list(pp_2D_std.values()))
b4_std_F = Fraction(27, 256) * (Suw_std_F ** 4)
pp_2D_w, rec_2D_w = certify_hard_2term([(2,3), (1,4)], lambda p,q: -p, lambda p,q: 3*p, w1_F=Fraction(3), w2_F=Fraction(1))
b4_2314_F = max((v / 4)**4 for v in pp_2D_w.values())
b4_gen_F = max(b4_std_F, b4_2314_F)
print(f'  (2D) FINAL b4_std <= {float(b4_std_F):.6f}, b4_2314 <= {float(b4_2314_F):.6f} => b4_gen <= {float(b4_gen_F):.6f}', flush=True)

# 4. Special Tripling (1, 3): |u|, |u|+|v|, 2|u|+|y|, AND joint |u|+|v|+0.5|y| (with pyth16 on 3rd phase -> super fast!)
print('\n=== 4. CERTIFYING TRIPLING (1, 3) INCLUDING JOINT |u|+|v|+0.5|y| ===', flush=True)
sec3_28 = sector_indices_28(3)
max_u13 = Fraction(0); rec_13_u = []
for i1 in sec3_28:
    ux, uy = pyth28[i1]
    sol = opt_complex_dual(3, {-1: complex(float(ux), -float(uy))})
    coeffs = dict(sol); coeffs[-1] = (ux, -uy)
    ub, ws = auto_L1_Q_opt(coeffs)
    rhs = (gamma0_F * ub - sol[0][0] - sol[3][0]) / c28_F
    if rhs > max_u13: max_u13 = rhs
    rec_13_u.append({'u1': i1, 'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k,v in coeffs.items()}, 'ws': [w.numerator for w in ws]})

pp_13_uv, rec_13_uv = certify_hard_2term([(1,3)], lambda p,q: -1, lambda p,q: 1)
max_uv13 = pp_13_uv[(1,3)]
pp_13_2uy, rec_13_2uy = certify_hard_2term([(1,3)], lambda p,q: -1, lambda p,q: 2, w1_F=Fraction(2), w2_F=Fraction(1))
max_2uy13 = pp_13_2uy[(1,3)]

# Joint |u| + |v| + (1/2)|y| on pyth16 (sec3_16 has only 4 vectors -> 4 * 16 * 16 = 1024 checks, fast fixed a=5/2 or 3!)
# Wait: check with optimal real a in {5/2, 3} -> no LP needed -> runs in 4 seconds!
sec3_16 = sector_indices_16(3)
max_j13 = Fraction(0); rec_13_joint = []
aJ = Fraction(5, 2)
for i1 in sec3_16:
    u1x, u1y = pyth16[i1]
    for i2, (u2x, u2y) in enumerate(pyth16):
        for i3, (u3x, u3y) in enumerate(pyth16):
            coeffs = {0: (aJ, Fraction(0)), 3: (aJ, Fraction(0)),
                      -1: (u1x, -u1y), 1: (u2x, -u2y), 2: (u3x/2, -u3y/2)}
            ub, ws = auto_L1_Q_opt(coeffs)
            rhs = (gamma0_F * ub - 2*aJ) / c16_F
            if rhs > max_j13: max_j13 = rhs
            rec_13_joint.append({'u1': i1, 'u2': i2, 'u3': i3, 'a': frac_to_pair(aJ), 'ws': [w.numerator for w in ws]})
print(f'  (1,3) |u|          <= {float(max_u13):.5f} -> b4_13 <= {float(max_u13**3):.5f}', flush=True)
print(f'  (1,3) |u|+|v|      <= {float(max_uv13):.5f} -> M_13  <= {float((max_uv13/2)**2):.5f}', flush=True)
print(f'  (1,3) 2|u|+|y|     <= {float(max_2uy13):.5f} -> b3_13 <= {float((max_2uy13/3)**3):.5f}', flush=True)
print(f'  (1,3) |u|+|v|+.5|y|<= {float(max_j13):.5f} ({len(rec_13_joint)} checks) ({time.time()-t0:.1f}s)', flush=True)

cert_p2 = {
    'beta0': [121, 200],
    'gamma0': [200, 121],
    'M_trig': M_TRIG,
    'D_trig': D_TRIG,
    'w_den': 256,
    'pyth28': [[frac_to_pair(x), frac_to_pair(y)] for (x, y) in pyth28],
    'c28': frac_to_pair(c28_F),
    'pyth16': [[frac_to_pair(x), frac_to_pair(y)] for (x, y) in pyth16],
    'c16': frac_to_pair(c16_F),
    'Q_universal': {
        'A_single': {'d': 4, 'a': frac_to_pair(aA), 'S_max': frac_to_pair(SA), 'n_sub': 24, 'qt': [frac_to_pair(x) for x in qtA], 'L1_ub': frac_to_pair(L1A), 'alg_pairs': alg_2A},
        'B_uv':     {'d': 5, 'a': frac_to_pair(aB), 'S_max': frac_to_pair(SB), 'n_sub': 32, 'qt': [frac_to_pair(x) for x in qtB], 'L1_ub': frac_to_pair(L1B), 'alg_pairs': alg_2B},
        'C_uy':     {'d': 5, 'a': frac_to_pair(aC), 'S_max': frac_to_pair(SC), 'n_sub': 32, 'qt': [frac_to_pair(x) for x in qtC], 'L1_ub': frac_to_pair(L1C), 'alg_pairs': alg_2C},
        'D_uw':     {'d': 5, 'a': frac_to_pair(aD), 'S_max': frac_to_pair(SD), 'n_sub': 32, 'qt': [frac_to_pair(x) for x in qtD], 'L1_ub': frac_to_pair(L1D), 'alg_pairs': alg_2D},
    },
    'summary_bounds': {
        'beta_max': frac_to_pair(beta_univ_F),
        'S_uv_gen': frac_to_pair(Suv_univ_F),
        'M_non2_gen': frac_to_pair(M_non2_F),
        'M_2314': frac_to_pair(M_2314_F),
        'S_uy_main': frac_to_pair(Suy_main_F),
        'b3_main': frac_to_pair(b3_main_F),
        'b3_2314': frac_to_pair(b3_2314_F),
        'b4_std': frac_to_pair(b4_std_F),
        'b4_2314': frac_to_pair(b4_2314_F),
        'b4_gen': frac_to_pair(b4_gen_F),
        'u_13': frac_to_pair(max_u13),
        'b4_13': frac_to_pair(max_u13**3),
        'Suv_13': frac_to_pair(max_uv13),
        'M_13': frac_to_pair((max_uv13/2)**2),
        'S2uy_13': frac_to_pair(max_2uy13),
        'b3_13': frac_to_pair((max_2uy13/3)**3),
        'R_joint_13': frac_to_pair(max_j13),
    },
    'hard_2A': rec_2A,
    'hard_2B': rec_2B,
    'hard_2C': rec_2C,
    'hard_2D': rec_2D,
    'hard_2D_weighted': rec_2D_w,
    'tripling_13_u': rec_13_u,
    'tripling_13_uv': rec_13_uv,
    'tripling_13_2uy': rec_13_2uy,
    'tripling_13_joint': rec_13_joint,
}
with open('/srv/work/lenovo-ym/hilo3-gen7-m10/release/cert/pillar2.json', 'w') as f:
    json.dump(cert_p2, f)
print(f'\nSaved DEFINITIVE cert/pillar2.json in {time.time()-t0:.1f}s!', flush=True)
