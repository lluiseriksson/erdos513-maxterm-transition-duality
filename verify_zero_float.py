#!/usr/bin/env python3
"""
Pure Exact-Q Zero-Float Independent Verifier for Erdős Problem #513 / C_51:
    B = liminf_{r -> inf} mu(r) / M(r) <= 121/200 = 0.60500  (gamma_0 = 200/121).

STRICT ZERO-FLOAT GUARANTEE (AST-audited (0, 0, 0, 0)):
  - Uses ONLY Python standard library: json, sys, os, hashlib, fractions.Fraction,
    math.gcd, math.lcm, math.isqrt.
  - ZERO float literals, ZERO float()/complex() calls, ZERO math.sin/cos/sqrt/pi,
    ZERO numpy/scipy/mpmath.
  - Independently recomputes pi via Machin's formula, outward-rounded integer trig
    tables (M=96 and M=192, D=2^20), exact AM-GM L^1 upper bounds, piecewise
    Bernstein positivity of Q_4/Q_5, exact T^2 phase-invariant moments + resonant
    Delta_res, Pythagorean unit-circle covering, Doubling 4D elimination + exact
    disc clustering, L=1 closure, L=2 hierarchical 2-jump closure, and L>=3 + INF
    3-stage directed transition-graph Disc-8 collapse to 0 surviving edges.
"""

import gzip
import hashlib
import json
import os
import sys
from fractions import Fraction
from math import gcd, isqrt, lcm

def resolve_cert_path(cert_dir, fn):
    p = os.path.join(cert_dir, fn)
    if os.path.exists(p):
        return p
    pgz = p + ".gz"
    if os.path.exists(pgz):
        return pgz
    return p

def load_cert_json(cert_dir, fn):
    p = resolve_cert_path(cert_dir, fn)
    if p.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

GAMMA0 = Fraction(200, 121)
BETA0 = Fraction(121, 200)
P_LIM = GAMMA0 * GAMMA0 - Fraction(2)
D_TRIG = 1 << 20

# =========================================================================
# 0. EXACT RATIONAL ARITHMETIC, MACHIN PI, TRIG INTERVALS, BERNSTEIN, AM-GM
# =========================================================================

def p2f(p):
    return Fraction(int(p[0]), int(p[1]))

def floor_div_frac(f, D):
    return (f.numerator * D) // f.denominator

def ceil_div_frac(f, D):
    return -((-f.numerator * D) // f.denominator)

def quant_iv_outward(iv, D=D_TRIG):
    return (floor_div_frac(iv[0], D), ceil_div_frac(iv[1], D))

def rat_upper_sqrt(sq, D=10000):
    if sq <= 0:
        return Fraction(0)
    n = isqrt((sq.numerator * D * D + sq.denominator - 1) // sq.denominator)
    while Fraction(n, D) ** 2 < sq:
        n += 1
    return Fraction(n, D)

def rat_lower_sqrt(sq, D=10000):
    if sq <= 0:
        return Fraction(0)
    n = isqrt((sq.numerator * D * D) // sq.denominator)
    while Fraction(n + 1, D) ** 2 <= sq:
        n += 1
    return Fraction(n, D)

def cplx_abs_upper(fr, fi, D=10000):
    return rat_upper_sqrt(fr * fr + fi * fi, D=D)

def cplx_mul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

def cplx_conj(a):
    return (a[0], -a[1])

def atan_iv(q_num, q_den, terms=12):
    x = Fraction(q_num, q_den)
    x2 = x * x
    s = Fraction(0)
    pw = x
    for k in range(terms):
        term = pw / (2 * k + 1)
        s = s + term if k % 2 == 0 else s - term
        pw *= x2
    nxt = pw / (2 * terms + 1)
    return (s, s + nxt) if terms % 2 == 0 else (s - nxt, s)

def pi_iv(terms=12):
    a_lo, a_hi = atan_iv(1, 5, terms)
    b_lo, b_hi = atan_iv(1, 239, terms)
    return (4 * (4 * a_lo - b_hi), 4 * (4 * a_hi - b_lo))

PI_LO, PI_HI = pi_iv(12)

def cos_small_iv(x_iv, terms=10):
    def cos_pt(x):
        x2 = x * x
        s = Fraction(0)
        pw = Fraction(1)
        fac = 1
        for k in range(terms):
            t = pw / fac
            s = s + t if k % 2 == 0 else s - t
            pw *= x2
            fac *= (2 * k + 1) * (2 * k + 2)
        rem = pw / fac
        return (s, s + rem) if terms % 2 == 0 else (s - rem, s)
    lo, _ = cos_pt(x_iv[1])
    _, hi = cos_pt(x_iv[0])
    return (max(Fraction(-1), lo), min(Fraction(1), hi))

def sin_small_iv(x_iv, terms=10):
    def sin_pt(x):
        x2 = x * x
        s = Fraction(0)
        pw = x
        fac = 1
        for k in range(terms):
            t = pw / fac
            s = s + t if k % 2 == 0 else s - t
            pw *= x2
            fac *= (2 * k + 2) * (2 * k + 3)
        rem = pw / fac
        return (s, s + rem) if terms % 2 == 0 else (s - rem, s)
    lo, _ = sin_pt(x_iv[0])
    _, hi = sin_pt(x_iv[1])
    return (max(Fraction(-1), lo), min(Fraction(1), hi))

def sinc_small_iv(x_iv, terms=10):
    def sinc_pt(x):
        x2 = x * x
        s = Fraction(0)
        pw = Fraction(1)
        fac = 1
        for k in range(terms):
            t = pw / fac
            s = s + t if k % 2 == 0 else s - t
            pw *= x2
            fac *= (2 * k + 2) * (2 * k + 3)
        rem = pw / fac
        return (s, s + rem) if terms % 2 == 0 else (s - rem, s)
    lo, _ = sinc_pt(x_iv[1])
    _, hi = sinc_pt(x_iv[0])
    return (lo, hi)

def build_trig_tables_int(M, max_n, D=D_TRIG):
    assert M % 4 == 0
    q = M // 4
    c_q = [(D, D)]
    s_q = [(0, 0)]
    for m in range(1, q):
        f = Fraction(2 * m, M)
        x_iv = (f * PI_LO, f * PI_HI)
        c_q.append(quant_iv_outward(cos_small_iv(x_iv, terms=9), D))
        s_q.append(quant_iv_outward(sin_small_iv(x_iv, terms=9), D))
    c_q.append((0, 0))
    s_q.append((D, D))

    cos_tab = [None] * M
    sin_tab = [None] * M
    for m in range(M):
        if m <= q:
            cos_tab[m] = c_q[m]
            sin_tab[m] = s_q[m]
        elif m <= 2 * q:
            lo, hi = c_q[2 * q - m]
            cos_tab[m] = (-hi, -lo)
            sin_tab[m] = s_q[2 * q - m]
        elif m <= 3 * q:
            lo, hi = c_q[m - 2 * q]
            cos_tab[m] = (-hi, -lo)
            lo2, hi2 = s_q[m - 2 * q]
            sin_tab[m] = (-hi2, -lo2)
        else:
            cos_tab[m] = c_q[4 * q - m]
            lo2, hi2 = s_q[4 * q - m]
            sin_tab[m] = (-hi2, -lo2)

    sinc_tab = [(D, D)]
    for n in range(1, max_n + 1):
        f = Fraction(n, M)
        assert f <= Fraction(1, 2)
        x_iv = (f * PI_LO, f * PI_HI)
        sinc_tab.append(quant_iv_outward(sinc_small_iv(x_iv, terms=9), D))
    return cos_tab, sin_tab, sinc_tab

def exact_L1_upper_bound(coeffs, weights, cos_tab, sin_tab, sinc_tab, D=D_TRIG):
    L = 1
    for (kr, ki) in coeffs.values():
        L = lcm(L, kr.denominator, ki.denominator)
    ic = [(k, kr.numerator * (L // kr.denominator), ki.numerator * (L // ki.denominator))
          for k, (kr, ki) in coeffs.items()]
    a = {}
    b = {}
    for k, kr, ki in ic:
        for l, lr, li in ic:
            pr = kr * lr + ki * li
            pi_ = ki * lr - kr * li
            d = k - l
            if d == 0:
                a[0] = a.get(0, 0) + pr
            elif d > 0:
                a[d] = a.get(d, 0) + pr
                b[d] = b.get(d, 0) + pi_
            else:
                n = -d
                a[n] = a.get(n, 0) + pr
                b[n] = b.get(n, 0) - pi_
    M = len(weights)
    max_n = max(a.keys(), default=0)
    assert max_n < len(sinc_tab), f"max_n={max_n} exceeds sinc_tab len {len(sinc_tab)}"
    sa = {}
    sb = {}
    for n in range(1, max_n + 1):
        slo, shi = sinc_tab[n]
        an = a.get(n, 0)
        bn = b.get(n, 0)
        sa[n] = (an * slo, an * shi) if an >= 0 else (an * shi, an * slo)
        sb[n] = (bn * slo, bn * shi) if bn >= 0 else (bn * shi, bn * slo)
    a0_scaled = a.get(0, 0) * D * D
    denom_A = (L * D) * (L * D)

    total = Fraction(0)
    for j in range(M):
        wj = weights[j]
        assert wj > 0, "AM-GM weight must be strictly positive"
        Aj_num = a0_scaled
        for n in range(1, max_n + 1):
            idx = (n * j) % M
            clo, chi = cos_tab[idx]
            slo, shi = sin_tab[idx]
            alo, ahi = sa[n]
            blo, bhi = sb[n]
            p1 = max(alo * clo, alo * chi, ahi * clo, ahi * chi)
            p2 = max(blo * slo, blo * shi, bhi * slo, bhi * shi)
            Aj_num += p1 + p2
        if Aj_num < 0:
            Aj_num = 0
        total += wj + Fraction(Aj_num, denom_A) / wj
    return total / (2 * M)

def comb(n, k):
    if k < 0 or k > n:
        return 0
    num = 1
    den = 1
    for i in range(1, min(k, n - k) + 1):
        num *= (n - i + 1)
        den *= i
    return num // den

def bernstein_on_interval(poly_p, a, b):
    N = len(poly_p) - 1
    h = b - a
    c = []
    hp = Fraction(1)
    for r in range(N + 1):
        cr = Fraction(0)
        ap = Fraction(1)
        for m in range(r, N + 1):
            if poly_p[m] != 0:
                cr += poly_p[m] * comb(m, r) * ap
            ap *= a
        c.append(cr * hp)
        hp *= h
    bern = []
    for j in range(N + 1):
        bj = Fraction(0)
        for r in range(j + 1):
            bj += c[r] * Fraction(comb(j, r), comb(N, r))
        bern.append(bj)
    return bern

def check_piecewise_bernstein_Q(q_coeffs, S_max, n_sub):
    d = len(q_coeffs) - 1
    poly_p = [Fraction(0)] * (2 * d + 1)
    for r, qr in enumerate(q_coeffs):
        poly_p[2 * r] += qr
    poly_p[1] -= Fraction(1)
    min_b = None
    for i in range(n_sub):
        a = S_max * Fraction(i, n_sub)
        b = S_max * Fraction(i + 1, n_sub)
        bs = bernstein_on_interval(poly_p, a, b)
        mb = min(bs)
        if min_b is None or mb < min_b:
            min_b = mb
    return min_b

def parse_coeffs(raw):
    if isinstance(raw, dict):
        return {int(k): (p2f(v[0]), p2f(v[1])) for k, v in raw.items()}
    return {int(it[0]): (p2f(it[1]), p2f(it[2])) for it in raw}

def chebyshev_T_poly(k):
    if k == 0:
        return [Fraction(1)]
    if k == 1:
        return [Fraction(0), Fraction(1)]
    T0 = [Fraction(1)]
    T1 = [Fraction(0), Fraction(1)]
    for _ in range(2, k + 1):
        T2 = [Fraction(0)] * (len(T1) + 1)
        for i, v in enumerate(T1):
            T2[i + 1] += 2 * v
        for i, v in enumerate(T0):
            T2[i] -= v
        T0, T1 = T1, T2
    return T1

def mpoly_mul(A, B):
    C = {}
    for ka, va in A.items():
        for kb, vb in B.items():
            k = tuple(a + b for a, b in zip(ka, kb))
            C[k] = C.get(k, Fraction(0)) + va * vb
    return {k: v for k, v in C.items() if v != 0}

def mpoly_conj(A):
    return {tuple(-x for x in k): v for k, v in A.items()}

def exact_T2_phase_moments(T_poly, d_max, psi_ratio):
    T2 = mpoly_mul(T_poly, mpoly_conj(T_poly))
    zero_key = (0,) * len(next(iter(T_poly.keys())))
    cur = {zero_key: Fraction(1)}
    moms = [{0: Fraction(1)}]
    for _ in range(1, d_max + 1):
        cur = mpoly_mul(cur, T2)
        cdict = {}
        for k, v in cur.items():
            if k[0] == 0 and k[1] == 0:
                if psi_ratio == 0:
                    assert k[2] == 0, f"Unexpected phase dependence {k}"
                    cdict[0] = cdict.get(0, Fraction(0)) + v
                else:
                    assert k[2] == psi_ratio * k[3], f"Unexpected phase key {k}"
                    m = k[3]
                    if m == 0:
                        cdict[0] = cdict.get(0, Fraction(0)) + v
                    elif m > 0:
                        cdict[m] = cdict.get(m, Fraction(0)) + v
                    else:
                        cdict[-m] = cdict.get(-m, Fraction(0)) + v
        moms.append(cdict)
    return moms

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

def verify_pyth_circle(pts, c_F, label):
    n = len(pts)
    assert n >= 4, f"{label}: too few vectors"
    dot_min = 2 * c_F * c_F - Fraction(1)
    for i in range(n):
        x, y = pts[i]
        assert x * x + y * y == Fraction(1), f"{label}[{i}] not unit norm"
        x2, y2 = pts[(i + 1) % n]
        assert x * x2 + y * y2 >= dot_min, f"{label} circle gap between {i} and {(i+1)%n}"

def verify_sector_coverage_Q(pts, idxs, q, c_F, label):
    # Verify that the union of arcs {dot(v, u) >= c_F} for u in idxs covers [0, pi/q]!
    # Exact-Q check:
    #   1. (1, 0) (or a vector covering angle 0: x >= c_F) is in the set,
    #   2. Sort covered vectors in upper half-plane (plus any wraparound below 0)
    #      and verify an unbroken chain of consecutive dot >= 2*c_F^2 - 1 starting
    #      from angle <= 0 (y <= 0, x >= c_F) and ending at a vector with angle >= pi/q - acos(c_F)
    #      i.e., if v_last = (xL, yL) with yL >= 0, we check xL <= cos(pi/q) (strictly past pi/q!)
    #      OR its arc reaches pi/q: xL*cos(pi/q) + yL*sin(pi/q) >= c_F!
    assert len(idxs) > 0, f"{label}: empty sector"
    sel = [pts[i] for i in idxs]
    dot_min = 2 * c_F * c_F - Fraction(1)
    # Must contain (1, 0)
    assert (Fraction(1), Fraction(0)) in sel, f"{label}: missing (1, 0)"
    # Follow counter-clockwise chain from index of (1, 0) in pts!
    i0 = pts.index((Fraction(1), Fraction(0)))
    idx_set = set(idxs)
    assert i0 in idx_set
    cur = i0
    n = len(pts)
    while ((cur + 1) % n) in idx_set and cur != (i0 - 1) % n:
        nxt = (cur + 1) % n
        assert pts[cur][0] * pts[nxt][0] + pts[cur][1] * pts[nxt][1] >= dot_min
        cur = nxt
    xL, yL = pts[cur]
    # Compute exact outward interval for pi/q
    ang_iv = (PI_LO / q, PI_HI / q)
    # q >= 2 => pi/q <= pi/2
    c_piq_lo, c_piq_hi = cos_small_iv(ang_iv, terms=9)
    s_piq_lo, s_piq_hi = sin_small_iv(ang_iv, terms=9)
    # Check either v_last is already past pi/q (yL > 0 and xL <= c_piq_lo) OR its arc covers pi/q:
    # min dot(v_last, (cos(pi/q), sin(pi/q))) >= c_F
    past_piq = (yL > 0 and xL <= c_piq_lo)
    dot_lb = min(xL * c_piq_lo, xL * c_piq_hi) + min(yL * s_piq_lo, yL * s_piq_hi)
    covers_piq = (dot_lb >= c_F)
    assert past_piq or covers_piq, f"{label}: sector fails to cover pi/{q} (last={pts[cur]})"

def check_quadtree_coverage(boxes, x0, x1, y0, y1, label):
    # Verify boxes = list of (cx, cy, h) partition [x0, x1] x [y0, y1] EXACTLY!
    # 1. Exact area sum == (x1 - x0) * (y1 - y0)
    # 2. Every box lies inside [x0, x1] x [y0, y1]
    # 3. Pairwise interior-disjoint via exact dyadic integer grid at finest h_min!
    expected_area = (x1 - x0) * (y1 - y0)
    area = Fraction(0)
    h_min = None
    for (cx, cy, h) in boxes:
        assert h > 0
        assert cx - h >= x0 and cx + h <= x1 and cy - h >= y0 and cy + h <= y1, f"{label}: box out of domain"
        area += 4 * h * h
        if h_min is None or h < h_min:
            h_min = h
    assert area == expected_area, f"{label}: area mismatch {area} != {expected_area}"
    # Verify exact dyadic disjointness by marking finest cells (step = 2*h_min)
    step = 2 * h_min
    nx_tot = (x1 - x0) / step
    ny_tot = (y1 - y0) / step
    assert nx_tot.denominator == 1 and ny_tot.denominator == 1
    seen = set()
    for (cx, cy, h) in boxes:
        ix0 = (cx - h - x0) / step
        ix1 = (cx + h - x0) / step
        iy0 = (cy - h - y0) / step
        iy1 = (cy + h - y0) / step
        assert ix0.denominator == 1 and ix1.denominator == 1 and iy0.denominator == 1 and iy1.denominator == 1
        for ix in range(ix0.numerator, ix1.numerator):
            for iy in range(iy0.numerator, iy1.numerator):
                cell = (ix, iy)
                assert cell not in seen, f"{label}: overlapping boxes at cell {cell}"
                seen.add(cell)
    assert len(seen) == nx_tot.numerator * ny_tot.numerator, f"{label}: uncovered cells"

# =========================================================================
# 1. VERIFY PILLAR 2 (cert/pillar2.json)
# =========================================================================

def verify_pillar2(cert_dir, cos96, sin96, sinc96, cos192, sin192, sinc192):
    print("[1/5] Verifying Pillar 2 (cert/pillar2.json) in exact Q...", flush=True)
    with open(os.path.join(cert_dir, "pillar2.json")) as f:
        p2 = json.load(f)
    assert p2["beta0"] == [121, 200] and p2["gamma0"] == [200, 121]
    assert p2["M_trig"] == 96 and p2["D_trig"] == D_TRIG
    w_den = int(p2["w_den"])

    pyth28 = [(p2f(u[0]), p2f(u[1])) for u in p2["pyth28"]]
    c28 = p2f(p2["c28"])
    pyth16 = [(p2f(u[0]), p2f(u[1])) for u in p2["pyth16"]]
    c16 = p2f(p2["c16"])
    verify_pyth_circle(pyth28, c28, "pyth28")
    verify_pyth_circle(pyth16, c16, "pyth16")

    # (1a) Universal Q_4 / Q_5 Bernstein + uniform-in-psi moments + Delta_res!
    q_specs = [
        ("A_single", 4, Fraction(8, 5), 0,
         {(0, 0, 0): Fraction(8, 5), (-1, 0, 0): Fraction(8, 5), (0, -1, 1): Fraction(1)}),
        ("B_uv", 5, Fraction(5, 2), 1,
         {(0, 0, 0, 0): Fraction(5, 2), (-1, 0, 0, 0): Fraction(5, 2), (0, 1, 1, 0): Fraction(1), (0, -1, 0, 1): Fraction(1)}),
        ("C_uy", 5, Fraction(5, 2), 2,
         {(0, 0, 0, 0): Fraction(5, 2), (-1, 0, 0, 0): Fraction(5, 2), (0, 1, 1, 0): Fraction(1), (0, -2, 0, 1): Fraction(1)}),
        ("D_uw", 5, Fraction(5, 2), 3,
         {(0, 0, 0, 0): Fraction(5, 2), (-1, 0, 0, 0): Fraction(5, 2), (0, 1, 1, 0): Fraction(1), (0, -3, 0, 1): Fraction(1)}),
    ]
    Q_exps = {}
    L1_univ = {}
    for qname, deg, a_exp, psi_rat, T_poly in q_specs:
        qd = p2["Q_universal"][qname]
        assert qd["d"] == deg and p2f(qd["a"]) == a_exp
        S_max = p2f(qd["S_max"])
        expected_S = 2 * a_exp + (1 if psi_rat == 0 else 2)
        assert S_max >= expected_S, f"{qname}: S_max too small"
        qtF = [p2f(x) for x in qd["qt"]]
        assert len(qtF) == deg + 1
        q_unscaled = [qtF[r] / (S_max ** (2 * r)) for r in range(deg + 1)]
        min_b = check_piecewise_bernstein_Q(q_unscaled, S_max, int(qd["n_sub"]))
        assert min_b >= 0, f"{qname}: Bernstein positivity failed (min={min_b})"

        # Exact T^2 phase-invariant moments + Chebyshev-Bernstein supremum on cos(psi) in [-1, 1]
        moms = exact_T2_phase_moments(T_poly, deg, psi_rat)
        max_k = max((max(m.keys()) for m in moms), default=0)
        poly_u = [Fraction(0)] * (max_k + 1)
        for r in range(deg + 1):
            scale = qtF[r] / (S_max ** (2 * r))
            for k, val in moms[r].items():
                Tk = chebyshev_T_poly(k)
                for j, cj in enumerate(Tk):
                    poly_u[j] += scale * val * cj
        L1_claim = p2f(qd["L1_ub"])
        diff_poly = [-c for c in poly_u]
        diff_poly[0] += L1_claim
        # Certify L1_claim - poly_u(u) >= 0 on [-1, 1] via 8 Bernstein subintervals
        for i in range(8):
            lo = Fraction(-1) + Fraction(2 * i, 8)
            hi = Fraction(-1) + Fraction(2 * (i + 1), 8)
            bc = bernstein_on_interval(diff_poly, lo, hi)
            assert min(bc) >= 0, f"{qname}: psi-supremum Bernstein failed on [{lo},{hi}]"
        L1_univ[qname] = L1_claim
        Q_exps[qname] = build_Q_laurent_expansion(T_poly, qtF, S_max)

    # Check ALL resonant coprime pairs for (2A), (2B), (2C), (2D)!
    sb = p2["summary_bounds"]
    beta_max_claim = p2f(sb["beta_max"])
    S_uv_gen_claim = p2f(sb["S_uv_gen"])
    S_uy_main_claim = p2f(sb["S_uy_main"])
    b4_std_claim = p2f(sb["b4_std"])

    # (2A) ALL resonant coprime pairs with 1 <= q <= 7 and |s| + q <= 8 (s not in {0, q}, (s, q) != (1, 2))!
    #   - q >= 2 (23 pairs): bounded by beta_max (<= 0.568035).
    #   - q == 1 (6 pairs: (2,1),(3,1),(4,1),(5,1),(6,1),(7,1), covering all s = m*q via reflection s <-> 1-s):
    #       * (5,1),(6,1),(7,1) close purely algebraically (Delta_res = 0 => <= 0.563421 <= beta_max).
    #       * (4,1) closes via M=192 pyth_fine phase cells <= beta_41 <= beta_max.
    #       * (2,1) (i.e. s in {2q, -q}) and (3,1) (i.e. s in {3q, -2q}) close via M=192 pyth_fine phase cells
    #         with their own sharp certified bounds beta_21 (<= 0.734193) and beta_31 (<= 0.612636).
    alg_2A_set = set(tuple(x) for x in p2["Q_universal"]["A_single"]["alg_pairs"])
    hard_2A_by_pair = {}
    for e in p2["hard_2A"]:
        hard_2A_by_pair.setdefault((e["s"], e["q"]), []).append(e)
    pairs_2A_qge2 = [(s, q) for q in range(2, 8) for s in range(-(q - 1), 8 - q + 1)
                     if s != 0 and s != q and (s, q) != (1, 2) and gcd(abs(s), q) == 1 and abs(s) + q <= 8]
    beta_max_obs = GAMMA0 * L1_univ["A_single"] - 2 * Fraction(8, 5)
    for (s, q) in pairs_2A_qge2:
        if (s, q) in alg_2A_set:
            val = GAMMA0 * (L1_univ["A_single"] + resonant_delta_Q(Q_exps["A_single"], s, q)) - 2 * Fraction(8, 5)
            if val > beta_max_obs:
                beta_max_obs = val
        else:
            assert (s, q) in hard_2A_by_pair, f"Missing (2A) pair {(s, q)}"
            cells = hard_2A_by_pair[(s, q)]
            verify_sector_coverage_Q(pyth28, [e["u1"] for e in cells], q, c28, f"hard_2A{(s,q)}")
            for e in cells:
                u1x, u1y = pyth28[e["u1"]]
                coeffs = parse_coeffs(e["coeffs"])
                assert coeffs.get(s) == (u1x, -u1y), f"hard_2A{(s,q)} target mismatch"
                assert set(coeffs.keys()).issubset({0, q, s}), f"hard_2A{(s,q)} extra keys {coeffs.keys()}"
                ws = [Fraction(n, w_den) for n in e["ws"]]
                U = exact_L1_upper_bound(coeffs, ws, cos96, sin96, sinc96)
                lhs_c = coeffs[0][0] + coeffs[q][0]
                val = (GAMMA0 * U - lhs_c) / c28
                if val > beta_max_obs:
                    beta_max_obs = val

    # Verify ALL 6 resonant q_red = 1 pairs: (2,1), (3,1), (4,1), (5,1), (6,1), (7,1)!
    pyth_fine = [(p2f(u[0]), p2f(u[1])) for u in p2["pyth_fine"]]
    c_fine = p2f(p2["c_fine"])
    verify_pyth_circle(pyth_fine, c_fine, "pyth_fine_p2")
    # Verify exact upper half-circle [0, pi] coverage chain from (1, 0) to (-1, 0) on pyth_fine:
    i0_f = pyth_fine.index((Fraction(1), Fraction(0)))
    im1_f = pyth_fine.index((Fraction(-1), Fraction(0)))
    uh_fine_chain = []
    cur_f = i0_f
    dot_min_f = 2 * c_fine * c_fine - Fraction(1)
    while True:
        uh_fine_chain.append(cur_f)
        if cur_f == im1_f:
            break
        nxt_f = (cur_f + 1) % len(pyth_fine)
        assert pyth_fine[cur_f][0] * pyth_fine[nxt_f][0] + pyth_fine[cur_f][1] * pyth_fine[nxt_f][1] >= dot_min_f
        assert pyth_fine[nxt_f][1] >= 0
        cur_f = nxt_f
    uh_fine_set = set(uh_fine_chain)

    hard_2A_q1_by_s = {}
    for e in p2["hard_2A_q1"]:
        assert e["q"] == 1
        hard_2A_q1_by_s.setdefault(e["s"], []).append(e)

    beta_q1_obs = {}
    for s in range(2, 8):
        if (s, 1) in alg_2A_set:
            val = GAMMA0 * (L1_univ["A_single"] + resonant_delta_Q(Q_exps["A_single"], s, 1)) - 2 * Fraction(8, 5)
            beta_q1_obs[s] = val
            if val > beta_max_obs:
                beta_max_obs = val
        else:
            assert s in hard_2A_q1_by_s, f"Missing (2A) q_red=1 pair {(s, 1)}"
            cells = hard_2A_q1_by_s[s]
            assert uh_fine_set.issubset({e["u1"] for e in cells}), f"hard_2A_q1{(s,1)} incomplete upper half-circle"
            s_max = Fraction(0)
            for e in cells:
                u1x, u1y = pyth_fine[e["u1"]]
                coeffs = parse_coeffs(e["coeffs"])
                assert coeffs.get(s) == (u1x, -u1y), f"hard_2A_q1{(s,1)} target mismatch"
                assert set(coeffs.keys()).issubset({0, 1, s}), f"hard_2A_q1{(s,1)} extra keys {coeffs.keys()}"
                ws = [Fraction(n, int(e["w_den"])) for n in e["ws_num"]]
                assert int(e["M_trig"]) == 192
                U = exact_L1_upper_bound(coeffs, ws, cos192, sin192, sinc192)
                assert U <= p2f(e["U"]), f"hard_2A_q1{(s,1)} U mismatch"
                lhs_c = coeffs[0][0] + coeffs[1][0]
                val = (GAMMA0 * U - lhs_c) / c_fine
                if val > s_max:
                    s_max = val
            beta_q1_obs[s] = s_max
            if s >= 4 and s_max > beta_max_obs:
                beta_max_obs = s_max

    assert beta_q1_obs[2] <= p2f(sb["beta_21"]), f"beta_21 exceeded: {beta_q1_obs[2]} > {p2f(sb['beta_21'])}"
    assert beta_q1_obs[3] <= p2f(sb["beta_31"]), f"beta_31 exceeded: {beta_q1_obs[3]} > {p2f(sb['beta_31'])}"
    assert beta_q1_obs[4] <= p2f(sb["beta_41"]) and p2f(sb["beta_41"]) <= beta_max_claim, "beta_41 exceeded"
    assert beta_max_obs <= beta_max_claim, f"beta_max exceeded: {beta_max_obs} > {beta_max_claim}"

    # Verify fine (-1, 2) certificate on pyth_fine [0, pi/2] at M=192 -> beta_m12_fine <= 0.505891
    # (ensures Pillar 1 Subcase (iii-b) has beta_m12_fine^4 < b3_main, lying strictly inside GenA, GenB, G_std, AND ANY_ND!)
    m12_cells = p2["hard_2A_m12_fine"]
    verify_sector_coverage_Q(pyth_fine, [e["u1"] for e in m12_cells], 2, c_fine, "hard_2A_m12_fine")
    beta_m12_fine_obs = Fraction(0)
    for e in m12_cells:
        assert e["s"] == -1 and e["q"] == 2 and int(e["M_trig"]) == 192
        u1x, u1y = pyth_fine[e["u1"]]
        coeffs = parse_coeffs(e["coeffs"])
        assert coeffs.get(-1) == (u1x, -u1y)
        assert set(coeffs.keys()).issubset({0, 2, -1})
        ws = [Fraction(n, int(e["w_den"])) for n in e["ws_num"]]
        U = exact_L1_upper_bound(coeffs, ws, cos192, sin192, sinc192)
        assert U <= p2f(e["U"])
        val = (GAMMA0 * U - coeffs[0][0] - coeffs[2][0]) / c_fine
        if val > beta_m12_fine_obs:
            beta_m12_fine_obs = val
    assert beta_m12_fine_obs <= p2f(sb["beta_m12_fine"]), "beta_m12_fine exceeded"

    # Helper to verify 2-phase hard pairs (u1 in sector(q), u2 in full pyth28)
    def verify_hard_2phase(entries, key_u, key_2, w_u, w_2, label):
        by_pair = {}
        for e in entries:
            by_pair.setdefault((e["p"], e["q"]), []).append(e)
        bounds_by_pair = {}
        for (p, q), cells in by_pair.items():
            by_u1 = {}
            for e in cells:
                by_u1.setdefault(e["u1"], set()).add(e["u2"])
            verify_sector_coverage_Q(pyth28, list(by_u1.keys()), q, c28, f"{label}{(p,q)}")
            for u1_i, u2_set in by_u1.items():
                assert len(u2_set) == len(pyth28), f"{label}{(p,q)} incomplete u2 for u1={u1_i}"
            p_max = Fraction(0)
            k1 = key_u(p)
            k2 = key_2(p)
            for e in cells:
                u1x, u1y = pyth28[e["u1"]]
                u2x, u2y = pyth28[e["u2"]]
                coeffs = parse_coeffs(e["coeffs"])
                assert set(coeffs.keys()).issubset({0, q, k1, k2}), f"{label}{(p,q)} extra keys"
                assert coeffs[k1] == (w_u * u1x, -w_u * u1y), f"{label}{(p,q)} k1 coeff mismatch"
                assert coeffs[k2] == (w_2 * u2x, -w_2 * u2y), f"{label}{(p,q)} k2 coeff mismatch"
                ws = [Fraction(n, w_den) for n in e["ws"]]
                U = exact_L1_upper_bound(coeffs, ws, cos96, sin96, sinc96)
                lhs_c = coeffs[0][0] + coeffs[q][0]
                val = (GAMMA0 * U - lhs_c) / c28
                if val > p_max:
                    p_max = val
            bounds_by_pair[(p, q)] = p_max
        return bounds_by_pair

    # (2B) S_uv
    alg_2B = set(tuple(x) for x in p2["Q_universal"]["B_uv"]["alg_pairs"])
    hard_2B_bnds = verify_hard_2phase(p2["hard_2B"], lambda p: -p, lambda p: p, Fraction(1), Fraction(1), "hard_2B")
    pairs_2B = [(p, q) for q in range(3, 10) for p in range(1, q) if gcd(p, q) == 1 and q != 2 * p and q != 3 * p and p + q <= 10]
    S_uv_obs = GAMMA0 * L1_univ["B_uv"] - 2 * Fraction(5, 2)
    for (p, q) in pairs_2B:
        if (p, q) in alg_2B:
            val = GAMMA0 * (L1_univ["B_uv"] + resonant_delta_Q(Q_exps["B_uv"], p, q)) - 2 * Fraction(5, 2)
        else:
            assert (p, q) in hard_2B_bnds, f"Missing (2B) pair {(p,q)}"
            val = hard_2B_bnds[(p, q)]
        if val > S_uv_obs:
            S_uv_obs = val
    assert S_uv_obs <= S_uv_gen_claim
    assert (S_uv_gen_claim / 2) ** 2 <= p2f(sb["M_non2_gen"])
    M_2314_obs = max((hard_2B_bnds[(2, 3)] / 2) ** 2, (hard_2B_bnds[(1, 4)] / 2) ** 2)
    assert M_2314_obs <= p2f(sb["M_2314"])

    # (2C) S_uy + weighted 2|u|+|y| for (2,3) and (1,4)
    alg_2C = set(tuple(x) for x in p2["Q_universal"]["C_uy"]["alg_pairs"])
    hard_2C_bnds = verify_hard_2phase(p2["hard_2C"], lambda p: -p, lambda p: 2 * p, Fraction(1), Fraction(1), "hard_2C")
    hard_2Cw_bnds = verify_hard_2phase(p2["hard_2C_weighted"], lambda p: -p, lambda p: 2 * p, Fraction(2), Fraction(1), "hard_2C_w")
    pairs_2C = [(p, q) for q in range(3, 19) for p in range(1, q) if gcd(p, q) == 1 and q != 2 * p and q != 3 * p and 2 * p + q <= 20]
    S_uy_main_obs = GAMMA0 * L1_univ["C_uy"] - 2 * Fraction(5, 2)
    for (p, q) in pairs_2C:
        if (p, q) in ((2, 3), (1, 4)):
            continue
        if (p, q) in alg_2C:
            val = GAMMA0 * (L1_univ["C_uy"] + resonant_delta_Q(Q_exps["C_uy"], p, q)) - 2 * Fraction(5, 2)
        else:
            assert (p, q) in hard_2C_bnds, f"Missing (2C) pair {(p,q)}"
            val = hard_2C_bnds[(p, q)]
        if val > S_uy_main_obs:
            S_uy_main_obs = val
    assert S_uy_main_obs <= S_uy_main_claim
    assert Fraction(4, 27) * (S_uy_main_claim ** 3) <= p2f(sb["b3_main"])
    assert (hard_2Cw_bnds[(1, 4)] / 3) ** 3 <= p2f(sb["b3_14"])
    assert max((hard_2Cw_bnds[(2, 3)] / 3) ** 3, (hard_2Cw_bnds[(1, 4)] / 3) ** 3) <= p2f(sb["b3_2314"])

    # (2D) S_uw + weighted 3|u|+|w4| for (2,3) and (1,4)
    alg_2D = set(tuple(x) for x in p2["Q_universal"]["D_uw"]["alg_pairs"])
    hard_2D_bnds = verify_hard_2phase(p2["hard_2D"], lambda p: -p, lambda p: 3 * p, Fraction(1), Fraction(1), "hard_2D")
    hard_2Dw_bnds = verify_hard_2phase(p2["hard_2D_weighted"], lambda p: -p, lambda p: 3 * p, Fraction(3), Fraction(1), "hard_2D_w")
    pairs_2D = [(p, q) for q in range(3, 28) for p in range(1, q) if gcd(p, q) == 1 and q != 2 * p and q != 3 * p and 3 * p + q <= 30]
    S_uw_std_obs = GAMMA0 * L1_univ["D_uw"] - 2 * Fraction(5, 2)
    for (p, q) in pairs_2D:
        if (p, q) in ((2, 3), (1, 4)):
            continue
        if (p, q) in alg_2D:
            val = GAMMA0 * (L1_univ["D_uw"] + resonant_delta_Q(Q_exps["D_uw"], p, q)) - 2 * Fraction(5, 2)
        else:
            assert (p, q) in hard_2D_bnds, f"Missing (2D) pair {(p,q)}"
            val = hard_2D_bnds[(p, q)]
        if val > S_uw_std_obs:
            S_uw_std_obs = val
    assert Fraction(27, 256) * (S_uw_std_obs ** 4) <= b4_std_claim
    b4_2314_obs = max((hard_2Dw_bnds[(2, 3)] / 4) ** 4, (hard_2Dw_bnds[(1, 4)] / 4) ** 4)
    assert b4_2314_obs <= p2f(sb["b4_2314"])
    assert max(b4_std_claim, p2f(sb["b4_2314"])) <= p2f(sb["b4_gen"])

    # Tripling (1, 3): u, uv, 2u+y, joint |u|+|v|+0.5|y|
    verify_sector_coverage_Q(pyth28, [e["u1"] for e in p2["tripling_13_u"]], 3, c28, "tripling_13_u")
    u13_obs = Fraction(0)
    for e in p2["tripling_13_u"]:
        u1x, u1y = pyth28[e["u1"]]
        coeffs = parse_coeffs(e["coeffs"])
        assert set(coeffs.keys()).issubset({0, 3, -1}) and coeffs[-1] == (u1x, -u1y)
        ws = [Fraction(n, w_den) for n in e["ws"]]
        U = exact_L1_upper_bound(coeffs, ws, cos96, sin96, sinc96)
        val = (GAMMA0 * U - coeffs[0][0] - coeffs[3][0]) / c28
        if val > u13_obs:
            u13_obs = val
    assert u13_obs <= p2f(sb["u_13"])
    assert p2f(sb["u_13"]) ** 3 <= p2f(sb["b4_13"])

    t13_uv = verify_hard_2phase(p2["tripling_13_uv"], lambda p: -p, lambda p: p, Fraction(1), Fraction(1), "t13_uv")
    assert t13_uv[(1, 3)] <= p2f(sb["Suv_13"])
    assert (p2f(sb["Suv_13"]) / 2) ** 2 <= p2f(sb["M_13"])

    t13_2uy = verify_hard_2phase(p2["tripling_13_2uy"], lambda p: -p, lambda p: 2 * p, Fraction(2), Fraction(1), "t13_2uy")
    assert t13_2uy[(1, 3)] <= p2f(sb["S2uy_13"])
    assert (p2f(sb["S2uy_13"]) / 3) ** 3 <= p2f(sb["b3_13"])

    # Tripling 3-term joint |u| + |v| + 0.5|y| <= R_joint_13
    by_u1_13 = {}
    for e in p2["tripling_13_joint"]:
        by_u1_13.setdefault(e["u1"], set()).add((e["u2"], e["u3"]))
    verify_sector_coverage_Q(pyth16, list(by_u1_13.keys()), 3, c16, "tripling_13_joint")
    for u1_i, pairs_23 in by_u1_13.items():
        assert len(pairs_23) == len(pyth16) * len(pyth16)
    Rj13_obs = Fraction(0)
    for e in p2["tripling_13_joint"]:
        u1x, u1y = pyth16[e["u1"]]
        u2x, u2y = pyth16[e["u2"]]
        u3x, u3y = pyth16[e["u3"]]
        aF = p2f(e["a"])
        coeffs = {0: (aF, Fraction(0)), 3: (aF, Fraction(0)),
                  -1: (u1x, -u1y), 1: (u2x, -u2y), 2: (u3x / 2, -u3y / 2)}
        ws = [Fraction(n, w_den) for n in e["ws"]]
        U = exact_L1_upper_bound(coeffs, ws, cos96, sin96, sinc96)
        val = (GAMMA0 * U - 2 * aF) / c16
        if val > Rj13_obs:
            Rj13_obs = val
    assert Rj13_obs <= p2f(sb["R_joint_13"])

    # (2, 3) 3-term joint |u| + |v| + 0.5|y| <= R_joint_23
    j23 = p2["joint_23"]
    u1_sec23 = [(p2f(v[0]), p2f(v[1])) for v in j23["u1_sec"]]
    # Verify u1_sec23 covers [0, pi/3] (cos(pi/3) = 1/2)
    assert u1_sec23[0] == (Fraction(1), Fraction(0))
    dot_min16 = 2 * c16 * c16 - Fraction(1)
    for i in range(len(u1_sec23)):
        assert u1_sec23[i][0] ** 2 + u1_sec23[i][1] ** 2 == Fraction(1)
        if i + 1 < len(u1_sec23):
            assert u1_sec23[i][0] * u1_sec23[i + 1][0] + u1_sec23[i][1] * u1_sec23[i + 1][1] >= dot_min16
    assert u1_sec23[-1][0] <= Fraction(1, 2) and u1_sec23[-1][1] > 0
    u1_set23 = set(u1_sec23)
    pyth16_set = set(pyth16)
    seen_23 = set()
    Rj23_obs = Fraction(0)
    w_den23 = int(j23["w_den"])
    for e in j23["cells"]:
        u1 = (p2f(e["u1"][0]), p2f(e["u1"][1]))
        u2 = (p2f(e["u2"][0]), p2f(e["u2"][1]))
        u3 = (p2f(e["u3"][0]), p2f(e["u3"][1]))
        assert u1 in u1_set23 and u2 in pyth16_set and u3 in pyth16_set
        seen_23.add((u1, u2, u3))
        aF = p2f(e["a"])
        coeffs = {0: (aF, Fraction(0)), -3: (aF, Fraction(0)),
                  2: cplx_conj(u1), -2: cplx_conj(u2), -4: (u3[0] / 2, -u3[1] / 2)}
        ws = [Fraction(n, w_den23) for n in e["ws_num"]]
        U = exact_L1_upper_bound(coeffs, ws, cos96, sin96, sinc96)
        assert U <= p2f(e["U"])
        val = (GAMMA0 * U - 2 * aF) / c16
        if val > Rj23_obs:
            Rj23_obs = val
    assert len(seen_23) == len(u1_sec23) * len(pyth16) * len(pyth16), "Incomplete (2,3) joint cells"
    assert Rj23_obs <= p2f(sb["R_joint_23"])

    # Tripling direct Re(b(3)) 8-sector algebra + 3 single polynomials (M=192)
    td = p2["tripling_13_dir_uy"]
    c_sec = p2f(td["c_sec"])
    cos_d = p2f(td["cos_delta_lb"])
    sin_2d = p2f(td["sin_2delta_ub"])
    sec8_v = [(p2f(v[0]), p2f(v[1])) for v in td["sec8_v"]]
    assert len(sec8_v) == 8
    verify_pyth_circle(sec8_v, c_sec, "sec8_v")
    assert 4 * (cos_d ** 3) - 3 * cos_d < c_sec
    assert 4 * (cos_d ** 2) * (Fraction(1) - cos_d ** 2) <= sin_2d ** 2
    for k in (0, 1, 2):
        di = td["polys"][str(k)]
        ek = (p2f(di["e_k"][0]), p2f(di["e_k"][1]))
        assert ek[0] ** 2 + ek[1] ** 2 == Fraction(1)
        assert cplx_mul(cplx_mul(ek, ek), ek) == sec8_v[k]
        a0 = p2f(di["a0"])
        cu = p2f(di["cu"])
        ek_c = cplx_conj(ek)
        ek_sq = cplx_mul(ek, ek)
        expected_c = {0: (a0, Fraction(0)), -3: (a0, Fraction(0)), 1: (cu * ek_c[0], cu * ek_c[1]), -2: ek_sq}
        poly_d = di["poly"]
        coeffs = parse_coeffs(poly_d["coeffs"])
        assert coeffs == expected_c
        ws = [Fraction(n, int(poly_d["w_den"])) for n in poly_d["ws_num"]]
        U = exact_L1_upper_bound(coeffs, ws, cos192, sin192, sinc192)
        assert U <= p2f(poly_d["U"])
        assert GAMMA0 * U - 2 * a0 <= p2f(di["rhs_bound"])

    print("  [OK] Pillar 2: ALL Q_4/Q_5 Bernstein, T^2 moments, Delta_res, 147 pairs (incl. all q_red=1), (2,3) joint, & Tripling 8-sector bounds VERIFIED!", flush=True)
    return p2

# =========================================================================
# 2. VERIFY PILLAR 3 & L=1 (cert/pillar3_L1.json)
# =========================================================================

def verify_poly_bank(bank, w_den, cos_t, sin_t, sinc_t):
    parsed = []
    for e in bank:
        coeffs = parse_coeffs(e["coeffs"])
        ws = [Fraction(n, w_den) for n in e["ws"]]
        U = exact_L1_upper_bound(coeffs, ws, cos_t, sin_t, sinc_t)
        U_claim = p2f(e["L1_ub"])
        assert U <= U_claim, f"L1_ub mismatch: {U} > {U_claim}"
        ac = {k: cplx_abs_upper(v[0], v[1]) for k, v in coeffs.items()}
        parsed.append((coeffs, ac, GAMMA0 * U_claim))
    return parsed

def check_linear_kill_Q(poly_entry, centers, radii):
    # centers: dict {k: (cr, ci)}, radii: dict {k: Rk}
    coeffs, ac, rhs = poly_entry
    lb = Fraction(0)
    for k, (tr, ti) in coeffs.items():
        cr, ci = centers.get(k, (Fraction(0), Fraction(0)))
        rk = radii.get(k, Fraction(0))
        lb += (tr * cr - ti * ci) - ac[k] * rk
    return lb > rhs

def verify_pillar3(cert_dir, p2, cos96, sin96, sinc96):
    print("[2/5] Verifying Pillar 3 & L=1 (cert/pillar3_L1.json) in exact Q...", flush=True)
    with open(os.path.join(cert_dir, "pillar3_L1.json")) as f:
        p3 = json.load(f)
    assert p3["beta0"] == [121, 200] and p3["gamma0"] == [200, 121]
    w_den = int(p3["w_den"])
    M_non2_all = p2f(p3["M_non2_all"])
    sb = p2["summary_bounds"]
    assert M_non2_all >= max(p2f(sb["M_non2_gen"]), p2f(sb["M_13"]))

    # (2a) L=1 (non2 + non2)
    l1n = verify_poly_bank([p3["L1_non2"]], w_den, cos96, sin96, sinc96)[0]
    assert set(l1n[0].keys()).issubset({-1, 0, 1, 2})
    assert check_linear_kill_Q(
        l1n,
        {0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0))},
        {-1: M_non2_all, 2: M_non2_all},
    ), "L=1 (non2+non2) kill failed!"

    # (2b) Doubling 4D feasible set in Q_1 x [-1, 1]^2
    d4 = p3["doubling_4d"]
    h16 = Fraction(1, 16)
    h32 = Fraction(1, 32)
    ru16 = p2f(d4["ru16"])
    r32 = p2f(d4["r32"])
    assert ru16 * ru16 >= 2 * h16 * h16
    assert r32 * r32 >= 2 * h32 * h32

    u_all = [(p2f(a), p2f(b)) for a, b in d4["u_all"]]
    v_all = [(p2f(a), p2f(b)) for a, b in d4["v_all"]]
    # Verify u_all covers all h=1/16 boxes in [0,1]^2 with rmin^2 <= P_lim, and v_all covers [-1,1]^2 with rmin^2 <= P_lim!
    u_expected = []
    for ix in range(8):
        for iy in range(8):
            cx = Fraction(2 * ix + 1, 16)
            cy = Fraction(2 * iy + 1, 16)
            dx = max(Fraction(0), abs(cx) - h16)
            dy = max(Fraction(0), abs(cy) - h16)
            if dx * dx + dy * dy <= P_LIM:
                u_expected.append((cx, cy))
    v_expected = []
    for ix in range(-8, 8):
        for iy in range(-8, 8):
            cx = Fraction(2 * ix + 1, 16)
            cy = Fraction(2 * iy + 1, 16)
            dx = max(Fraction(0), abs(cx) - h16)
            dy = max(Fraction(0), abs(cy) - h16)
            if dx * dx + dy * dy <= P_LIM:
                v_expected.append((cx, cy))
    assert set(u_all) == set(u_expected), "u_all does not cover Parseval-alive [0,1]^2"
    assert set(v_all) == set(v_expected), "v_all does not cover Parseval-alive [-1,1]^2"

    bank_u = verify_poly_bank(d4["bank_u"], w_den, cos96, sin96, sinc96)
    bank_v = verify_poly_bank(d4["bank_v"], w_den, cos96, sin96, sinc96)
    bank_uv16 = verify_poly_bank(d4["bank_uv16"], w_den, cos96, sin96, sinc96)
    bank_uv32 = verify_poly_bank(d4["bank_uv32"], w_den, cos96, sin96, sinc96)

    u_surv = []
    for i, (ux, uy) in enumerate(u_all):
        w = d4["wit_u"][i]
        if w == -1:
            u_surv.append((ux, uy))
        else:
            assert set(bank_u[w][0].keys()).issubset({-1, 0, 2})
            assert check_linear_kill_Q(bank_u[w], {0: (Fraction(1), Fraction(0)), 2: (Fraction(1), Fraction(0)), -1: (ux, uy)}, {-1: ru16})
    v_surv = []
    for i, (vx, vy) in enumerate(v_all):
        w = d4["wit_v"][i]
        if w == -1:
            v_surv.append((vx, vy))
        else:
            assert set(bank_v[w][0].keys()).issubset({0, 1, 2})
            assert check_linear_kill_Q(bank_v[w], {0: (Fraction(1), Fraction(0)), 2: (Fraction(1), Fraction(0)), 1: (vx, vy)}, {1: ru16})

    uv16 = []
    for (ux, uy) in u_surv:
        dxu = max(Fraction(0), abs(ux) - h16)
        dyu = max(Fraction(0), abs(uy) - h16)
        r2u = dxu * dxu + dyu * dyu
        for (vx, vy) in v_surv:
            dxv = max(Fraction(0), abs(vx) - h16)
            dyv = max(Fraction(0), abs(vy) - h16)
            if r2u + dxv * dxv + dyv * dyv <= P_LIM:
                uv16.append((ux, uy, vx, vy))
    assert len(uv16) == len(d4["wit_uv16"])
    uv16_surv = []
    for i, (ux, uy, vx, vy) in enumerate(uv16):
        w = d4["wit_uv16"][i]
        if w == -1:
            uv16_surv.append((ux, uy, vx, vy))
        else:
            assert set(bank_uv16[w][0].keys()).issubset({-1, 0, 1, 2})
            assert check_linear_kill_Q(bank_uv16[w], {0: (Fraction(1), Fraction(0)), 2: (Fraction(1), Fraction(0)), -1: (ux, uy), 1: (vx, vy)}, {-1: ru16, 1: ru16})
    assert len(uv16_surv) == int(d4["uv16_surv_count"])

    uv32 = []
    for (ux, uy, vx, vy) in uv16_surv:
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                ux2 = ux + s1 * h32
                uy2 = uy + s2 * h32
                dxu = max(Fraction(0), abs(ux2) - h32)
                dyu = max(Fraction(0), abs(uy2) - h32)
                r2u = dxu * dxu + dyu * dyu
                for s3 in (-1, 1):
                    for s4 in (-1, 1):
                        vx2 = vx + s3 * h32
                        vy2 = vy + s4 * h32
                        dxv = max(Fraction(0), abs(vx2) - h32)
                        dyv = max(Fraction(0), abs(vy2) - h32)
                        if r2u + dxv * dxv + dyv * dyv <= P_LIM:
                            uv32.append((ux2, uy2, vx2, vy2))
    assert len(uv32) == len(d4["wit_uv32"])
    uv32_surv = []
    for i, (ux, uy, vx, vy) in enumerate(uv32):
        w = d4["wit_uv32"][i]
        if w == -1:
            uv32_surv.append((ux, uy, vx, vy))
        else:
            assert set(bank_uv32[w][0].keys()).issubset({-1, 0, 1, 2})
            assert check_linear_kill_Q(bank_uv32[w], {0: (Fraction(1), Fraction(0)), 2: (Fraction(1), Fraction(0)), -1: (ux, uy), 1: (vx, vy)}, {-1: r32, 1: r32})
    assert len(uv32_surv) == int(d4["uv32_surv_count"])

    # Verify exact geometric disc containment of EVERY surviving raw h=1/32 box in fine_q1 & coarse_q1!
    fine_q1 = [tuple(p2f(v) for v in c) for c in d4["fine_q1"]]
    coarse_q1 = [tuple(p2f(v) for v in c) for c in d4["coarse_q1"]]
    box2fine = d4["box2fine"]
    box2coarse = d4["box2coarse"]
    assert len(box2fine) == len(uv32_surv) and len(box2coarse) == len(uv32_surv)
    raw_q1_zu2 = []
    for bi, (ux, uy, vx, vy) in enumerate(uv32_surv):
        zr = ux * vx - uy * vy
        zi = ux * vy + uy * vx
        au = cplx_abs_upper(ux, uy)
        av = cplx_abs_upper(vx, vy)
        Rz = au * r32 + av * r32 + r32 * r32
        u2r = ux * ux - uy * uy
        u2i = 2 * ux * uy
        Ru2 = r32 * (2 * au + r32)
        raw_q1_zu2.append((zr, zi, Rz, u2r, u2i, Ru2))
        fc = fine_q1[box2fine[bi]]
        assert cplx_abs_upper(zr - fc[0], zi - fc[1]) + Rz <= fc[2], f"fine_q1 z containment fail at {bi}"
        assert cplx_abs_upper(u2r - fc[3], u2i - fc[4]) + Ru2 <= fc[5], f"fine_q1 u2 containment fail at {bi}"
        cc = coarse_q1[box2coarse[bi]]
        assert cplx_abs_upper(zr - cc[0], zi - cc[1]) + Rz <= cc[2], f"coarse_q1 z containment fail at {bi}"
        assert cplx_abs_upper(u2r - cc[3], u2i - cc[4]) + Ru2 <= cc[5], f"coarse_q1 u2 containment fail at {bi}"

    # (2c) L=1 (non2 + doubling)
    nd_d = p3["L1_non2_doub"]
    bank_nd = verify_poly_bank(nd_d["bank"], w_den, cos96, sin96, sinc96)
    bank_nd_raw = verify_poly_bank(nd_d["bank_raw"], w_den, cos96, sin96, sinc96)
    wit_nd = nd_d["wit"]
    assert len(wit_nd) == len(fine_q1)
    surv_fine_nd = set()
    for fi, w in enumerate(wit_nd):
        if w == -1:
            surv_fine_nd.add(fi)
        else:
            czr, czi, Rz, cu2r, cu2i, Ru2 = fine_q1[fi]
            assert set(bank_nd[w][0].keys()).issubset({-1, 0, 1, 2, 3})
            assert check_linear_kill_Q(
                bank_nd[w],
                {0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (czr, czi), 3: (cu2r, cu2i)},
                {-1: M_non2_all, 2: Rz, 3: Ru2},
            )
    needed_raw_nd = [bi for bi, fi in enumerate(box2fine) if fi in surv_fine_nd]
    assert set(nd_d["raw_ids"]) == set(needed_raw_nd)
    for bi, w in zip(nd_d["raw_ids"], nd_d["wit_raw"]):
        zr, zi, Rz, u2r, u2i, Ru2 = raw_q1_zu2[bi]
        assert set(bank_nd_raw[w][0].keys()).issubset({-1, 0, 1, 2, 3})
        assert check_linear_kill_Q(
            bank_nd_raw[w],
            {0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (zr, zi), 3: (u2r, u2i)},
            {-1: M_non2_all, 2: Rz, 3: Ru2},
        )

    # (2d) L=1 (doubling + doubling): ALL 463 x 926 = 428,738 pairs!
    dd_d = p3["L1_doub_doub"]
    bank4 = verify_poly_bank(dd_d["bank4"], w_den, cos96, sin96, sinc96)
    bank6 = verify_poly_bank(dd_d["bank6"], w_den, cos96, sin96, sinc96)
    bank_dd_raw = verify_poly_bank(dd_d["bank_raw"], w_den, cos96, sin96, sinc96)
    fine_full = list(fine_q1) + [(a, -b, c, d, -e, f_) for (a, b, c, d, e, f_) in fine_q1]
    nL = len(fine_q1)
    nR = len(fine_full)
    # Build lookup of bank6 kills and raw fallbacks
    surv4_map = {}
    for (i, j, w6) in dd_d["surv4_pairs"]:
        surv4_map[(i, j)] = w6
    fine_to_raw_q1 = [[] for _ in range(nL)]
    for bi, fi in enumerate(box2fine):
        fine_to_raw_q1[fi].append(bi)
    raw_pair_map = {}
    for (biL, biR, conjR, wr) in dd_d["raw_pairs"]:
        raw_pair_map[(biL, biR, bool(conjR))] = wr

    # Check every pair (i, j) in [0..nL-1] x [0..nR-1]:
    # Either killed by some poly in bank4 (if not in surv4_map), OR killed by bank6[w6], OR all raw sub-pairs killed by bank_dd_raw!
    # Fast exact-Q pre-extraction of bank4 for speed (only 24 polys x 428k pairs -> check exact-Q!)
    n_k4 = 0
    n_k6 = 0
    n_kr = 0
    for i in range(nL):
        zLr, zLi, RL, u2Lr, u2Li, Ru2L = fine_q1[i]
        for j in range(nR):
            zRr, zRi, RR, u2Rr, u2Ri, Ru2R = fine_full[j]
            if (i, j) not in surv4_map:
                killed = False
                for p4 in bank4:
                    if check_linear_kill_Q(
                        p4,
                        {-1: (zLr, zLi), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (zRr, zRi)},
                        {-1: RL, 2: RR},
                    ):
                        killed = True
                        break
                assert killed, f"L=1 (doub+doub) pair ({i},{j}) not killed by bank4 and not in surv4_pairs!"
                n_k4 += 1
            else:
                w6 = surv4_map[(i, j)]
                if w6 >= 0:
                    assert check_linear_kill_Q(
                        bank6[w6],
                        {-2: (u2Lr, u2Li), -1: (zLr, zLi), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (zRr, zRi), 3: (u2Rr, u2Ri)},
                        {-2: Ru2L, -1: RL, 2: RR, 3: Ru2R},
                    ), f"L=1 (doub+doub) bank6[{w6}] failed on ({i},{j})"
                    n_k6 += 1
                else:
                    # Must kill every raw pair (biL in fine_to_raw_q1[i], biR in fine_to_raw_q1[j % nL], conjR=(j >= nL))
                    conjR = (j >= nL)
                    j_base = j - nL if conjR else j
                    for biL in fine_to_raw_q1[i]:
                        rL = raw_q1_zu2[biL]
                        for biR in fine_to_raw_q1[j_base]:
                            rR0 = raw_q1_zu2[biR]
                            rR = (rR0[0], -rR0[1], rR0[2], rR0[3], -rR0[4], rR0[5]) if conjR else rR0
                            wr = raw_pair_map[(biL, biR, conjR)]
                            assert check_linear_kill_Q(
                                bank_dd_raw[wr],
                                {-2: (rL[3], rL[4]), -1: (rL[0], rL[1]), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (rR[0], rR[1]), 3: (rR[3], rR[4])},
                                {-2: rL[5], -1: rL[2], 2: rR[2], 3: rR[5]},
                            ), f"L=1 (doub+doub) raw fallback failed on ({biL},{biR},{conjR})"
                            n_kr += 1
    print(f"  [OK] Pillar 3 & L=1: Doubling 4D ({len(uv32_surv)} raw -> {nL} fine, {len(coarse_q1)} coarse) & ALL {nL*nR} L=1 pairs VERIFIED (k4={n_k4}, k6={n_k6}, raw={n_kr})!", flush=True)
    return p3, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv

# =========================================================================
# 3. VERIFY PILLAR 4: L=2 (cert/pillar4_L2.json)
# =========================================================================

def verify_2jump_Q(wc_r, wc_i, rw_F, cR_F, rR_F, cL_F, rL_F, K, t1_F, t2_F, U1_F, U2_F):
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
    return lb > GAMMA0 * (U1_F + U2_F)

K_4J = 5
KS_4J = [
    list(range(-K_4J, K_4J + 1)),
    list(range(-(K_4J - 1), K_4J + 2)),
    list(range(-4, K_4J)),
    list(range(-(K_4J - 3), 7)),
]
KS_4J_SET = [set(k) for k in KS_4J]

FIXED_EXPS_4J = {
    3: [(0, 0, (0, 0, 0)), (1, 1, (0, 0, 0)), (2, -1, (0, 2, 0)), (3, 3, (0, 0, 2))],
    4: [(0, 1, (0, 0, 0)), (1, 2, (1, 0, 0)),                     (3, 4, (1, 0, 3))],
    2: [(0, -1, (1, 0, 0)), (1, 0, (0, 0, 0)), (2, -2, (1, 3, 0))],
    6: [(0, 3, (0, 2, 0)), (1, 4, (3, 2, 0)),                     (3, 6, (3, 2, 5))],
    0: [(0, -3, (3, 0, 2)), (1, -2, (0, 0, 2)), (2, -4, (3, 5, 2))],
}
FIXED_BY_EXP_4J = {}
for _n4, _lst4 in FIXED_EXPS_4J.items():
    for (_r4, _j4, _ex4) in _lst4:
        if _j4 in KS_4J_SET[_r4]:
            FIXED_BY_EXP_4J.setdefault(_ex4, []).append((_r4, _j4))

UNKNOWN_SPECS_4J = []
for _n4 in range(3 - K_4J, 3 + K_4J + 1):
    if _n4 in (0, 2, 3, 4, 6):
        continue
    if _n4 == 5:
        _apps = [(2, 1, (0, 0, 0)), (0, 2, (0, 0, 0)), (1, 3, (2, 0, 0)), (3, 5, (2, 0, 4))]
        _tag = "vR"
    elif _n4 == 1:
        _apps = [(3, 1, (0, 0, 0)), (1, -1, (0, 0, 0)), (0, -2, (2, 0, 0)), (2, -3, (2, 4, 0))]
        _tag = "vL"
    elif _n4 == 7:
        _apps = [(2, 3, (0, 0, 0)), (0, 4, (0, 2, 0)), (1, 5, (4, 2, 0)), (3, 7, (4, 2, 6))]
        _tag = "b32R"
    elif _n4 == 8:
        _apps = [(2, 4, (0, 0, 0)), (0, 5, (0, 3, 0)), (1, 6, (5, 3, 0)), (3, 8, (5, 3, 7))]
        _tag = "b21R"
    elif _n4 == -1:
        _apps = [(3, -1, (0, 0, 0)), (1, -3, (0, 0, 2)), (0, -4, (4, 0, 2)), (2, -5, (4, 6, 2))]
        _tag = "b32L"
    elif _n4 == -2:
        _apps = [(3, -2, (0, 0, 0)), (1, -4, (0, 0, 3)), (0, -5, (5, 0, 3)), (2, -6, (5, 7, 3))]
        _tag = "b21L"
    else:
        raise AssertionError(f"Unexpected 4-jump harmonic n={_n4}")
    UNKNOWN_SPECS_4J.append((_tag, [(r, j, ex) for (r, j, ex) in _apps if j in KS_4J_SET[r]]))

ALL_EXPS_4J = sorted(
    set(FIXED_BY_EXP_4J.keys())
    | {ex for (_, apps) in UNKNOWN_SPECS_4J for (_, _, ex) in apps}
)

def mul_disc_4j_Q(ar, ai, Ra, br, bi, Rb):
    cr = ar * br - ai * bi
    ci = ar * bi + ai * br
    R = cplx_abs_upper(ar, ai) * Rb + cplx_abs_upper(br, bi) * Ra + Ra * Rb
    return (cr, ci, R)

_POW_DISC_CACHE = {}

def pow_discs_4j_Q(zr, zi, Rz, max_k):
    key = (zr, zi, Rz, max_k)
    res = _POW_DISC_CACHE.get(key)
    if res is not None:
        return res
    p = {0: (Fraction(1), Fraction(0), Fraction(0)), 1: (zr, zi, Rz)}
    for k in range(2, max_k + 1):
        p[k] = mul_disc_4j_Q(*p[k - 1], zr, zi, Rz)
    _POW_DISC_CACHE[key] = p
    return p

def u_box_polar_Q(ux, uy, hu, beta_m12_F):
    dx_min = max(Fraction(0), abs(ux) - hu)
    dy_min = max(Fraction(0), abs(uy) - hu)
    rmin_sq = dx_min * dx_min + dy_min * dy_min
    if rmin_sq > beta_m12_F * beta_m12_F:
        return None
    ru = rat_upper_sqrt(Fraction(2) * hu * hu)
    r_lo = rat_lower_sqrt(rmin_sq)
    dx_max = abs(ux) + hu
    dy_max = abs(uy) + hu
    r_hi = min(beta_m12_F, rat_upper_sqrt(dx_max * dx_max + dy_max * dy_max))
    v_max = rat_upper_sqrt(max(Fraction(0), P_LIM - rmin_sq))
    if r_lo > 0:
        uc_sq = ux * ux + uy * uy
        s_lo = rat_lower_sqrt(uc_sq)
        s_hi = rat_upper_sqrt(uc_sq)
        rs_lo = rat_lower_sqrt(r_lo * s_lo)
        if rs_lo > 0 and s_hi > 0:
            ec = (ux / s_hi, uy / s_hi)
            de = ru / rs_lo + (s_hi - s_lo) / s_hi
        else:
            ec = (Fraction(0), Fraction(0))
            de = Fraction(1)
    else:
        ec = (Fraction(0), Fraction(0))
        de = Fraction(1)
    return {"ux": ux, "uy": uy, "hu": hu, "ru": ru, "r_lo": r_lo, "r_hi": r_hi, "v_max": v_max, "ec": ec, "de": de}

def verify_4jump_Q(wc_r, wc_i, rw_F, uR_p, uL_p, wit_entry, beta_32_F, beta_21_F):
    ts_F, Us_F, p2_02, p3_02, fix_pre, unk_abs = wit_entry
    z0 = (Fraction(0), Fraction(0))
    for (sr, si, abs_s), Ur, up in ((p2_02, Us_F[2], uR_p), (p3_02, Us_F[3], uL_p)):
        ecr, eci = up["ec"]
        if (sr * ecr - si * eci) + abs_s * up["de"] > GAMMA0 * Ur:
            return False

    wp = pow_discs_4j_Q(wc_r, wc_i, rw_F, K_4J + 3)
    uRp = pow_discs_4j_Q(uR_p["ux"], uR_p["uy"], uR_p["ru"], K_4J + 4)
    uLp = pow_discs_4j_Q(uL_p["ux"], uL_p["uy"], uL_p["ru"], K_4J + 4)

    mon = {}
    for ex in ALL_EXPS_4J:
        pw, puR, puL = ex
        cr, ci, rad = wp[pw]
        if puR > 0:
            cr, ci, rad = mul_disc_4j_Q(cr, ci, rad, *uRp[puR])
        if puL > 0:
            cr, ci, rad = mul_disc_4j_Q(cr, ci, rad, *uLp[puL])
        mon[ex] = (cr, ci, rad)

    lb = Fraction(0)
    for (sr, si, abs_s), up in ((p2_02, uR_p), (p3_02, uL_p)):
        ecr, eci = up["ec"]
        lb += up["r_hi"] * ((sr * ecr - si * eci) - abs_s * up["de"])

    for ex, (sr, si, abs_s) in fix_pre:
        cr, ci, rad = mon[ex]
        lb += (sr * cr - si * ci)
        if rad > 0:
            lb -= abs_s * rad

    bnds = {
        "vR": uR_p["r_hi"] * uR_p["v_max"],
        "vL": uL_p["r_hi"] * uL_p["v_max"],
        "b32R": uR_p["r_hi"] * beta_32_F,
        "b32L": uL_p["r_hi"] * beta_32_F,
        "b21R": uR_p["r_hi"] * beta_21_F,
        "b21L": uL_p["r_hi"] * beta_21_F,
    }
    for tag, apps in UNKNOWN_SPECS_4J:
        fac_b = bnds[tag]
        sr, si = Fraction(0), Fraction(0)
        for (r, j, ex) in apps:
            tr, ti = ts_F[r].get(j, z0)
            if tr == 0 and ti == 0:
                continue
            cr, ci, rad = mon[ex]
            sr += tr * cr - ti * ci
            si += tr * ci + ti * cr
            if rad > 0:
                lb -= fac_b * unk_abs[(r, j)] * rad
        if sr != 0 or si != 0:
            lb -= fac_b * cplx_abs_upper(sr, si)

    rhs = GAMMA0 * (Us_F[0] + Us_F[1] + uR_p["r_hi"] * Us_F[2] + uL_p["r_hi"] * Us_F[3])
    return lb > rhs

FIXED_EXPS_3J = {
    3: [(0, 0, (0, 0)), (1, 1, (0, 0)), (2, -1, (0, 2))],
    4: [(0, 1, (0, 0)), (1, 2, (1, 0))],
    2: [(0, -1, (1, 0)), (1, 0, (0, 0)), (2, -2, (1, 3))],
    6: [(0, 3, (0, 2)), (1, 4, (3, 2))],
}
FIXED_BY_EXP_3J = {}
for _n3, _lst3 in FIXED_EXPS_3J.items():
    for (_r3, _j3, _ex3) in _lst3:
        FIXED_BY_EXP_3J.setdefault(_ex3, []).append((_r3, _j3))

RIGHT_UNKS_3J = [
    ("vR",   [(2, 1, (0, 0)), (0, 2, (0, 0)), (1, 3, (2, 0))]),
    ("b32R", [(2, 3, (0, 0)), (0, 4, (0, 2)), (1, 5, (4, 2))]),
    ("b21R", [(2, 4, (0, 0)), (0, 5, (0, 3)), (1, 6, (5, 3))]),
]
LEFT_UNKS_3J = [
    (2, [(1, -1, (0, 0)), (0, -2, (2, 0)), (2, -3, (2, 4))]),
    (3, [(1, -2, (0, 0)), (0, -3, (3, 0)), (2, -4, (3, 5))]),
    (4, [(1, -3, (0, 0)), (0, -4, (4, 0))]),
    (5, [(1, -4, (0, 0)), (0, -5, (5, 0))]),
]
ALL_EXPS_3J = sorted(
    set(FIXED_BY_EXP_3J.keys())
    | {ex for (_, apps) in RIGHT_UNKS_3J for (_, _, ex) in apps}
    | {ex for (_, apps) in LEFT_UNKS_3J for (_, _, ex) in apps}
)

def verify_3jump_Q(wc_r, wc_i, rw_F, uR_p, cL_F, rL_F, ts_F, Us_F, beta_32_F, beta_21_F):
    z0 = (Fraction(0), Fraction(0))
    t0r, t0i = ts_F[2].get(0, z0)
    t2r, t2i = ts_F[2].get(2, z0)
    s2r, s2i = t0r + t2r, t0i + t2i
    ecr, eci = uR_p["ec"]
    if (s2r * ecr - s2i * eci) + cplx_abs_upper(s2r, s2i) * uR_p["de"] > GAMMA0 * Us_F[2]:
        return False
    wp = pow_discs_4j_Q(wc_r, wc_i, rw_F, 6)
    uRp = pow_discs_4j_Q(uR_p["ux"], uR_p["uy"], uR_p["ru"], 6)
    mon = {}
    for ex in ALL_EXPS_3J:
        pw, puR = ex
        cr, ci, rad = wp[pw]
        if puR > 0:
            cr, ci, rad = mul_disc_4j_Q(cr, ci, rad, *uRp[puR])
        mon[ex] = (cr, ci, rad)
    lb = uR_p["r_hi"] * ((s2r * ecr - s2i * eci) - cplx_abs_upper(s2r, s2i) * uR_p["de"])
    for ex, rj_list in FIXED_BY_EXP_3J.items():
        cr, ci, rad = mon[ex]
        sr, si = Fraction(0), Fraction(0)
        for (r, j) in rj_list:
            tr, ti = ts_F[r].get(j, z0)
            sr += tr; si += ti
        lb += (sr * cr - si * ci)
        if rad > 0:
            lb -= cplx_abs_upper(sr, si) * rad
    bnds = {
        "vR": uR_p["r_hi"] * uR_p["v_max"],
        "b32R": uR_p["r_hi"] * beta_32_F,
        "b21R": uR_p["r_hi"] * beta_21_F,
    }
    for tag, apps in RIGHT_UNKS_3J:
        fac_b = bnds[tag]
        sr, si = Fraction(0), Fraction(0)
        for (r, j, ex) in apps:
            tr, ti = ts_F[r].get(j, z0)
            cr, ci, rad = mon[ex]
            sr += tr * cr - ti * ci
            si += tr * ci + ti * cr
            if rad > 0:
                lb -= fac_b * cplx_abs_upper(tr, ti) * rad
        lb -= fac_b * cplx_abs_upper(sr, si)
    for k, apps in LEFT_UNKS_3J:
        cLr, cLi = cL_F.get(k, z0)
        rLk = rL_F[k]
        abs_bL = cplx_abs_upper(cLr, cLi) + rLk
        sr, si = Fraction(0), Fraction(0)
        for (r, j, ex) in apps:
            tr, ti = ts_F[r].get(j, z0)
            cr, ci, rad = mon[ex]
            sr += tr * cr - ti * ci
            si += tr * ci + ti * cr
            if rad > 0:
                lb -= abs_bL * cplx_abs_upper(tr, ti) * rad
        lb += (sr * cLr - si * cLi) - cplx_abs_upper(sr, si) * rLk
    rhs = GAMMA0 * (Us_F[0] + Us_F[1] + uR_p["r_hi"] * Us_F[2])
    return lb > rhs

def verify_pillar4(cert_dir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192):
    print("[3/5] Verifying Pillar 4: L=2 (cert/pillar4_L2.json) in exact Q...", flush=True)
    p4 = load_cert_json(cert_dir, "pillar4_L2.json")
    assert p4["beta0"] == [121, 200] and p4["gamma0"] == [200, 121]
    assert p4["M_trig_mid3"] == 96 and p4["M_trig_2j"] == 192 and p4["D_trig"] == D_TRIG

    # (3a) Verify Mid3 bank + upper half-plane quadtree coverage of [-1, 1] x [0, 1]
    w_den_m3 = int(p4["w_den_mid3"])
    mid3_bank = []
    for m in p4["mid3_bank"]:
        ux, uy = p2f(m["ux"]), p2f(m["uy"])
        assert ux * ux + uy * uy == Fraction(1)
        cF = p2f(m["c"])
        coeffs = {0: (Fraction(1), Fraction(0)), 1: (cF, Fraction(0)), -1: (cF * ux, -cF * uy)}
        ws = [Fraction(n, w_den_m3) for n in m["ws_num"]]
        U = exact_L1_upper_bound(coeffs, ws, cos96, sin96, sinc96)
        U_claim = p2f(m["U"])
        assert U <= U_claim
        mid3_bank.append((ux, uy, cF, GAMMA0 * U_claim))

    def verify_box_dead_mid3(cx, cy, h, kind, mid_id):
        dx_min = max(Fraction(0), abs(cx) - h)
        dy_min = max(Fraction(0), abs(cy) - h)
        rmin_sq = dx_min * dx_min + dy_min * dy_min
        if kind == "parseval":
            assert rmin_sq > P_LIM, f"False parseval kill at ({cx},{cy},h={h})"
        else:
            assert kind == "mid3" and rmin_sq > 0
            ux, uy, cF, rhs = mid3_bank[mid_id]
            dx_max = abs(cx) + h
            dy_max = abs(cy) + h
            rmax_sq = dx_max * dx_max + dy_max * dy_max
            sr_min = rat_lower_sqrt(rmin_sq)
            sr_max = rat_upper_sqrt(rmax_sq)
            lre = ux * cx + uy * cy - h * (abs(ux) + abs(uy))
            ratio = lre / sr_max if lre >= 0 else lre / sr_min
            assert Fraction(1) + cF * sr_min + cF * ratio > rhs, f"False mid3 kill at ({cx},{cy},h={h})"

    all_q_boxes = []
    for d in p4["quad_dead"]:
        cx, cy, h = p2f(d["cx"]), p2f(d["cy"]), p2f(d["h"])
        verify_box_dead_mid3(cx, cy, h, d["kind"], d["mid3_id"])
        all_q_boxes.append((cx, cy, h))
    alive_nd = [(p2f(b["cx"]), p2f(b["cy"]), p2f(b["h"])) for b in p4["nd_box_certs"]]
    alive_db = [(p2f(b["cx"]), p2f(b["cy"]), p2f(b["h"])) for b in p4["doub_box_certs"]]
    assert alive_nd == alive_db, "ND and Doubling alive box lists differ!"
    check_quadtree_coverage(all_q_boxes + alive_nd, Fraction(-1), Fraction(1), Fraction(0), Fraction(1), "Pillar4_upper_half")

    # (3b) Verify EVERY profile's exact mathematical soundness from Pillar 2!
    sb = p2["summary_bounds"]
    beta_F = p2f(sb["beta_max"])
    Suv_gen_F = p2f(sb["S_uv_gen"])
    M_gen_F = p2f(sb["M_non2_gen"])
    M_2314_F = p2f(sb["M_2314"])
    b3_main_F = p2f(sb["b3_main"])
    b3_2314_F = p2f(sb["b3_2314"])
    b3_14_F = p2f(sb["b3_14"])
    b4_std_F = p2f(sb["b4_std"])
    b4_2314_F = p2f(sb["b4_2314"])
    u13_F = p2f(sb["u_13"])
    Suv13_F = p2f(sb["Suv_13"])
    M13_F = p2f(sb["M_13"])
    S2uy13_F = p2f(sb["S2uy_13"])
    b3_13_F = p2f(sb["b3_13"])
    b4_13_F = p2f(sb["b4_13"])
    Rj13_F = p2f(sb["R_joint_13"])
    Rj23_F = p2f(sb["R_joint_23"])

    pr_params = p4["params"]
    uG = p2f(pr_params["uG"])
    z_23 = p2f(pr_params["z_23"])
    b3_23_hi = p2f(pr_params["b3_23_hi"])
    z_13 = p2f(pr_params["z_13"])
    u_t1 = p2f(pr_params["u_t1"])
    u_t2a = p2f(pr_params["u_t2a"])
    u_t2 = p2f(pr_params["u_t2"])
    u_t3 = p2f(pr_params["u_t3"])
    u_lo0 = p2f(pr_params["u_lo0"])
    u_lo1 = p2f(pr_params["u_lo1"])
    u_lo2 = p2f(pr_params["u_lo2"])
    b3_TloA0 = p2f(pr_params["b3_TloA0"])
    b3_TloA1 = p2f(pr_params["b3_TloA1"])
    b3_Th1 = p2f(pr_params["b3_Th1"])
    b3_Th2a = p2f(pr_params["b3_Th2a"])
    b3_Th2b = p2f(pr_params["b3_Th2b"])
    b3_Th3 = p2f(pr_params["b3_Th3"])

    # Verify cubic Bernstein caps B - 2*(R*u^2 - u^3 - z*u) >= 0 on [a, b]!
    def verify_cubic_b3(R_F, z_F, a_F, b_F, B_F, lbl):
        poly = [B_F, 2 * z_F, -2 * R_F, Fraction(2)]
        for i in range(4):
            lo = a_F + (b_F - a_F) * Fraction(i, 4)
            hi = a_F + (b_F - a_F) * Fraction(i + 1, 4)
            assert min(bernstein_on_interval(poly, lo, hi)) >= 0, f"Cubic Bernstein fail: {lbl}"

    verify_cubic_b3(Rj23_F, z_23, Fraction(0), Fraction(1), b3_23_hi, "b3_23_hi")
    verify_cubic_b3(Rj13_F, z_13, Fraction(0), u_t1, b3_Th1, "b3_Th1")
    verify_cubic_b3(Rj13_F, z_13, u_t1, u_t2a, b3_Th2a, "b3_Th2a")
    verify_cubic_b3(Rj13_F, z_13, u_t2a, u_t2, b3_Th2b, "b3_Th2b")
    verify_cubic_b3(Rj13_F, z_13, u_t2, u_t3, b3_Th3, "b3_Th3")
    assert uG >= Suv_gen_F / 2 and u_t2 >= Suv13_F / 2 and u_t3 >= Suv13_F / 2
    assert u_lo0 <= S2uy13_F / 3 and u_lo1 <= S2uy13_F / 3
    assert b3_TloA0 >= u_lo0 * u_lo0 * (S2uy13_F - 2 * u_lo0)
    assert b3_TloA1 >= u_lo1 * u_lo1 * (S2uy13_F - 2 * u_lo1)

    # Parse all profiles and check EXACT geometric soundness of every profile and every split!
    profs = {}
    children_map = {}
    for pname, pd in p4["profiles"].items():
        c_d = {int(k): (p2f(v[0]), p2f(v[1])) for k, v in pd["c"].items()}
        r_d = {int(k): p2f(v) for k, v in pd["r"].items()}
        profs[pname] = (c_d, r_d)
        children_map[pname] = list(pd["children"])

    def assert_disc_covers_zero(pname, r2, r3, r4, r5):
        c_d, r_d = profs[pname]
        for k, req in ((2, r2), (3, r3), (4, r4), (5, r5)):
            assert c_d[k] == (Fraction(0), Fraction(0)) and r_d[k] >= req, f"Profile {pname} k={k} too small"

    # Verify exact hierarchy & caps
    assert children_map["ANY_ND"] == ["G_std", "G_2314", "T_lo", "T_hi"]
    assert_disc_covers_zero("ANY_ND", M_gen_F, b3_13_F, b4_13_F, beta_F ** 4)
    assert children_map["G_std"] == ["GenA", "GenB"]
    assert_disc_covers_zero("G_std", M_gen_F, b3_main_F, b4_std_F, beta_F ** 4)
    assert_disc_covers_zero("GenA", M_gen_F, b3_main_F, b4_std_F, uG ** 4)
    assert_disc_covers_zero("GenB", uG * (Suv_gen_F - uG), b3_main_F, b4_std_F, beta_F ** 4)
    assert children_map["G_2314"] == ["P14", "P23_lo", "P23_hi"]
    assert_disc_covers_zero("G_2314", M_2314_F, b3_2314_F, b4_2314_F, beta_F ** 4)
    assert_disc_covers_zero("P14", M_2314_F, b3_14_F, b4_2314_F, beta_F ** 4)
    assert_disc_covers_zero("P23_lo", z_23, b3_2314_F, b4_2314_F, beta_F ** 4)
    assert_disc_covers_zero("P23_hi", M_2314_F, b3_23_hi, b4_2314_F, beta_F ** 4)
    assert children_map["T_lo"] == ["T_loA0", "T_loA1", "T_loB1", "T_loB2"]
    assert_disc_covers_zero("T_lo", z_13, b3_13_F, b4_13_F, (u13_F ** 4) * beta_F)
    assert_disc_covers_zero("T_loA0", z_13, b3_TloA0, u_lo0 ** 3, (u_lo0 ** 4) * beta_F)
    assert children_map["T_hi"] == ["T_h1", "T_h2a", "T_h2b", "T_h3", "T_h4"]
    assert_disc_covers_zero("T_hi", M13_F, b3_13_F, b4_13_F, (u13_F ** 4) * beta_F)
    assert_disc_covers_zero("T_h1", M13_F, b3_Th1, u_t1 ** 3, (u_t1 ** 4) * beta_F)

    td = p2["tripling_13_dir_uy"]
    c_sec = p2f(td["c_sec"])
    cos_d = p2f(td["cos_delta_lb"])
    sin_2d = p2f(td["sin_2delta_ub"])
    sec8_v = [(p2f(v[0]), p2f(v[1])) for v in td["sec8_v"]]

    t_tier_specs = [
        ("T_loA1", u_lo0, u_lo1, z_13,                 b3_TloA1, u_lo1 ** 3, (u_lo1 ** 4) * beta_F),
        ("T_loB1", u_lo1, u_lo2, z_13,                 b3_13_F,  u_lo2 ** 3, (u_lo2 ** 4) * beta_F),
        ("T_loB2", u_lo2, u13_F, z_13,                 b3_13_F,  b4_13_F,    (u13_F ** 4) * beta_F),
        ("T_h2a",  u_t1,  u_t2a, M13_F,                b3_Th2a,  u_t2a ** 3, (u_t2a ** 4) * beta_F),
        ("T_h2b",  u_t2a, u_t2,  M13_F,                b3_Th2b,  u_t2 ** 3,  (u_t2 ** 4) * beta_F),
        ("T_h3",   u_t2,  u_t3,  u_t2*(Suv13_F-u_t2),  b3_Th3,   u_t3 ** 3,  (u_t3 ** 4) * beta_F),
        ("T_h4",   u_t3,  u13_F, u_t3*(Suv13_F-u_t3),  b3_13_F,  b4_13_F,    (u13_F ** 4) * beta_F),
    ]
    for tname, a_F, b_F, r2_F, r3_F, r4_F, r5_F in t_tier_specs:
        assert_disc_covers_zero(tname, r2_F, r3_F, r4_F, r5_F)
        assert children_map[tname] == [f"{tname}_s{k}" for k in range(8)]
        r1_F = a_F ** 3
        r2c_F = b_F ** 3
        for k in range(8):
            sn = f"{tname}_s{k}"
            cs, rs = profs[sn]
            assert cs[2] == (Fraction(0), Fraction(0)) and rs[2] >= r2_F
            assert cs[3] == (Fraction(0), Fraction(0)) and rs[3] >= r3_F
            assert cs[5] == (Fraction(0), Fraction(0)) and rs[5] >= r5_F
            # Verify annulus sector disc containment: c4 = c0*vk, rs[4]^2 >= max(r1^2 - 2*c0*r1*c_sec + c0^2, r2^2 - 2*c0*r2*c_sec + c0^2)
            vx, vy = sec8_v[k]
            c4x, c4y = cs[4]
            c0_F = c4x * vx + c4y * vy
            assert c4x == c0_F * vx and c4y == c0_F * vy and c0_F >= 0
            sq1 = r1_F * r1_F - 2 * c0_F * r1_F * c_sec + c0_F * c0_F
            sq2 = r2c_F * r2c_F - 2 * c0_F * r2c_F * c_sec + c0_F * c0_F
            assert rs[4] * rs[4] >= max(sq1, sq2), f"Annulus disc fail on {sn}"
            if k not in (3, 4, 5):
                assert children_map[sn] == [f"{sn}_p", f"{sn}_m"]
                k_sym = k if k <= 2 else (8 - k)
                di = td["polys"][str(k_sym)]
                ry_ub = max(Fraction(0), p2f(di["rhs_bound"]) - p2f(di["cu"]) * a_F * cos_d)
                X_real = b_F * b_F * ry_ub + sin_2d * r3_F
                # Verify upper & lower truncated b(3) discs cover {x^2+y^2<=r3^2, x<=X_real, y>=0 / y<=0}
                for sgn_lbl, sgn in (("p", 1), ("m", -1)):
                    sub_c, sub_r = profs[f"{sn}_{sgn_lbl}"]
                    assert sub_c[4] == cs[4] and sub_r[4] >= rs[4] and sub_r[2] >= r2_F and sub_r[5] >= r5_F
                    cx3, cy3 = sub_c[3]
                    cy_abs = sgn * cy3
                    assert cy_abs >= 0
                    d1 = (-r3_F - cx3) ** 2 + cy_abs ** 2
                    d2 = (X_real - cx3) ** 2 + cy_abs ** 2
                    if X_real >= r3_F:
                        d3 = d2
                    else:
                        yX_sq = r3_F * r3_F - X_real * X_real
                        yX_lo = rat_lower_sqrt(yX_sq)
                        yX_hi = rat_upper_sqrt(yX_sq)
                        d3 = (X_real - cx3) ** 2 + max((yX_lo - cy_abs) ** 2, (yX_hi - cy_abs) ** 2)
                    d_top = cx3 ** 2 + (r3_F - cy_abs) ** 2
                    assert sub_r[3] * sub_r[3] >= max(d1, d2, d3, d_top), f"Trunc b3 disc fail on {sn}_{sgn_lbl}"
                # Verify optional 2-rectangle split of lower half {x in [-r3, X_real], y in [-r3, 0]}
                assert children_map[f"{sn}_m"] == [f"{sn}_mL", f"{sn}_mR"]
                cL, rL = profs[f"{sn}_mL"]
                cR, rR = profs[f"{sn}_mR"]
                xm = (X_real - r3_F) / 2
                for (c_rect, r_rect, xlo, xhi) in ((cL, rL, -r3_F, xm), (cR, rR, xm, X_real)):
                    assert c_rect[4] == cs[4] and r_rect[4] >= rs[4]
                    rx, ry = c_rect[3]
                    for px in (xlo, xhi):
                        for py in (-r3_F, Fraction(0)):
                            assert (px - rx) ** 2 + (py - ry) ** 2 <= r_rect[3] ** 2

    # (3c) Recompute exact M=192 L^1 bounds for EVERY witness in bank_2j!
    bank_2j = []
    for e in p4["bank_2j"]:
        K = int(e["K"])
        t1_c = parse_coeffs(e["T1"]["coeffs"])
        t2_c = parse_coeffs(e["T2"]["coeffs"])
        assert all(-K <= k <= K for k in t1_c.keys())
        assert all(-(K - 1) <= k <= K + 1 for k in t2_c.keys())
        ws1 = [Fraction(n, int(e["T1"]["w_den"])) for n in e["T1"]["ws_num"]]
        ws2 = [Fraction(n, int(e["T2"]["w_den"])) for n in e["T2"]["ws_num"]]
        U1 = exact_L1_upper_bound(t1_c, ws1, cos192, sin192, sinc192)
        U2 = exact_L1_upper_bound(t2_c, ws2, cos192, sin192, sinc192)
        assert U1 <= p2f(e["T1"]["U"]) and U2 <= p2f(e["T2"]["U"])
        bank_2j.append((K, t1_c, t2_c, p2f(e["T1"]["U"]), p2f(e["T2"]["U"])))

    z0_4j = (Fraction(0), Fraction(0))
    bank_4j = []
    for e in p4.get("bank_4j", []):
        ts_e = []
        Us_e = []
        for r in range(4):
            tr_d = e[f"T{r}"]
            tc = parse_coeffs(tr_d["coeffs"])
            assert set(tc.keys()).issubset(KS_4J_SET[r]), f"bank_4j T{r} harmonic out of range"
            ws_r = [Fraction(n, int(tr_d["w_den"])) for n in tr_d["ws_num"]]
            Ur = exact_L1_upper_bound(tc, ws_r, cos192, sin192, sinc192)
            Uc = p2f(tr_d["U"])
            assert Ur <= Uc, f"bank_4j T{r} L1_ub mismatch: {Ur} > {Uc}"
            ts_e.append(tc)
            Us_e.append(Uc)
        s2r = ts_e[2].get(0, z0_4j)[0] + ts_e[2].get(2, z0_4j)[0]
        s2i = ts_e[2].get(0, z0_4j)[1] + ts_e[2].get(2, z0_4j)[1]
        p2_02 = (s2r, s2i, cplx_abs_upper(s2r, s2i))
        s3r = ts_e[3].get(0, z0_4j)[0] + ts_e[3].get(2, z0_4j)[0]
        s3i = ts_e[3].get(0, z0_4j)[1] + ts_e[3].get(2, z0_4j)[1]
        p3_02 = (s3r, s3i, cplx_abs_upper(s3r, s3i))
        fix_pre = []
        for ex, rj_list in FIXED_BY_EXP_4J.items():
            sr, si = Fraction(0), Fraction(0)
            for (r, j) in rj_list:
                tr, ti = ts_e[r].get(j, z0_4j)
                sr += tr; si += ti
            if sr != 0 or si != 0:
                fix_pre.append((ex, (sr, si, cplx_abs_upper(sr, si))))
        unk_abs = {}
        for _, apps in UNKNOWN_SPECS_4J:
            for (r, j, _) in apps:
                if (r, j) not in unk_abs:
                    tr, ti = ts_e[r].get(j, z0_4j)
                    unk_abs[(r, j)] = cplx_abs_upper(tr, ti) if (tr != 0 or ti != 0) else Fraction(0)
        bank_4j.append((ts_e, Us_e, p2_02, p3_02, fix_pre, unk_abs))

    bank_3j = []
    for e in p4.get("bank_3j", []):
        ts_e = []
        Us_e = []
        for r in range(3):
            tr_d = e[f"T{r}"]
            tc = parse_coeffs(tr_d["coeffs"])
            assert set(tc.keys()).issubset(KS_4J_SET[r]), f"bank_3j T{r} harmonic out of range"
            ws_r = [Fraction(n, int(tr_d["w_den"])) for n in tr_d["ws_num"]]
            Ur = exact_L1_upper_bound(tc, ws_r, cos192, sin192, sinc192)
            Uc = p2f(tr_d["U"])
            assert Ur <= Uc, f"bank_3j T{r} L1_ub mismatch: {Ur} > {Uc}"
            ts_e.append(tc)
            Us_e.append(Uc)
        bank_3j.append((ts_e, Us_e))
    print(f"    Verified {len(bank_2j)} 2-jump, {len(bank_3j)} 3-jump, {len(bank_4j)} 4-jump M=192 witnesses...", flush=True)

    # (3d) Verify ALL ND + ND box certificate trees!
    nd_leaves = 0
    def check_nd_tree(cx, cy, h, pR, pL, node):
        nonlocal nd_leaves
        tp = node["type"]
        if tp == "leaf":
            assert node["pR"] == pR and node["pL"] == pL
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            rw = rat_upper_sqrt(Fraction(2) * h * h)
            cR, rR = profs[pR]
            cL, rL = profs[pL]
            assert verify_2jump_Q(cx, cy, rw, cR, rR, cL, rL, K, t1, t2, U1, U2), f"ND leaf fail ({pR},{pL}) at ({cx},{cy},h={h})"
            nd_leaves += 1
        elif tp == "split_box":
            h2 = h / 2
            expected_kids = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen_kids = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen_kids.add((bx, by, bh))
                if kd["kind"] == "sub":
                    check_nd_tree(bx, by, bh, pR, pL, kd["tree"])
                else:
                    verify_box_dead_mid3(bx, by, bh, kd["kind"], kd["mid3_id"])
            assert seen_kids == expected_kids, "Incomplete split_box in ND tree"
        elif tp == "split_R":
            assert node["pR"] == pR and node["pL"] == pL
            chs = children_map[pR]
            assert len(chs) > 0 and len(node["subs"]) == len(chs)
            for ch, sub in zip(chs, node["subs"]):
                check_nd_tree(cx, cy, h, ch, pL, sub)
        elif tp == "split_L":
            assert node["pR"] == pR and node["pL"] == pL
            chs = children_map[pL]
            assert len(chs) > 0 and len(node["subs"]) == len(chs)
            for ch, sub in zip(chs, node["subs"]):
                check_nd_tree(cx, cy, h, pR, ch, sub)
        else:
            raise AssertionError(f"Unknown ND node type {tp}")

    for b in p4["nd_box_certs"]:
        check_nd_tree(p2f(b["cx"]), p2f(b["cy"]), p2f(b["h"]), "ANY_ND", "ANY_ND", b["tree"])

    # (3e) Verify ALL ANY-LEFT + DOUBLING-RIGHT box certificate trees!
    n_cq1 = len(coarse_q1)
    n_fq1 = len(fine_q1)
    n_rq1 = len(raw_q1_zu2)
    coarse_full = list(coarse_q1) + [(a, -b, c, d, -e, f_) for (a, b, c, d, e, f_) in coarse_q1]
    fine_full = list(fine_q1) + [(a, -b, c, d, -e, f_) for (a, b, c, d, e, f_) in fine_q1]
    raw_full = list(raw_q1_zu2) + [(a, -b, c, d, -e, f_) for (a, b, c, d, e, f_) in raw_q1_zu2]
    coarse_to_fine = [set() for _ in range(2 * n_cq1)]
    fine_to_raw = [[] for _ in range(2 * n_fq1)]
    for bi in range(n_rq1):
        ci = box2coarse[bi]
        fi = box2fine[bi]
        coarse_to_fine[ci].add(fi)
        coarse_to_fine[ci + n_cq1].add(fi + n_fq1)
        fine_to_raw[fi].append(bi)
        fine_to_raw[fi + n_fq1].append(bi + n_rq1)
    coarse_to_fine = [sorted(s) for s in coarse_to_fine]

    max_b2_d = max(cplx_abs_upper(r[0], r[1]) + r[2] for r in raw_q1_zu2)
    # Exact Pillar 2 hard_2A bounds for Doubling (1, 2): (-1, 2) => |u| <= beta_m12, (3, 2) => |c(3)| <= beta_32
    w_den2 = int(p2["w_den"])
    c28 = p2f(p2["c28"])
    beta_m12 = Fraction(0)
    beta_32 = Fraction(0)
    for e in p2["hard_2A"]:
        if (e["s"], e["q"]) in ((-1, 2), (3, 2)):
            cs = parse_coeffs(e["coeffs"])
            ws = [Fraction(n, w_den2) for n in e["ws"]]
            U_tmp = exact_L1_upper_bound(cs, ws, cos96, sin96, sinc96)
            val_tmp = (GAMMA0 * U_tmp - cs[0][0] - cs[2][0]) / c28
            if e["s"] == -1 and val_tmp > beta_m12:
                beta_m12 = val_tmp
            elif e["s"] == 3 and val_tmp > beta_32:
                beta_32 = val_tmp
    max_b3_d = beta_m12 * beta_m12
    max_b4_d = (beta_m12 ** 3) * beta_32
    C0_4 = {2: (Fraction(0), Fraction(0)), 3: (Fraction(0), Fraction(0)), 4: (Fraction(0), Fraction(0))}
    R_ANY_ALL_4 = {2: max(M_gen_F, max_b2_d), 3: max(b3_13_F, max_b3_d), 4: max(b4_13_F, max_b4_d)}
    R_ANY_DOUB_4 = {2: max_b2_d, 3: max_b3_d, 4: max_b4_d}

    def cl_cR_rR(cl):
        czr, czi, Rz, cu2r, cu2i, Ru2 = cl
        u2m = min(max_b3_d, cplx_abs_upper(cu2r, cu2i) + Ru2)
        b4m = min(max_b4_d, u2m * rat_upper_sqrt(u2m) * beta_32)
        return {2: (czr, czi), 3: (cu2r, cu2i), 4: (Fraction(0), Fraction(0))}, {2: Rz, 3: Ru2, 4: b4m}

    with open(os.path.join(cert_dir, "pillar3_L1.json")) as f:
        p3_b32 = json.load(f)["doubling_4d"]["bank_uv32"]
    bank_uv32_chk = []
    for e in p3_b32:
        cs = parse_coeffs(e["coeffs"])
        t0 = cs.get(0, (Fraction(0), Fraction(0)))[0]
        t2 = cs.get(2, (Fraction(0), Fraction(0)))[0]
        tm1r, tm1i = cs.get(-1, (Fraction(0), Fraction(0)))
        t1r, t1i = cs.get(1, (Fraction(0), Fraction(0)))
        bank_uv32_chk.append((t0 + t2, tm1r, tm1i, t1r, t1i, cplx_abs_upper(tm1r, tm1i) + cplx_abs_upper(t1r, t1i), GAMMA0 * p2f(e["L1_ub"])))

    r64_uv = rat_upper_sqrt(Fraction(2, 64 * 64))
    h64_uv = Fraction(1, 64)
    _kids64_cache = {}
    def raw_uv_children_64(ri):
        if ri in _kids64_cache:
            return _kids64_cache[ri]
        conj = (ri >= n_rq1)
        base_i = ri - n_rq1 if conj else ri
        ux, uy, vx, vy = uv32_surv[base_i]
        kids = []
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                ux2 = ux + s1 * h64_uv; uy2 = uy + s2 * h64_uv
                dxu = max(Fraction(0), abs(ux2) - h64_uv); dyu = max(Fraction(0), abs(uy2) - h64_uv)
                r2u = dxu * dxu + dyu * dyu
                for s3 in (-1, 1):
                    for s4 in (-1, 1):
                        vx2 = vx + s3 * h64_uv; vy2 = vy + s4 * h64_uv
                        dxv = max(Fraction(0), abs(vx2) - h64_uv); dyv = max(Fraction(0), abs(vy2) - h64_uv)
                        if r2u + dxv * dxv + dyv * dyv > P_LIM:
                            kids.append(None)
                        else:
                            dead4d = False
                            for (c02, tm1r, tm1i, t1r, t1i, abs_sum, rhs_u) in bank_uv32_chk:
                                if c02 + (tm1r * ux2 - tm1i * uy2) + (t1r * vx2 - t1i * vy2) - abs_sum * r64_uv > rhs_u:
                                    dead4d = True
                                    break
                            if dead4d:
                                kids.append(None)
                            else:
                                zr = ux2 * vx2 - uy2 * vy2; zi = ux2 * vy2 + uy2 * vx2
                                au = cplx_abs_upper(ux2, uy2); av = cplx_abs_upper(vx2, vy2)
                                Rz = au * r64_uv + av * r64_uv + r64_uv * r64_uv
                                u2r = ux2 * ux2 - uy2 * uy2; u2i = 2 * ux2 * uy2
                                Ru2 = r64_uv * (2 * au + r64_uv)
                                cl = (zr, -zi, Rz, u2r, -u2i, Ru2) if conj else (zr, zi, Rz, u2r, u2i, Ru2)
                                kids.append(cl)
        _kids64_cache[ri] = kids
        return kids

    doub_leaves = 0
    leaves_4j = 0
    leaves_3j = 0
    beta_21_F = p2f(sb["beta_21"])
    _u_polar_cache = {}
    def get_u_polar_chk(box):
        if box not in _u_polar_cache:
            _u_polar_cache[box] = u_box_polar_Q(box[0], box[1], box[2], beta_m12)
        return _u_polar_cache[box]

    def check_4j_node(cx, cy, hw, boxR, boxL, sym, node):
        nonlocal doub_leaves, leaves_4j
        t = node["t"]
        uR_p = get_u_polar_chk(boxR)
        uL_p = get_u_polar_chk(boxL)
        if t == "dead":
            assert uR_p is None or uL_p is None, f"Live 4-jump pair falsely marked dead: R={boxR} L={boxL}"
        elif t == "leaf":
            assert uR_p is not None and uL_p is not None
            rw_h = rat_upper_sqrt(Fraction(2) * hw * hw)
            assert verify_4jump_Q(cx, cy, rw_h, uR_p, uL_p, bank_4j[node["w"]], beta_32, beta_21_F), (
                f"4-jump leaf fail w=({cx},{cy},hw={hw}) R={boxR} L={boxL} wid={node['w']}"
            )
            doub_leaves += 1
            leaves_4j += 1
        elif t == "sym4":
            assert sym and boxR == boxL
            ux, uy, hu = boxR
            h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            exp = {
                (a, b) for a in range(4) for b in range(a, 4)
                if get_u_polar_chk(kids[a]) is not None and get_u_polar_chk(kids[b]) is not None
            }
            seen = set()
            for a, b, sub in node["subs"]:
                assert 0 <= a <= b < 4 and (a, b) not in seen
                seen.add((a, b))
                check_4j_node(cx, cy, hw, kids[a], kids[b], a == b, sub)
            assert exp.issubset(seen), f"sym4 missing live pairs: {exp - seen}"
        elif t == "spR":
            assert len(node["k"]) == 4
            ux, uy, hu = boxR
            h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            for kb, sub in zip(kids, node["k"]):
                check_4j_node(cx, cy, hw, kb, boxL, False, sub)
        elif t == "spL":
            assert len(node["k"]) == 4
            ux, uy, hu = boxL
            h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            for kb, sub in zip(kids, node["k"]):
                check_4j_node(cx, cy, hw, boxR, kb, False, sub)
        elif t == "spW":
            assert len(node["k"]) == 4
            h2 = hw / 2
            kids_w = [(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            for (bx, by, bh), sub in zip(kids_w, node["k"]):
                check_4j_node(bx, by, bh, boxR, boxL, sym, sub)
        else:
            raise AssertionError(f"Unknown 4j node {t}")

    def check_3j_node(cx, cy, hw, boxR, pL, node):
        nonlocal doub_leaves, leaves_3j
        t = node["t"]
        uR_p = get_u_polar_chk(boxR)
        if t == "dead":
            assert uR_p is None, f"Live 3-jump box falsely marked dead: R={boxR}"
        elif t == "leaf":
            assert uR_p is not None
            ts_F, Us_F = bank_3j[node["w"]]
            cL_F, rL_F = profs[pL]
            rw_h = rat_upper_sqrt(Fraction(2) * hw * hw)
            assert verify_3jump_Q(cx, cy, rw_h, uR_p, cL_F, rL_F, ts_F, Us_F, beta_32, beta_21_F), (
                f"3-jump leaf fail w=({cx},{cy},hw={hw}) R={boxR} pL={pL} wid={node['w']}"
            )
            doub_leaves += 1
            leaves_3j += 1
        elif t == "spR":
            assert len(node["k"]) == 4
            ux, uy, hu = boxR
            h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            for kb, sub in zip(kids, node["k"]):
                check_3j_node(cx, cy, hw, kb, pL, sub)
        elif t == "spW":
            assert len(node["k"]) == 4
            h2 = hw / 2
            kids_w = [(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            for (bx, by, bh), sub in zip(kids_w, node["k"]):
                check_3j_node(bx, by, bh, boxR, pL, sub)
        elif t == "spL":
            assert node["pL"] == pL
            chs = children_map[pL]
            assert len(chs) > 0 and len(node["subs"]) == len(chs)
            for ch, sub in zip(chs, node["subs"]):
                check_3j_node(cx, cy, hw, boxR, ch, sub)
        else:
            raise AssertionError(f"Unknown 3j node {t}")
    def check_doub_raw_vs_nd(cx, cy, h, ri, pL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["pL"] == pL
        if tp == "rd_nd_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 5
            cR, rR = cl_cR_rR(raw_full[ri])
            cL5, rL5 = profs[pL]
            if K == 5:
                cR = dict(cR); cR[5] = (Fraction(0), Fraction(0))
                rR = dict(rR); rR[5] = (beta_m12 ** 4) * beta_21_F
                cL, rL = cL5, rL5
            else:
                cL = {k: cL5[k] for k in (2, 3, 4)}
                rL = {k: rL5[k] for k in (2, 3, 4)}
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "rd_nd_split_L":
            chs = children_map[pL]
            assert len(chs) > 0 and len(node["subs"]) == len(chs)
            for ch, sub in zip(chs, node["subs"]):
                check_doub_raw_vs_nd(cx, cy, h, ri, ch, sub)
        elif tp == "rd_nd_split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                check_doub_raw_vs_nd(bx, by, bh, ri, pL, kd["tree"])
            assert seen == exp
        elif tp == "rd_nd_sub64":
            kids64 = raw_uv_children_64(ri)
            sub64 = node["sub64"]
            assert len(sub64) == 16
            cL5, rL5 = profs[pL]
            cL4 = {k: cL5[k] for k in (2, 3, 4)}
            rL4 = {k: rL5[k] for k in (2, 3, 4)}
            rw_h = rat_upper_sqrt(Fraction(2) * h * h)
            b5_cap = (beta_m12 ** 4) * beta_21_F
            for cl_R, sw in zip(kids64, sub64):
                if cl_R is None:
                    assert sw == -1
                else:
                    K, t1, t2, U1, U2 = bank_2j[sw]
                    assert K <= 5
                    cRs, rRs = cl_cR_rR(cl_R)
                    if K == 5:
                        cRs = dict(cRs); cRs[5] = (Fraction(0), Fraction(0))
                        rRs = dict(rRs); rRs[5] = b5_cap
                        assert verify_2jump_Q(cx, cy, rw_h, cRs, rRs, cL5, rL5, K, t1, t2, U1, U2)
                    else:
                        assert verify_2jump_Q(cx, cy, rw_h, cRs, rRs, cL4, rL4, K, t1, t2, U1, U2)
                    doub_leaves += 1
        else:
            raise AssertionError(f"Unknown rd_nd node {tp}")

    def uv_box_to_cl(ux, uy, vx, vy, huv, conj):
        r_uv = rat_upper_sqrt(Fraction(2) * huv * huv)
        zr = ux * vx - uy * vy; zi = ux * vy + uy * vx
        au = cplx_abs_upper(ux, uy); av = cplx_abs_upper(vx, vy)
        Rz = au * r_uv + av * r_uv + r_uv * r_uv
        u2r = ux * ux - uy * uy; u2i = 2 * ux * uy
        Ru2 = r_uv * (2 * au + r_uv)
        cl = (zr, -zi, Rz, u2r, -u2i, Ru2) if conj else (zr, zi, Rz, u2r, u2i, Ru2)
        return cl_cR_rR(cl)

    def uv_box_children(ux, uy, vx, vy, huv, conj):
        h2 = huv / 2
        r2 = rat_upper_sqrt(Fraction(2) * h2 * h2)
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
                        if r2u + dxv * dxv + dyv * dyv > P_LIM:
                            kids.append(None)
                        else:
                            dead4d = False
                            for (c02, tm1r, tm1i, t1r, t1i, abs_sum, rhs_u) in bank_uv32_chk:
                                if c02 + (tm1r * ux2 - tm1i * uy2) + (t1r * vx2 - t1i * vy2) - abs_sum * r2 > rhs_u:
                                    dead4d = True
                                    break
                            kids.append(None if dead4d else (ux2, uy2, vx2, vy2, h2, conj))
        return kids

    def check_uv_pair(cx, cy, h, boxR, boxL, node):
        nonlocal doub_leaves
        if isinstance(node, int):
            assert node >= 0
            K, t1, t2, U1, U2 = bank_2j[node]
            assert K <= 4
            cR_b, rR_b = uv_box_to_cl(*boxR)
            cL_b, rL_b = uv_box_to_cl(*boxL)
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR_b, rR_b, cL_b, rL_b, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif node["s"] == "R":
            kids = uv_box_children(*boxR)
            assert len(node["k"]) == 16
            for kb, sub in zip(kids, node["k"]):
                if kb is None:
                    assert sub == -1
                else:
                    check_uv_pair(cx, cy, h, kb, boxL, sub)
        elif node["s"] == "L":
            kids = uv_box_children(*boxL)
            assert len(node["k"]) == 16
            for kb, sub in zip(kids, node["k"]):
                if kb is None:
                    assert sub == -1
                else:
                    check_uv_pair(cx, cy, h, boxR, kb, sub)
        elif node["s"] == "W":
            h2 = h / 2
            assert len(node["k"]) == 4
            idx_w = 0
            for sx in (-1, 1):
                for sy in (-1, 1):
                    check_uv_pair(cx + sx * h2, cy + sy * h2, h2, boxR, boxL, node["k"][idx_w])
                    idx_w += 1
        else:
            raise AssertionError(f"Unknown uv_pair split {node}")

    def check_doub_raw_vs_fineL(cx, cy, h, ri, fiL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["fiL"] == fiL
        cR, rR = cl_cR_rR(raw_full[ri])
        if tp == "rd_fineL_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cL, rL = cl_cR_rR(fine_full[fiL])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "rd_fineL_split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                check_doub_raw_vs_fineL(bx, by, bh, ri, fiL, kd["tree"])
            assert seen == exp
        elif tp == "rd_fineL_to_rawL":
            rlist = fine_to_raw[fiL]
            assert len(node["raws"]) == len(rlist)
            rw_h = rat_upper_sqrt(Fraction(2) * h * h)
            for riL, ent in zip(rlist, node["raws"]):
                assert ent["riL"] == riL
                cL, rL = cl_cR_rR(raw_full[riL])
                if ent["wid"] >= 0:
                    K, t1, t2, U1, U2 = bank_2j[ent["wid"]]
                    assert K <= 4
                    assert verify_2jump_Q(cx, cy, rw_h, cR, rR, cL, rL, K, t1, t2, U1, U2)
                    doub_leaves += 1
                elif ent["wid"] == -3:
                    conjR = (ri >= n_rq1); bR = uv32_surv[ri - n_rq1 if conjR else ri]
                    conjL = (riL >= n_rq1); bL = uv32_surv[riL - n_rq1 if conjL else riL]
                    check_uv_pair(cx, cy, h, (bR[0], bR[1], bR[2], bR[3], Fraction(1, 32), conjR),
                                             (bL[0], bL[1], bL[2], bL[3], Fraction(1, 32), conjL), ent["tree"])
                else:
                    assert ent["wid"] == -2
                    kids_R = raw_uv_children_64(ri)
                    sub64 = ent["sub64"]
                    assert len(sub64) == 16
                    for cl_R, sw in zip(kids_R, sub64):
                        if cl_R is None:
                            assert sw == -1
                        elif isinstance(sw, int):
                            K, t1, t2, U1, U2 = bank_2j[sw]
                            assert K <= 4
                            cRs, rRs = cl_cR_rR(cl_R)
                            assert verify_2jump_Q(cx, cy, rw_h, cRs, rRs, cL, rL, K, t1, t2, U1, U2)
                            doub_leaves += 1
                        else:
                            kids_L = raw_uv_children_64(riL)
                            assert len(sw) == 16
                            cRs, rRs = cl_cR_rR(cl_R)
                            for cl_L, w_ll in zip(kids_L, sw):
                                if cl_L is None:
                                    assert w_ll == -1
                                else:
                                    K, t1, t2, U1, U2 = bank_2j[w_ll]
                                    assert K <= 4
                                    cLs, rLs = cl_cR_rR(cl_L)
                                    assert verify_2jump_Q(cx, cy, rw_h, cRs, rRs, cLs, rLs, K, t1, t2, U1, U2)
                                    doub_leaves += 1
        else:
            raise AssertionError(f"Unknown rd_fineL node {tp}")

    def check_doub_raw_vs_coarseL(cx, cy, h, ri, ciL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["ciL"] == ciL
        if tp == "rd_coarseL_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cR, rR = cl_cR_rR(raw_full[ri])
            cL, rL = cl_cR_rR(coarse_full[ciL])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "rd_coarseL_to_fineL":
            flist = coarse_to_fine[ciL]
            assert len(node["fines"]) == len(flist)
            for fiL, sub in zip(flist, node["fines"]):
                check_doub_raw_vs_fineL(cx, cy, h, ri, fiL, sub)
        else:
            raise AssertionError(f"Unknown rd_coarseL node {tp}")

    def check_doub_raw(cx, cy, h, ri, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["ri"] == ri
        if tp == "raw_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cR, rR = cl_cR_rR(raw_full[ri])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, C0_4, R_ANY_ALL_4, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "raw_split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                check_doub_raw(bx, by, bh, ri, kd["tree"])
            assert seen == exp
        elif tp == "raw_split_left":
            check_doub_raw_vs_nd(cx, cy, h, ri, "ANY_ND", node["nd"])
            assert len(node["doub_L"]) == len(coarse_full)
            for ciL, sub in enumerate(node["doub_L"]):
                check_doub_raw_vs_coarseL(cx, cy, h, ri, ciL, sub)
        else:
            raise AssertionError(f"Unknown raw doub node {tp}")

    def check_doub_fine_vs_nd(cx, cy, h, fi, pL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["pL"] == pL
        if tp == "fd_nd_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 5
            cR, rR = cl_cR_rR(fine_full[fi])
            cL5, rL5 = profs[pL]
            if K == 5:
                cR = dict(cR); cR[5] = (Fraction(0), Fraction(0))
                rR = dict(rR); rR[5] = (beta_m12 ** 4) * beta_21_F
                cL, rL = cL5, rL5
            else:
                cL = {k: cL5[k] for k in (2, 3, 4)}
                rL = {k: rL5[k] for k in (2, 3, 4)}
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "fd_nd_split_L":
            chs = children_map[pL]
            assert len(chs) > 0 and len(node["subs"]) == len(chs)
            for ch, sub in zip(chs, node["subs"]):
                check_doub_fine_vs_nd(cx, cy, h, fi, ch, sub)
        elif tp == "fd_nd_to_raw":
            rlist = fine_to_raw[fi]
            assert len(node["raws"]) == len(rlist)
            for ri, ent in zip(rlist, node["raws"]):
                assert ent["ri"] == ri
                check_doub_raw_vs_nd(cx, cy, h, ri, pL, ent["tree"])
        else:
            raise AssertionError(f"Unknown fd_nd node {tp}")

    def check_doub_fine_vs_fineL(cx, cy, h, fi, fiL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["fiL"] == fiL
        if tp == "fd_fineL_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cR, rR = cl_cR_rR(fine_full[fi])
            cL, rL = cl_cR_rR(fine_full[fiL])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "fd_fineL_to_rawR":
            rlist = fine_to_raw[fi]
            assert len(node["raws"]) == len(rlist)
            for ri, ent in zip(rlist, node["raws"]):
                assert ent["ri"] == ri
                check_doub_raw_vs_fineL(cx, cy, h, ri, fiL, ent["tree"])
        else:
            raise AssertionError(f"Unknown fd_fineL node {tp}")

    def check_doub_fine_vs_coarseL(cx, cy, h, fi, ciL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["ciL"] == ciL
        if tp == "fd_coarseL_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cR, rR = cl_cR_rR(fine_full[fi])
            cL, rL = cl_cR_rR(coarse_full[ciL])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "fd_coarseL_to_fineL":
            flist = coarse_to_fine[ciL]
            assert len(node["fines"]) == len(flist)
            for fiL, sub in zip(flist, node["fines"]):
                check_doub_fine_vs_fineL(cx, cy, h, fi, fiL, sub)
        elif tp == "fd_coarseL_to_rawR":
            rlist = fine_to_raw[fi]
            assert len(node["raws"]) == len(rlist)
            for ri, ent in zip(rlist, node["raws"]):
                assert ent["ri"] == ri
                check_doub_raw_vs_coarseL(cx, cy, h, ri, ciL, ent["tree"])
        else:
            raise AssertionError(f"Unknown fd_coarseL node {tp}")

    def check_doub_fine(cx, cy, h, fi, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["fi"] == fi
        if tp == "fine_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cR, rR = cl_cR_rR(fine_full[fi])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, C0_4, R_ANY_ALL_4, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "fine_split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                check_doub_fine(bx, by, bh, fi, kd["tree"])
            assert seen == exp
        elif tp == "fine_to_raw":
            rlist = fine_to_raw[fi]
            assert len(node["raws"]) == len(rlist)
            for ri, sub in zip(rlist, node["raws"]):
                check_doub_raw(cx, cy, h, ri, sub)
        elif tp == "fine_split_left":
            check_doub_fine_vs_nd(cx, cy, h, fi, "ANY_ND", node["nd"])
            assert len(node["doub_L"]) == len(coarse_full)
            for ciL, sub in enumerate(node["doub_L"]):
                check_doub_fine_vs_coarseL(cx, cy, h, fi, ciL, sub)
        else:
            raise AssertionError(f"Unknown fine doub node {tp}")

    def check_doub_coarse(cx, cy, h, ci, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["ci"] == ci
        if tp == "coarse_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cR, rR = cl_cR_rR(coarse_full[ci])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, C0_4, R_ANY_ALL_4, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "coarse_to_fine":
            flist = coarse_to_fine[ci]
            assert len(node["fines"]) == len(flist)
            for fi, sub in zip(flist, node["fines"]):
                check_doub_fine(cx, cy, h, fi, sub)
        else:
            raise AssertionError(f"Unknown coarse doub node {tp}")

    def check_4a_coarse(cx, cy, h, ci, pL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["ci"] == ci and node["pL"] == pL
        if tp == "c4a_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 5
            cR, rR = cl_cR_rR(coarse_full[ci])
            cL5, rL5 = profs[pL]
            if K == 5:
                cR = dict(cR); cR[5] = (Fraction(0), Fraction(0))
                rR = dict(rR); rR[5] = (beta_m12 ** 4) * beta_21_F
                cL, rL = cL5, rL5
            else:
                cL = {k: cL5[k] for k in (2, 3, 4)}
                rL = {k: rL5[k] for k in (2, 3, 4)}
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "c4a_split_L":
            chs = children_map[pL]
            assert len(chs) > 0 and len(node["subs"]) == len(chs)
            for ch, sub in zip(chs, node["subs"]):
                check_4a_coarse(cx, cy, h, ci, ch, sub)
        elif tp == "c4a_to_fine":
            flist = coarse_to_fine[ci]
            assert len(node["fines"]) == len(flist)
            for fi, sub in zip(flist, node["fines"]):
                check_doub_fine_vs_nd(cx, cy, h, fi, pL, sub)
        else:
            raise AssertionError(f"Unknown 4a coarse node {tp}")

    def check_4a_box(cx, cy, h, node):
        nonlocal doub_leaves
        tp = node["type"]
        if tp == "nd_doub_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 5
            cL5, rL5 = profs["ANY_ND"]
            if K == 5:
                cR = dict(C0_4); cR[5] = (Fraction(0), Fraction(0))
                rR = dict(R_ANY_DOUB_4); rR[5] = (beta_m12 ** 4) * beta_21_F
                cL, rL = cL5, rL5
            else:
                cR, rR = C0_4, R_ANY_DOUB_4
                cL = {k: cL5[k] for k in (2, 3, 4)}
                rL = {k: rL5[k] for k in (2, 3, 4)}
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "nd_doub_split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                if kd["kind"] == "sub":
                    check_4a_box(bx, by, bh, kd["tree"])
                else:
                    verify_box_dead_mid3(bx, by, bh, kd["kind"], kd["mid3_id"])
            assert seen == exp
        elif tp == "nd_doub_coarse_all":
            assert len(node["entries"]) == len(coarse_full)
            for ci, ent in enumerate(node["entries"]):
                check_4a_coarse(cx, cy, h, ci, "ANY_ND", ent)
        elif tp == "nd_3jump_tree":
            assert beta_m12 <= Fraction(1)
            roots = [
                (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
                (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)),
            ]
            assert len(node["k"]) == 2
            for rb, sub in zip(roots, node["k"]):
                check_3j_node(cx, cy, h, rb, "ANY_ND", sub)
        else:
            raise AssertionError(f"Unknown 4a box node {tp}")

    def check_4b_ff(cx, cy, h, fiR, fiL, node):
        nonlocal doub_leaves
        tp = node["type"]
        assert node["fiR"] == fiR and node["fiL"] == fiL
        if tp == "dd_ff_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            cR, rR = cl_cR_rR(fine_full[fiR])
            cL, rL = cl_cR_rR(fine_full[fiL])
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), cR, rR, cL, rL, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "dd_ff_split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                check_4b_ff(bx, by, bh, fiR, fiL, kd["tree"])
            assert seen == exp
        elif tp == "dd_ff_to_raw":
            rlist = fine_to_raw[fiR]
            assert len(node["raws"]) == len(rlist)
            for ri, ent in zip(rlist, node["raws"]):
                assert ent["ri"] == ri
                check_doub_raw_vs_fineL(cx, cy, h, ri, fiL, ent["tree"])
        else:
            raise AssertionError(f"Unknown 4b ff node {tp}")

    def check_4b_box(cx, cy, h, node):
        nonlocal doub_leaves
        tp = node["type"]
        rw_h = rat_upper_sqrt(Fraction(2) * h * h)
        if tp == "dd_all_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            assert verify_2jump_Q(cx, cy, rw_h, C0_4, R_ANY_DOUB_4, C0_4, R_ANY_DOUB_4, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "dd_split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                if kd["kind"] == "sub":
                    check_4b_box(bx, by, bh, kd["tree"])
                else:
                    verify_box_dead_mid3(bx, by, bh, kd["kind"], kd["mid3_id"])
            assert seen == exp
        elif tp == "dd_sym_elim":
            # Symmetric elimination via exact holomorphic inversion symmetry L <-> R (fixing w):
            # 1. Verify killed_coarse: each (ci, wid) refutes (coarse[ci], ANY_DOUB_4)
            kc_set = set()
            for ci, wid in node["killed_coarse"]:
                assert 0 <= ci < len(coarse_full) and ci not in kc_set
                K, t1, t2, U1, U2 = bank_2j[wid]
                assert K <= 4
                cR, rR = cl_cR_rR(coarse_full[ci])
                assert verify_2jump_Q(cx, cy, rw_h, cR, rR, C0_4, R_ANY_DOUB_4, K, t1, t2, U1, U2)
                kc_set.add(ci)
                doub_leaves += 1
            # 2. Surviving coarse -> candidate fine set; verify killed_fine against ANY_DOUB_4
            cand_fine = sorted({fi for ci in range(len(coarse_full)) if ci not in kc_set for fi in coarse_to_fine[ci]})
            cand_set = set(cand_fine)
            kf_set = set()
            for fi, wid in node["killed_fine"]:
                assert fi in cand_set and fi not in kf_set
                K, t1, t2, U1, U2 = bank_2j[wid]
                assert K <= 4
                cR, rR = cl_cR_rR(fine_full[fi])
                assert verify_2jump_Q(cx, cy, rw_h, cR, rR, C0_4, R_ANY_DOUB_4, K, t1, t2, U1, U2)
                kf_set.add(fi)
                doub_leaves += 1
            surv_fine = [fi for fi in cand_fine if fi not in kf_set]
            # 3. Verify EVERY upper-triangular pair (fiR, fiL) in surv_fine x surv_fine with fiR <= fiL!
            exp_pairs = [(surv_fine[a], surv_fine[b]) for a in range(len(surv_fine)) for b in range(a, len(surv_fine))]
            assert len(node["pairs"]) == len(exp_pairs), f"dd_sym_elim pairs count mismatch"
            for (fiR, fiL), ent in zip(exp_pairs, node["pairs"]):
                check_4b_ff(cx, cy, h, fiR, fiL, ent)
        elif tp == "dd_sym_elim_c":
            # Coarse-first symmetric elimination:
            # 1. Verify killed_coarse vs ANY_DOUB_4
            kc_set = set()
            for ci, wid in node["killed_coarse"]:
                assert 0 <= ci < len(coarse_full) and ci not in kc_set
                K, t1, t2, U1, U2 = bank_2j[wid]
                assert K <= 4
                cR, rR = cl_cR_rR(coarse_full[ci])
                assert verify_2jump_Q(cx, cy, rw_h, cR, rR, C0_4, R_ANY_DOUB_4, K, t1, t2, U1, U2)
                kc_set.add(ci)
                doub_leaves += 1
            surv_coarse = [ci for ci in range(len(coarse_full)) if ci not in kc_set]
            # 2. Verify killed_fine vs ANY_DOUB_4
            cand_fine = sorted({fi for ci in surv_coarse for fi in coarse_to_fine[ci]})
            cand_set = set(cand_fine)
            kf_set = set()
            for fi, wid in node["killed_fine"]:
                assert fi in cand_set and fi not in kf_set
                K, t1, t2, U1, U2 = bank_2j[wid]
                assert K <= 4
                cR, rR = cl_cR_rR(fine_full[fi])
                assert verify_2jump_Q(cx, cy, rw_h, cR, rR, C0_4, R_ANY_DOUB_4, K, t1, t2, U1, U2)
                kf_set.add(fi)
                doub_leaves += 1
            # 3. Verify EVERY upper-triangular coarse pair (ciR, ciL) in surv_coarse x surv_coarse (ciR <= ciL)!
            exp_cc = [(surv_coarse[a], surv_coarse[b]) for a in range(len(surv_coarse)) for b in range(a, len(surv_coarse))]
            assert len(node["cc_pairs"]) == len(exp_cc), "dd_sym_elim_c cc_pairs count mismatch"
            for (ciR, ciL), ent in zip(exp_cc, node["cc_pairs"]):
                assert ent["ciR"] == ciR and ent["ciL"] == ciL
                if ent["type"] == "dd_cc_leaf":
                    K, t1, t2, U1, U2 = bank_2j[ent["wid"]]
                    assert K <= 4
                    cR, rR = cl_cR_rR(coarse_full[ciR])
                    cL, rL = cl_cR_rR(coarse_full[ciL])
                    assert verify_2jump_Q(cx, cy, rw_h, cR, rR, cL, rL, K, t1, t2, U1, U2)
                    doub_leaves += 1
                elif ent["type"] == "dd_cc_to_ff":
                    fRs = [fi for fi in coarse_to_fine[ciR] if fi not in kf_set]
                    fLs = [fi for fi in coarse_to_fine[ciL] if fi not in kf_set]
                    exp_ff = [(fiR, fiL) for fiR in fRs for fiL in fLs if (ciR < ciL or fiR <= fiL)]
                    assert len(ent["pairs"]) == len(exp_ff), "dd_cc_to_ff pairs count mismatch"
                    for (fiR, fiL), sub in zip(exp_ff, ent["pairs"]):
                        check_4b_ff(cx, cy, h, fiR, fiL, sub)
                else:
                    raise AssertionError(f"Unknown cc_pair node {ent['type']}")
        elif tp == "dd_4jump_tree":
            assert beta_m12 <= Fraction(1), "Root cover [0,1]x[-1,1] requires beta_m12 <= 1"
            roots = [
                (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
                (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)),
            ]
            seen = set()
            for a, b, sub in node["subs"]:
                assert 0 <= a <= b < 2 and (a, b) not in seen
                seen.add((a, b))
                check_4j_node(cx, cy, h, roots[a], roots[b], a == b, sub)
            assert seen == {(0, 0), (0, 1), (1, 1)}, f"Incomplete dd_4jump_tree root pairs: {seen}"
        else:
            raise AssertionError(f"Unknown 4b box node {tp}")

    def check_doub_box(cx, cy, h, node):
        nonlocal doub_leaves
        tp = node["type"]
        if tp == "all_doub_leaf":
            K, t1, t2, U1, U2 = bank_2j[node["wid"]]
            assert K <= 4
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), C0_4, R_ANY_DOUB_4, C0_4, R_ANY_ALL_4, K, t1, t2, U1, U2)
            doub_leaves += 1
        elif tp == "split_4ab":
            check_4a_box(cx, cy, h, node["nd_doub"])
            check_4b_box(cx, cy, h, node["doub_doub"])
        elif tp == "split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                if kd["kind"] == "sub":
                    check_doub_box(bx, by, bh, kd["tree"])
                else:
                    verify_box_dead_mid3(bx, by, bh, kd["kind"], kd["mid3_id"])
            assert seen == exp
        elif tp == "coarse_all":
            assert len(node["entries"]) == len(coarse_full)
            for ci, ent in enumerate(node["entries"]):
                check_doub_coarse(cx, cy, h, ci, ent)
        else:
            raise AssertionError(f"Unknown doub box node {tp}")

    for b in p4["doub_box_certs"]:
        check_doub_box(p2f(b["cx"]), p2f(b["cy"]), p2f(b["h"]), b["tree"])

    print(f"  [OK] Pillar 4 (L=2): ALL {len(alive_nd)} upper-half boxes, {len(bank_2j)} 2-jump + {len(bank_3j)} 3-jump + {len(bank_4j)} 4-jump witnesses, {nd_leaves} ND leaves & {doub_leaves} Doubling leaves ({leaves_3j} 3-jump, {leaves_4j} 4-jump) VERIFIED!", flush=True)
    return p4

# =========================================================================
# 4. VERIFY PILLAR 5: L >= 3 + INF GRAPH COLLAPSE (cert/pillar5_graph.json)
# =========================================================================

def disc_mul_Q(ar, ai, Ra, br, bi, Rb):
    cr = ar * br - ai * bi
    ci = ar * bi + ai * br
    aa = cplx_abs_upper(ar, ai)
    ab = cplx_abs_upper(br, bi)
    R = aa * Rb + ab * Ra + Ra * Rb
    return (cr, ci, R)

def disc_pow_Q(zr, zi, Rz, p):
    cur = (zr, zi, Rz)
    for _ in range(p - 1):
        cur = disc_mul_Q(cur[0], cur[1], cur[2], zr, zi, Rz)
    return cur

def verify_pillar5(cert_dir, p2, coarse_q1, cos96, sin96, sinc96):
    print("[4/5] Verifying Pillar 5: L>=3 + INF Graph Collapse (cert/pillar5_graph.json) in exact Q...", flush=True)
    with open(os.path.join(cert_dir, "pillar5_graph.json")) as f:
        p5 = json.load(f)
    assert p5["beta0"] == [121, 200] and p5["gamma0"] == [200, 121]
    assert p5["M_trig"] == 96 and p5["D_trig"] == D_TRIG
    w_den = int(p5["w_den"])

    sb = p2["summary_bounds"]
    Rz_nt = p2f(p5["Rz_nt"])
    Rb3_nt = p2f(p5["Rb3_nt"])
    Rb4_nt = p2f(p5["Rb4_nt"])
    assert Rz_nt >= max(p2f(sb["M_non2_gen"]), p2f(sb["M_13"]))
    assert Rb3_nt >= max(p2f(sb["b3_main"]), p2f(sb["b3_2314"]), p2f(sb["b3_13"]))
    assert Rb4_nt >= max(p2f(sb["b4_gen"]), p2f(sb["b4_13"]))

    # Verify Mid3 bank + full-plane quadtree coverage of [-1, 1]^2!
    mid3_bank = []
    for m in p5["mid3_bank"]:
        ux, uy = p2f(m["ux"]), p2f(m["uy"])
        assert ux * ux + uy * uy == Fraction(1)
        cF = p2f(m["c"])
        coeffs = {0: (Fraction(1), Fraction(0)), 1: (cF, Fraction(0)), -1: (cF * ux, -cF * uy)}
        ws = [Fraction(n, w_den) for n in m["ws"]]
        U = exact_L1_upper_bound(coeffs, ws, cos96, sin96, sinc96)
        U_claim = p2f(m["L1_ub"])
        assert U <= U_claim
        mid3_bank.append((ux, uy, cF, GAMMA0 * U_claim))

    dead_boxes = []
    for item in p5["quad_dead"]:
        cx, cy, h, kind, mid_id = p2f(item[0]), p2f(item[1]), p2f(item[2]), item[3], int(item[4])
        dx_min = max(Fraction(0), abs(cx) - h)
        dy_min = max(Fraction(0), abs(cy) - h)
        rmin_sq = dx_min * dx_min + dy_min * dy_min
        if kind == "parseval":
            assert rmin_sq > P_LIM
        else:
            assert kind == "mid3" and rmin_sq > 0
            ux, uy, cF, rhs = mid3_bank[mid_id]
            dx_max = abs(cx) + h
            dy_max = abs(cy) + h
            rmax_sq = dx_max * dx_max + dy_max * dy_max
            sr_min = rat_lower_sqrt(rmin_sq)
            sr_max = rat_upper_sqrt(rmax_sq)
            lre = ux * cx + uy * cy - h * (abs(ux) + abs(uy))
            ratio = lre / sr_max if lre >= 0 else lre / sr_min
            assert Fraction(1) + cF * sr_min + cF * ratio > rhs
        dead_boxes.append((cx, cy, h))

    st0_boxes = [(p2f(b[0]), p2f(b[1]), p2f(b[2])) for b in p5["stages"][0]["boxes"]]
    check_quadtree_coverage(dead_boxes + st0_boxes, Fraction(-1), Fraction(1), Fraction(-1), Fraction(1), "Pillar5_full_plane")

    coarse_full = list(coarse_q1) + [(a, -b, c, d, -e, f_) for (a, b, c, d, e, f_) in coarse_q1]
    nC = len(coarse_full)

    prev_surv_boxes = None
    total_polys = len(mid3_bank)
    for s_idx, st in enumerate(p5["stages"]):
        boxes = [(p2f(b[0]), p2f(b[1]), p2f(b[2])) for b in st["boxes"]]
        N = len(boxes)
        h_F = boxes[0][2]
        for b in boxes:
            assert b[2] == h_F
        r_F = p2f(st["r_box"])
        assert r_F * r_F >= Fraction(2) * h_F * h_F
        if prev_surv_boxes is not None:
            exp_sub = set()
            for (pcx, pcy, ph) in prev_surv_boxes:
                h2 = ph / 2
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        exp_sub.add((pcx + sx * h2, pcy + sy * h2, h2))
            assert set(boxes) == exp_sub, f"Stage {s_idx} does not exactly subdivide Stage {s_idx-1} surviving nodes!"

        r2min = []
        for (cx, cy, h) in boxes:
            dx = max(Fraction(0), abs(cx) - h)
            dy = max(Fraction(0), abs(cy) - h)
            r2min.append(dx * dx + dy * dy)
        z2_Q = [disc_pow_Q(b[0], b[1], r_F, 2) for b in boxes]
        z3_Q = [disc_pow_Q(b[0], b[1], r_F, 3) for b in boxes]

        # Round 0
        adj = [[r2min[i] + r2min[j] <= P_LIM for j in range(N)] for i in range(N)]
        bank_r0 = verify_poly_bank(st["bank_r0"], w_den, cos96, sin96, sinc96)
        bank_s0 = verify_poly_bank(st["bank_s0"], w_den, cos96, sin96, sinc96)
        bank_d0 = verify_poly_bank(st["bank_d0"], w_den, cos96, sin96, sinc96)
        total_polys += len(bank_r0) + len(bank_s0) + len(bank_d0)

        for (i, j, w) in st["killed_r0"]:
            assert set(bank_r0[w][0].keys()).issubset({-1, 0, 1, 2})
            assert check_linear_kill_Q(
                bank_r0[w],
                {-1: (boxes[i][0], boxes[i][1]), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (boxes[j][0], boxes[j][1])},
                {-1: r_F, 2: r_F},
            )
            adj[i][j] = False

        sok_nt = [True] * N
        for (i, w) in st["killed_s0"]:
            assert set(bank_s0[w][0].keys()).issubset({-1, 0, 1, 2})
            assert check_linear_kill_Q(
                bank_s0[w],
                {0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (boxes[i][0], boxes[i][1])},
                {-1: Rz_nt, 2: r_F},
            )
            sok_nt[i] = False
        eok_nt = list(sok_nt)

        doub_L = [[True] * N for _ in range(nC)]
        for (ci, i, w) in st["killed_d0"]:
            c = coarse_full[ci]
            assert set(bank_d0[w][0].keys()).issubset({-2, -1, 0, 1, 2})
            assert check_linear_kill_Q(
                bank_d0[w],
                {-2: (c[3], c[4]), -1: (c[0], c[1]), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (boxes[i][0], boxes[i][1])},
                {-2: c[5], -1: c[2], 2: r_F},
            )
            doub_L[ci][i] = False
        doub_R = [list(row) for row in doub_L]

        def degree_prune():
            while True:
                in_deg = [any(adj[p][i] for p in range(N)) for i in range(N)]
                out_deg = [any(adj[i][q] for q in range(N)) for i in range(N)]
                sok = [sok_nt[i] or any(doub_L[c][i] for c in range(nC)) for i in range(N)]
                eok = [eok_nt[i] or any(doub_R[c][i] for c in range(nC)) for i in range(N)]
                changed = False
                for i in range(N):
                    ok_i = in_deg[i] or sok[i]
                    for j in range(N):
                        if adj[i][j] and not (ok_i and (out_deg[j] or eok[j])):
                            adj[i][j] = False
                            changed = True
                if not changed:
                    break

        # Verify each Disc-8 round
        for rd in st["rounds"]:
            degree_prune()
            cm2 = [tuple(p2f(v) for v in x) for x in rd["cm2"]]
            cp3 = [tuple(p2f(v) for v in x) for x in rd["cp3"]]
            cm3 = [tuple(p2f(v) for v in x) for x in rd["cm3"]]
            cp4 = [tuple(p2f(v) for v in x) for x in rd["cp4"]]

            # Verify EXACT disc enclosure of cm2, cp3, cm3, cp4 over ALL surviving predecessors/successors & boundaries!
            def check_encloses(outer, inner, lbl):
                assert cplx_abs_upper(inner[0] - outer[0], inner[1] - outer[1]) + inner[2] <= outer[2], f"Disc enclosure fail {lbl}"

            for i in range(N):
                z2r, z2i, R2 = z2_Q[i]
                for p in range(N):
                    if adj[p][i]:
                        check_encloses(cm2[i], disc_mul_Q(boxes[p][0], boxes[p][1], r_F, z2r, z2i, R2), f"cm2[{i}]<-{p}")
                if sok_nt[i]:
                    check_encloses(cm2[i], disc_mul_Q(Fraction(0), Fraction(0), Rz_nt, z2r, z2i, R2), f"cm2[{i}]<-nt")
                for ci in range(nC):
                    if doub_L[ci][i]:
                        c = coarse_full[ci]
                        check_encloses(cm2[i], disc_mul_Q(c[0], c[1], c[2], z2r, z2i, R2), f"cm2[{i}]<-d{ci}")

                for q in range(N):
                    if adj[i][q]:
                        check_encloses(cp3[i], disc_mul_Q(boxes[q][0], boxes[q][1], r_F, z2r, z2i, R2), f"cp3[{i}]->{q}")
                if eok_nt[i]:
                    check_encloses(cp3[i], disc_mul_Q(Fraction(0), Fraction(0), Rz_nt, z2r, z2i, R2), f"cp3[{i}]->nt")
                for ci in range(nC):
                    if doub_R[ci][i]:
                        c = coarse_full[ci]
                        check_encloses(cp3[i], disc_mul_Q(c[0], c[1], c[2], z2r, z2i, R2), f"cp3[{i}]->d{ci}")

            for i in range(N):
                z3r, z3i, R3 = z3_Q[i]
                for p in range(N):
                    if adj[p][i]:
                        check_encloses(cm3[i], disc_mul_Q(cm2[p][0], cm2[p][1], cm2[p][2], z3r, z3i, R3), f"cm3[{i}]<-{p}")
                if sok_nt[i]:
                    check_encloses(cm3[i], disc_mul_Q(Fraction(0), Fraction(0), Rb3_nt, z3r, z3i, R3), f"cm3[{i}]<-nt")
                for ci in range(nC):
                    if doub_L[ci][i]:
                        c = coarse_full[ci]
                        check_encloses(cm3[i], disc_mul_Q(c[3], c[4], c[5], z3r, z3i, R3), f"cm3[{i}]<-d{ci}")

                for q in range(N):
                    if adj[i][q]:
                        check_encloses(cp4[i], disc_mul_Q(cp3[q][0], cp3[q][1], cp3[q][2], z3r, z3i, R3), f"cp4[{i}]->{q}")
                if eok_nt[i]:
                    check_encloses(cp4[i], disc_mul_Q(Fraction(0), Fraction(0), Rb3_nt, z3r, z3i, R3), f"cp4[{i}]->nt")
                for ci in range(nC):
                    if doub_R[ci][i]:
                        c = coarse_full[ci]
                        check_encloses(cp4[i], disc_mul_Q(c[3], c[4], c[5], z3r, z3i, R3), f"cp4[{i}]->d{ci}")

            # Verify all 5 round banks & kills!
            bank_sn = verify_poly_bank(rd["bank_sn"], w_den, cos96, sin96, sinc96)
            bank_en = verify_poly_bank(rd["bank_en"], w_den, cos96, sin96, sinc96)
            bank_dl = verify_poly_bank(rd["bank_dl"], w_den, cos96, sin96, sinc96)
            bank_dr = verify_poly_bank(rd["bank_dr"], w_den, cos96, sin96, sinc96)
            bank_e8 = verify_poly_bank(rd["bank_e8"], w_den, cos96, sin96, sinc96)
            total_polys += len(bank_sn) + len(bank_en) + len(bank_dl) + len(bank_dr) + len(bank_e8)

            for (i, w) in rd["killed_sn"]:
                assert set(bank_sn[w][0].keys()).issubset({-3, -2, -1, 0, 1, 2, 3, 4})
                assert check_linear_kill_Q(
                    bank_sn[w],
                    {0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (boxes[i][0], boxes[i][1]), 3: (cp3[i][0], cp3[i][1]), 4: (cp4[i][0], cp4[i][1])},
                    {-3: Rb4_nt, -2: Rb3_nt, -1: Rz_nt, 2: r_F, 3: cp3[i][2], 4: cp4[i][2]},
                )
                sok_nt[i] = False

            for (i, w) in rd["killed_en"]:
                assert set(bank_en[w][0].keys()).issubset({-3, -2, -1, 0, 1, 2, 3, 4})
                assert check_linear_kill_Q(
                    bank_en[w],
                    {-3: (cm3[i][0], cm3[i][1]), -2: (cm2[i][0], cm2[i][1]), -1: (boxes[i][0], boxes[i][1]), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0))},
                    {-3: cm3[i][2], -2: cm2[i][2], -1: r_F, 2: Rz_nt, 3: Rb3_nt, 4: Rb4_nt},
                )
                eok_nt[i] = False

            for (ci, i, w) in rd["killed_dl"]:
                c = coarse_full[ci]
                assert set(bank_dl[w][0].keys()).issubset({-2, -1, 0, 1, 2, 3, 4})
                assert check_linear_kill_Q(
                    bank_dl[w],
                    {-2: (c[3], c[4]), -1: (c[0], c[1]), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (boxes[i][0], boxes[i][1]), 3: (cp3[i][0], cp3[i][1]), 4: (cp4[i][0], cp4[i][1])},
                    {-2: c[5], -1: c[2], 2: r_F, 3: cp3[i][2], 4: cp4[i][2]},
                )
                doub_L[ci][i] = False

            for (ci, i, w) in rd["killed_dr"]:
                c = coarse_full[ci]
                assert set(bank_dr[w][0].keys()).issubset({-3, -2, -1, 0, 1, 2, 3})
                assert check_linear_kill_Q(
                    bank_dr[w],
                    {-3: (cm3[i][0], cm3[i][1]), -2: (cm2[i][0], cm2[i][1]), -1: (boxes[i][0], boxes[i][1]), 0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), 2: (c[0], c[1]), 3: (c[3], c[4])},
                    {-3: cm3[i][2], -2: cm2[i][2], -1: r_F, 2: c[2], 3: c[5]},
                )
                doub_R[ci][i] = False

            for (i, j, w) in rd["killed_e8"]:
                assert set(bank_e8[w][0].keys()).issubset({-3, -2, -1, 0, 1, 2, 3, 4})
                assert check_linear_kill_Q(
                    bank_e8[w],
                    {-3: (cm3[i][0], cm3[i][1]), -2: (cm2[i][0], cm2[i][1]), -1: (boxes[i][0], boxes[i][1]),
                     0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)),
                     2: (boxes[j][0], boxes[j][1]), 3: (cp3[j][0], cp3[j][1]), 4: (cp4[j][0], cp4[j][1])},
                    {-3: cm3[i][2], -2: cm2[i][2], -1: r_F, 2: r_F, 3: cp3[j][2], 4: cp4[j][2]},
                )
                adj[i][j] = False

        degree_prune()
        surv_nodes = [i for i in range(N) if any(adj[i][j] for j in range(N)) or any(adj[j][i] for j in range(N))]
        assert surv_nodes == st["surviving_nodes"], f"Stage {s_idx} surviving_nodes mismatch!"
        prev_surv_boxes = [boxes[i] for i in surv_nodes]
        print(f"    Stage {s_idx + 1} (N={N}): verified -> {len(surv_nodes)} surviving nodes", flush=True)

    assert len(prev_surv_boxes) == 0, "Final stage did NOT collapse to 0 surviving nodes/edges!"
    print(f"  [OK] Pillar 5 (L>=3 + INF): 3-stage Disc-8 graph collapsed to 0 EDGES ({total_polys} polys) VERIFIED!", flush=True)
    return st0_boxes

# =========================================================================
# 5. VERIFY PILLAR 1 MONOTONE UNBOUNDED CASE (cert/pillar1_monotone.json)
# =========================================================================

def verify_pillar1_monotone(cert_dir, p2, coarse_q1, st0_boxes, cos96, sin96, sinc96, cos192, sin192, sinc192):
    print("[5/5] Verifying Pillar 1 Monotone Unbounded Case (cert/pillar1_monotone.json) in exact Q...", flush=True)
    with open(os.path.join(cert_dir, "pillar1_monotone.json")) as f:
        pm = json.load(f)
    assert pm["beta0"] == [121, 200] and pm["gamma0"] == [200, 121]
    sb = p2["summary_bounds"]
    M_gen = p2f(sb["M_non2_gen"])
    S_uv_gen = p2f(sb["S_uv_gen"])
    b3_main = p2f(sb["b3_main"])
    b4_std = p2f(sb["b4_std"])
    assert p2f(sb["u_13"]) ** 3 < M_gen
    # Verify Pillar 1 Subcase (iii-a) b(5) q_red = 1 pairs (5,1), (6,1), (7,1) are explicitly certified <= beta_max:
    alg_A_set = set(tuple(x) for x in p2["Q_universal"]["A_single"]["alg_pairs"])
    for _s1 in (5, 6, 7):
        assert (_s1, 1) in alg_A_set, f"Missing Pillar 1 Subcase (iii-a) pair {(_s1, 1)} in Pillar 2 A_single"

    pyth28 = [(p2f(u[0]), p2f(u[1])) for u in p2["pyth28"]]
    c28 = p2f(p2["c28"])
    pyth_fine = [(p2f(u[0]), p2f(u[1])) for u in pm["pyth_fine"]]
    c_fine = p2f(pm["c_fine"])
    verify_pyth_circle(pyth_fine, c_fine, "pyth_fine")

    # Verify exact (-2, 3) bound & y_23_cap^2 >= beta_m23^3
    verify_sector_coverage_Q(pyth28, [e["u1"] for e in pm["cells_m23"]], 3, c28, "m23_cells")
    beta_m23_obs = Fraction(0)
    for e in pm["cells_m23"]:
        u1x, u1y = pyth28[e["u1"]]
        aF = p2f(e["a"])
        cs = {0: (aF, Fraction(0)), 3: (aF, Fraction(0)), -2: (u1x, -u1y)}
        ws = [Fraction(n, int(e["w_den"])) for n in e["ws_num"]]
        U = exact_L1_upper_bound(cs, ws, cos96, sin96, sinc96)
        assert U <= p2f(e["U"])
        val = (GAMMA0 * U - 2 * aF) / c28
        if val > beta_m23_obs:
            beta_m23_obs = val
    y_23_cap = p2f(pm["y_23_cap"])
    assert beta_m23_obs <= p2f(pm["beta_m23"])
    assert y_23_cap * y_23_cap >= beta_m23_obs ** 3
    # Reverse (2, 3) has |u'| <= y_23_cap = 0.37230 < u_G = 9/20 = 0.45, routing it directly into GenA (never GenB)!
    assert y_23_cap <= Fraction(9, 20), f"rev (2,3) y_23_cap={y_23_cap} must be <= u_G=9/20 to route into GenA"

    # Verify all 7 resonant reverse pairs (q <= 5, != (1,2),(1,3)) for B_uv, C_uy, D_uw!
    rev_pairs_all = [(p, q) for q in range(3, 6) for p in range(1, q) if gcd(p, q) == 1 and (p, q) != (1, 3)]
    a5 = Fraction(5, 2)
    T_specs = {
        "B_uv": ({(0,0,0,0): a5, (-1,0,0,0): a5, (0,1,1,0): Fraction(1), (0,-1,0,1): Fraction(1)}, "M", M_gen),
        "C_uy": ({(0,0,0,0): a5, (-1,0,0,0): a5, (0,1,1,0): Fraction(1), (0,-2,0,1): Fraction(1)}, "b3", b3_main),
        "D_uw": ({(0,0,0,0): a5, (-1,0,0,0): a5, (0,1,1,0): Fraction(1), (0,-3,0,1): Fraction(1)}, "b4", b4_std),
    }
    for qname, (T_poly, kind, target_cap) in T_specs.items():
        qd = p2["Q_universal"][qname]
        S_max = p2f(qd["S_max"])
        qtF = [p2f(x) for x in qd["qt"]]
        L1_u = p2f(qd["L1_ub"])
        Q_exp = build_Q_laurent_expansion(T_poly, qtF, S_max)
        assert max(abs(k[0]) for k in Q_exp.keys()) == 5
        rc = pm["rev_transitions"][qname]
        alg_set = set(tuple(x) for x in rc["alg_pairs"])
        by_pair = {}
        for e in rc["hard_cells"]:
            by_pair.setdefault((e["p"], e["q"]), []).append(e)
        for (p, q) in rev_pairs_all:
            if (p, q) in alg_set:
                dres = resonant_delta_Q(Q_exp, q, p)
                Sv = GAMMA0 * (L1_u + dres) - 2 * a5
                if kind == "M":
                    assert Sv <= S_uv_gen, f"Alg reverse B_uv{(p,q)} S={Sv} > S_uv_gen={S_uv_gen}"
                bv = (Sv / 2) ** 2 if kind == "M" else (Fraction(4, 27) * Sv ** 3 if kind == "b3" else Fraction(27, 256) * Sv ** 4)
                assert bv <= target_cap, f"Alg reverse {qname}{(p,q)} exceeded cap"
            else:
                cells = by_pair[(p, q)]
                use_fine = bool(cells[0]["fine"])
                pcircle = pyth_fine if use_fine else pyth28
                c_use = c_fine if use_fine else c28
                by_u1 = {}
                for e in cells:
                    by_u1.setdefault(e["u1"], set()).add(e["u2"])
                if p == 1:
                    # Upper half-circle y >= 0 must be covered
                    need_u1 = {i for i, (_, y) in enumerate(pcircle) if y >= 0}
                    assert need_u1.issubset(set(by_u1.keys()))
                else:
                    verify_sector_coverage_Q(pcircle, list(by_u1.keys()), p, c_use, f"rev_{qname}{(p,q)}")
                for u1_i, u2s in by_u1.items():
                    assert len(u2s) == len(pcircle)
                w1, k1, k2 = (1, q, -q) if kind == "M" else ((2, -q, 2 * q) if kind == "b3" else (3, -q, 3 * q))
                p_max = Fraction(0)
                for e in cells:
                    u1x, u1y = pcircle[e["u1"]]
                    u2x, u2y = pcircle[e["u2"]]
                    cs = parse_coeffs(e["coeffs"])
                    assert set(cs.keys()).issubset({0, p, k1, k2})
                    assert cs[k1] == (w1 * u1x, -w1 * u1y) and cs[k2] == (u2x, -u2y)
                    ws = [Fraction(n, int(e["w_den"])) for n in e["ws_num"]]
                    M_t = int(e.get("M_trig", 96))
                    ct, st, sct = (cos192, sin192, sinc192) if M_t == 192 else (cos96, sin96, sinc96)
                    U = exact_L1_upper_bound(cs, ws, ct, st, sct)
                    assert U <= p2f(e["U"])
                    val = (GAMMA0 * U - cs[0][0] - cs[p][0]) / c_use
                    if val > p_max:
                        p_max = val
                if kind == "M" and (p, q) == (2, 3) and y_23_cap < p_max / 2:
                    bv = y_23_cap * (p_max - y_23_cap)
                else:
                    if kind == "M":
                        assert p_max <= S_uv_gen, f"Hard reverse B_uv{(p,q)} S={p_max} > S_uv_gen={S_uv_gen}"
                    bv = (p_max / 2) ** 2 if kind == "M" else ((p_max / 3) ** 3 if kind == "b3" else (p_max / 4) ** 4)
                assert bv <= target_cap, f"Hard reverse {qname}{(p,q)} exceeded cap"

    # Verify Monotone Doubling |w| <= 564/1000 cap!
    W_cap = p2f(pm["W_cap"])
    w_den2 = int(p2["w_den"])
    beta_m12_obs = Fraction(0)
    for e in p2["hard_2A"]:
        if e["s"] == -1 and e["q"] == 2:
            cs = parse_coeffs(e["coeffs"])
            ws = [Fraction(n, w_den2) for n in e["ws"]]
            U = exact_L1_upper_bound(cs, ws, cos96, sin96, sinc96)
            val = (GAMMA0 * U - cs[0][0] - cs[2][0]) / c28
            if val > beta_m12_obs:
                beta_m12_obs = val
    assert beta_m12_obs <= p2f(pm["beta_m12"])
    assert W_cap * (beta_m12_obs ** 2) < M_gen
    assert (beta_m12_obs ** 4) < p2f(sb["b3_13"])
    assert (beta_m12_obs ** 6) < b4_std
    # With fine (-1, 2) cap beta_m12_fine <= 0.505891, Subcase (iii-b) lies strictly inside
    # BOTH GenA and GenB (as well as G_std and ANY_ND), so even when Pillar 4 (4A) splits ANY_ND!
    beta_m12_fine = p2f(sb["beta_m12_fine"])
    u_G_F = Fraction(9, 20)
    assert W_cap * (beta_m12_fine ** 2) <= u_G_F * (S_uv_gen - u_G_F) and W_cap * (beta_m12_fine ** 2) < M_gen
    assert (beta_m12_fine ** 4) < b3_main
    assert (beta_m12_fine ** 6) < b4_std
    assert (beta_m12_fine ** 8) < u_G_F ** 4

    max_b2_d = max(cplx_abs_upper(c[0], c[1]) + c[2] for c in coarse_q1)
    max_b3_d = p2f(pm["beta_m12"]) ** 2
    assert p2f(pm["max_b2_d"]) >= max_b2_d and p2f(pm["max_b3_d"]) >= max_b3_d

    bank_mono = []
    for e in pm["bank_mono"]:
        K = int(e["K"])
        t1 = parse_coeffs(e["T1"]["coeffs"])
        t2 = parse_coeffs(e["T2"]["coeffs"])
        ws1 = [Fraction(n, int(e["T1"]["w_den"])) for n in e["T1"]["ws_num"]]
        ws2 = [Fraction(n, int(e["T2"]["w_den"])) for n in e["T2"]["ws_num"]]
        U1 = exact_L1_upper_bound(t1, ws1, cos192, sin192, sinc192)
        U2 = exact_L1_upper_bound(t2, ws2, cos192, sin192, sinc192)
        assert U1 <= p2f(e["T1"]["U"]) and U2 <= p2f(e["T2"]["U"])
        bank_mono.append((K, t1, t2, p2f(e["T1"]["U"]), p2f(e["T2"]["U"])))

    C0_3 = {2: (Fraction(0), Fraction(0)), 3: (Fraction(0), Fraction(0))}
    rR_mono = {2: p2f(pm["max_b2_d"]), 3: p2f(pm["max_b3_d"])}
    st0_uh = [b for b in st0_boxes if b[1] >= 0]
    mono_boxes = [(p2f(b["cx"]), p2f(b["cy"]), p2f(b["h"])) for b in pm["mono_box_certs"]]
    assert set(mono_boxes) == set(st0_uh), "mono_box_certs does not match Pillar 5 upper-half alive boxes!"

    def check_mono_tree(cx, cy, h, node):
        tp = node["type"]
        if tp == "inside_cap":
            dx = abs(cx) + h; dy = abs(cy) + h
            assert dx * dx + dy * dy <= W_cap * W_cap
        elif tp == "parseval":
            dx = max(Fraction(0), abs(cx) - h); dy = max(Fraction(0), abs(cy) - h)
            assert dx * dx + dy * dy > P_LIM
        elif tp == "leaf":
            dx = max(Fraction(0), abs(cx) - h); dy = max(Fraction(0), abs(cy) - h)
            bL = rat_upper_sqrt(P_LIM - (dx * dx + dy * dy))
            K, t1, t2, U1, U2 = bank_mono[node["wid"]]
            assert K == 3
            assert verify_2jump_Q(cx, cy, rat_upper_sqrt(Fraction(2) * h * h), C0_3, rR_mono, C0_3, {2: bL, 3: bL}, K, t1, t2, U1, U2)
        elif tp == "split_box":
            h2 = h / 2
            exp = {(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)}
            seen = set()
            for kd in node["kids"]:
                bx, by, bh = p2f(kd["cx"]), p2f(kd["cy"]), p2f(kd["h"])
                seen.add((bx, by, bh))
                check_mono_tree(bx, by, bh, kd["tree"])
            assert seen == exp
        else:
            raise AssertionError(f"Unknown mono node {tp}")

    for b in pm["mono_box_certs"]:
        check_mono_tree(p2f(b["cx"]), p2f(b["cy"]), p2f(b["h"]), b["tree"])
    print(f"  [OK] Pillar 1 Monotone (q_k -> inf): ALL 7 reverse pairs & |w| <= 564/1000 ({len(bank_mono)} witnesses) VERIFIED!", flush=True)

# =========================================================================
# MAIN ENTRYPOINT
# =========================================================================

def verify_all(cert_dir="cert"):
    print("=== ZERO-FLOAT EXACT-Q VERIFICATION OF B <= 121/200 (ERDŐS #513 / C_51) ===", flush=True)
    for fn in ("pillar1_monotone.json", "pillar2.json", "pillar3_L1.json", "pillar4_L2.json", "pillar5_graph.json"):
        fp = resolve_cert_path(cert_dir, fn)
        h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        print(f"  SHA-256 {os.path.basename(fp):25s}: {h}", flush=True)

    cos96, sin96, sinc96 = build_trig_tables_int(M=96, max_n=48, D=D_TRIG)
    cos192, sin192, sinc192 = build_trig_tables_int(M=192, max_n=24, D=D_TRIG)
    p2 = verify_pillar2(cert_dir, cos96, sin96, sinc96, cos192, sin192, sinc192)
    _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verify_pillar3(cert_dir, p2, cos96, sin96, sinc96)
    verify_pillar4(cert_dir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)
    st0_boxes = verify_pillar5(cert_dir, p2, coarse_q1, cos96, sin96, sinc96)
    verify_pillar1_monotone(cert_dir, p2, coarse_q1, st0_boxes, cos96, sin96, sinc96, cos192, sin192, sinc192)
    print("\nALL 5 PILLARS (INCL. MONOTONE q_k -> INF) VERIFIED 100% IN EXACT ZERO-FLOAT RATIONAL ARITHMETIC! Q.E.D. (B <= 121/200)")
    return True

if __name__ == "__main__":
    cdir = sys.argv[1] if len(sys.argv) > 1 else "cert"
    verify_all(cdir)
