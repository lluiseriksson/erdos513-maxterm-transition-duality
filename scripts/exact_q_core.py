# Zero-float exact rational core with outward-rounded fixed-denominator trig tables (D = 2^20)
# and piecewise Bernstein positivity certification.
from fractions import Fraction

D_TRIG = 1 << 20  # 1048576

def floor_div_frac(f, D):
    # largest integer k such that k / D <= f
    return (f.numerator * D) // f.denominator

def ceil_div_frac(f, D):
    # smallest integer k such that k / D >= f
    return -((-f.numerator * D) // f.denominator)

def quant_iv_outward(iv, D=D_TRIG):
    # Returns (lo_int, hi_int) representing [lo_int/D, hi_int/D] strictly enclosing iv!
    return (floor_div_frac(iv[0], D), ceil_div_frac(iv[1], D))

def atan_iv(q_num, q_den, terms=12):
    x = Fraction(q_num, q_den)
    x2 = x * x
    s = Fraction(0); pw = x
    for k in range(terms):
        term = pw / (2*k + 1)
        s = s + term if k % 2 == 0 else s - term
        pw *= x2
    nxt = pw / (2*terms + 1)
    return (s, s + nxt) if terms % 2 == 0 else (s - nxt, s)

def pi_iv(terms=12):
    a_lo, a_hi = atan_iv(1, 5, terms)
    b_lo, b_hi = atan_iv(1, 239, terms)
    return (4*(4*a_lo - b_hi), 4*(4*a_hi - b_lo))

PI_LO, PI_HI = pi_iv(12)

def cos_small_iv(x_iv, terms=10):
    def cos_pt(x):
        x2 = x * x; s = Fraction(0); pw = Fraction(1); fac = 1
        for k in range(terms):
            t = pw / fac
            s = s + t if k % 2 == 0 else s - t
            pw *= x2; fac *= (2*k + 1)*(2*k + 2)
        rem = pw / fac
        return (s, s + rem) if terms % 2 == 0 else (s - rem, s)
    lo, _ = cos_pt(x_iv[1])
    _, hi = cos_pt(x_iv[0])
    return (max(Fraction(-1), lo), min(Fraction(1), hi))

def sin_small_iv(x_iv, terms=10):
    def sin_pt(x):
        x2 = x * x; s = Fraction(0); pw = x; fac = 1
        for k in range(terms):
            t = pw / fac
            s = s + t if k % 2 == 0 else s - t
            pw *= x2; fac *= (2*k + 2)*(2*k + 3)
        rem = pw / fac
        return (s, s + rem) if terms % 2 == 0 else (s - rem, s)
    lo, _ = sin_pt(x_iv[0])
    _, hi = sin_pt(x_iv[1])
    return (max(Fraction(-1), lo), min(Fraction(1), hi))

def sinc_small_iv(x_iv, terms=10):
    def sinc_pt(x):
        x2 = x * x; s = Fraction(0); pw = Fraction(1); fac = 1
        for k in range(terms):
            t = pw / fac
            s = s + t if k % 2 == 0 else s - t
            pw *= x2; fac *= (2*k + 2)*(2*k + 3)
        rem = pw / fac
        return (s, s + rem) if terms % 2 == 0 else (s - rem, s)
    lo, _ = sinc_pt(x_iv[1])
    _, hi = sinc_pt(x_iv[0])
    return (lo, hi)

def build_trig_tables_int(M=96, max_n=48, D=D_TRIG):
    # Returns integer interval tables (lo_int, hi_int) scaled by D!
    assert M % 4 == 0
    q = M // 4
    c_q = [(D, D)]
    s_q = [(0, 0)]
    for m in range(1, q):
        f = Fraction(2*m, M)
        x_iv = (f * PI_LO, f * PI_HI)
        c_q.append(quant_iv_outward(cos_small_iv(x_iv, terms=9), D))
        s_q.append(quant_iv_outward(sin_small_iv(x_iv, terms=9), D))
    c_q.append((0, 0))
    s_q.append((D, D))

    cos_tab = [None] * M
    sin_tab = [None] * M
    for m in range(M):
        if m <= q:
            cos_tab[m] = c_q[m]; sin_tab[m] = s_q[m]
        elif m <= 2*q:
            lo, hi = c_q[2*q - m]; cos_tab[m] = (-hi, -lo)
            sin_tab[m] = s_q[2*q - m]
        elif m <= 3*q:
            lo, hi = c_q[m - 2*q]; cos_tab[m] = (-hi, -lo)
            lo2, hi2 = s_q[m - 2*q]; sin_tab[m] = (-hi2, -lo2)
        else:
            cos_tab[m] = c_q[4*q - m]
            lo2, hi2 = s_q[4*q - m]; sin_tab[m] = (-hi2, -lo2)

    sinc_tab = [(D, D)]
    for n in range(1, max_n + 1):
        f = Fraction(n, M)
        assert f <= Fraction(1, 2)
        x_iv = (f * PI_LO, f * PI_HI)
        sinc_tab.append(quant_iv_outward(sinc_small_iv(x_iv, terms=9), D))
    return cos_tab, sin_tab, sinc_tab

def exact_L1_upper_bound_fast(coeffs, weights, cos_tab, sin_tab, sinc_tab, D=D_TRIG):
    # Ultra-fast 100% exact integer-interval AM-GM L1 upper bound!
    # coeffs: dict {k: (Fraction, Fraction)}
    # weights: list of M positive Fractions w_0..w_{M-1}
    # Find common integer denominator L of all coeffs (usually small, e.g. 64 or 5000!)
    from math import lcm
    L = 1
    for (kr, ki) in coeffs.values():
        L = lcm(L, kr.denominator, ki.denominator)
    # Integer scaled coeffs: c_k * L
    ic = [(k, kr.numerator * (L // kr.denominator), ki.numerator * (L // ki.denominator))
          for k, (kr, ki) in coeffs.items()]
    a = {}; b = {}
    for k, kr, ki in ic:
        for l, lr, li in ic:
            pr = kr*lr + ki*li
            pi_ = ki*lr - kr*li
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
    # For each n >= 1, compute integer interval for (sinc[n]*D) * a[n] and (sinc[n]*D) * b[n]
    # Note: A_j(T) * L^2 * D^2 = a0 * D^2 + sum_{n=1}^{max_n} (sinc_int * a_n * cos_int + sinc_int * b_n * sin_int)
    sa = {}; sb = {}
    for n in range(1, max_n + 1):
        slo, shi = sinc_tab[n]
        an = a.get(n, 0); bn = b.get(n, 0)
        sa[n] = (an*slo, an*shi) if an >= 0 else (an*shi, an*slo)
        sb[n] = (bn*slo, bn*shi) if bn >= 0 else (bn*shi, bn*slo)
    a0_scaled = a.get(0, 0) * D * D
    denom_A = (L * D) * (L * D)

    # Also use common denominator W of weights (typically 256!)
    W = 1
    for wj in weights:
        W = lcm(W, wj.denominator)
    # total = sum_j (w_j + Aj_hi / w_j)
    # Keep exact Fraction sum (only M=96 additions!)
    total = Fraction(0)
    for j in range(M):
        wj = weights[j]
        assert wj > 0
        Aj_num = a0_scaled
        for n in range(1, max_n + 1):
            idx = (n * j) % M
            clo, chi = cos_tab[idx]
            slo, shi = sin_tab[idx]
            alo, ahi = sa[n]
            blo, bhi = sb[n]
            # Upper bound of [alo, ahi] * [clo, chi]
            p1 = max(alo*clo, alo*chi, ahi*clo, ahi*chi)
            p2 = max(blo*slo, blo*shi, bhi*slo, bhi*shi)
            Aj_num += p1 + p2
        if Aj_num < 0:
            Aj_num = 0
        # Add wj + (Aj_num / denom_A) / wj
        total += wj + Fraction(Aj_num, denom_A) / wj
    return total / (2 * M)

def comb(n, k):
    if k < 0 or k > n: return 0
    num = 1; den = 1
    for i in range(1, min(k, n - k) + 1):
        num *= (n - i + 1); den *= i
    return num // den

def bernstein_on_interval(poly_p, a, b):
    # Exact Bernstein coefficients of P(s) = sum_{m=0}^N poly_p[m] s^m on [a, b]
    # Write s = a + (b - a)*t, t in [0, 1].
    # Expand P(a + h*t) = sum_{r=0}^N c_r t^r where c_r = h^r * sum_{m=r}^N poly_p[m] * C(m, r) * a^{m-r}.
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
    # Convert power basis c to Bernstein basis of degree N
    bern = []
    for j in range(N + 1):
        bj = Fraction(0)
        for r in range(j + 1):
            bj += c[r] * Fraction(comb(j, r), comb(N, r))
        bern.append(bj)
    return bern

def check_piecewise_bernstein_Q(q_coeffs, S_max, n_sub=24):
    # Checks P(s) = sum_{r=0}^d q_r s^{2r} - s >= 0 on [0, S_max] via n_sub equal subintervals!
    d = len(q_coeffs) - 1
    poly_p = [Fraction(0)] * (2*d + 1)
    for r, qr in enumerate(q_coeffs):
        poly_p[2*r] += qr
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
