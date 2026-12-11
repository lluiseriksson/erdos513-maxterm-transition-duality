#!/usr/bin/env python3
"""
Exact-Q Polar-Grouped Scale-Invariant 4-Jump Coupled Duality for L=2 (Doubling-Left + Doubling-Right).

Pairs (G_{k0+1}, G_{k0}, G_{k0+2}, G_{k0-1}) via:
  Re( <G_{k0+1}, T_0> + <G_{k0}, T_1> + u_R <G_{k0+2}, T_2> + u_L <G_{k0-1}, T_3> )
    <= gamma_0 * ( ||T_0||_1 + ||T_1||_1 + |u_R| ||T_2||_1 + |u_L| ||T_3||_1 )

Eliminates v_R, v_L, c_R(3), c_L(-1), c_R(4), c_L(-2) identically without ANY 4D (u,v) grid,
requiring ONLY a 2D symmetric dyadic quadtree over (u_R, u_L) in {|u| <= beta_(-1,2), Re(u) >= 0}.
"""

import math
import time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

GAMMA0_F = Fraction(200, 121)
GAMMA0 = 200.0 / 121.0
P_LIM_F = GAMMA0_F * GAMMA0_F - Fraction(2)
P_LIM = float(P_LIM_F)

K_4J = 5
KS_4J = [
    list(range(-K_4J, K_4J + 1)),          # T_0 (G_{k0+1}, sh=3)
    list(range(-(K_4J - 1), K_4J + 2)),    # T_1 (G_{k0},   sh=2)
    list(range(-4, K_4J)),                 # T_2 (G_{k0+2}, sh=4)
    list(range(-(K_4J - 3), 7)),           # T_3 (G_{k0-1}, sh=0)
]
NS_4J = [len(k) for k in KS_4J]
IDX_4J = [{j: i for i, j in enumerate(k)} for k in KS_4J]
OFFS_4J = [0]
for _nr in NS_4J[:-1]:
    OFFS_4J.append(OFFS_4J[-1] + 2 * _nr)
O_ERR_4J = OFFS_4J[-1] + 2 * NS_4J[-1]

_TH192 = np.linspace(0, 2 * np.pi, 192, endpoint=False)
_EXP192 = {k: np.exp(-1j * k * _TH192) for k in range(-8, 9)}

FIXED_EXPS_4J = {
    3: [(0, 0, (0, 0, 0)), (1, 1, (0, 0, 0)), (2, -1, (0, 2, 0)), (3, 3, (0, 0, 2))],
    4: [(0, 1, (0, 0, 0)), (1, 2, (1, 0, 0)),                     (3, 4, (1, 0, 3))],
    2: [(0, -1, (1, 0, 0)), (1, 0, (0, 0, 0)), (2, -2, (1, 3, 0))],
    6: [(0, 3, (0, 2, 0)), (1, 4, (3, 2, 0)),                     (3, 6, (3, 2, 5))],
    0: [(0, -3, (3, 0, 2)), (1, -2, (0, 0, 2)), (2, -4, (3, 5, 2))],
}

UNKNOWN_SPECS_4J = []
for _n in range(3 - K_4J, 3 + K_4J + 1):
    if _n in (0, 2, 3, 4, 6):
        continue
    if _n == 5:
        UNKNOWN_SPECS_4J.append(("vR", [(2, 1, (0, 0, 0)), (0, 2, (0, 0, 0)), (1, 3, (2, 0, 0)), (3, 5, (2, 0, 4))]))
    elif _n == 1:
        UNKNOWN_SPECS_4J.append(("vL", [(3, 1, (0, 0, 0)), (1, -1, (0, 0, 0)), (0, -2, (2, 0, 0)), (2, -3, (2, 4, 0))]))
    elif _n == 7:
        UNKNOWN_SPECS_4J.append(("b32R", [(2, 3, (0, 0, 0)), (0, 4, (0, 2, 0)), (1, 5, (4, 2, 0)), (3, 7, (4, 2, 6))]))
    elif _n > 7:
        UNKNOWN_SPECS_4J.append(("bmaxR", [(2, _n - 4, (0, 0, 0)), (0, _n - 3, (0, _n - 5, 0)), (1, _n - 2, (_n - 3, _n - 5, 0)), (3, _n, (_n - 3, _n - 5, _n - 1))]))
    elif _n == -1:
        UNKNOWN_SPECS_4J.append(("b32L", [(3, -1, (0, 0, 0)), (1, -3, (0, 0, 2)), (0, -4, (4, 0, 2)), (2, -5, (4, 6, 2))]))
    else:
        UNKNOWN_SPECS_4J.append(("bmaxL", [(3, _n, (0, 0, 0)), (1, _n - 2, (0, 0, 1 - _n)), (0, _n - 3, (3 - _n, 0, 1 - _n)), (2, _n - 4, (3 - _n, 5 - _n, 1 - _n))]))

# Filter apps to keys actually present in IDX_4J
UNKNOWN_SPECS_4J = [
    (tag, [(r, j, ex) for (r, j, ex) in apps if j in IDX_4J[r]])
    for (tag, apps) in UNKNOWN_SPECS_4J
]

# Group fixed terms by exponent triple (pw, puR, puL)
FIXED_BY_EXP_4J = {}
for _n, _lst in FIXED_EXPS_4J.items():
    for (_r, _j, _ex) in _lst:
        if _j in IDX_4J[_r]:
            FIXED_BY_EXP_4J.setdefault(_ex, []).append((_r, _j))

# All exponent triples ever needed:
ALL_EXPS_4J = sorted(
    set(FIXED_BY_EXP_4J.keys())
    | {ex for (_, apps) in UNKNOWN_SPECS_4J for (_, _, ex) in apps}
)


def rat_lower_sqrt(x_F, D=10000):
    if x_F <= 0:
        return Fraction(0)
    num = x_F.numerator * D * D
    den = x_F.denominator
    s = math.isqrt(num // den)
    while (s + 1) * (s + 1) * den <= num:
        s += 1
    while s * s * den > num:
        s -= 1
    return Fraction(s, D)


def rat_upper_sqrt(x_F, D=10000):
    if x_F <= 0:
        return Fraction(0)
    num = x_F.numerator * D * D
    den = x_F.denominator
    q = (num + den - 1) // den
    s = math.isqrt(q)
    if s * s * den < num:
        s += 1
    return Fraction(s, D)


def cplx_abs_upper_Q(xr, xi, D=10000):
    return rat_upper_sqrt(xr * xr + xi * xi, D=D)


def mul_disc_Q(ar, ai, Ra, br, bi, Rb):
    cr = ar * br - ai * bi
    ci = ar * bi + ai * br
    R = cplx_abs_upper_Q(ar, ai) * Rb + cplx_abs_upper_Q(br, bi) * Ra + Ra * Rb
    return (cr, ci, R)


def pow_discs_Q(zr, zi, Rz, max_k):
    p = {0: (Fraction(1), Fraction(0), Fraction(0)), 1: (zr, zi, Rz)}
    for k in range(2, max_k + 1):
        p[k] = mul_disc_Q(*p[k - 1], zr, zi, Rz)
    return p


def u_box_polar_Q(ux, uy, hu, beta_m12_F):
    """Exact-Q polar-grouped parameters for Cartesian box [ux-hu, ux+hu] x [uy-hu, uy+hu]."""
    dx_min = max(Fraction(0), abs(ux) - hu)
    dy_min = max(Fraction(0), abs(uy) - hu)
    rmin_sq = dx_min * dx_min + dy_min * dy_min
    if rmin_sq > beta_m12_F * beta_m12_F:
        return None  # Outside |u| <= beta_(-1,2)!
    ru = rat_upper_sqrt(Fraction(2) * hu * hu)
    r_lo = rat_lower_sqrt(rmin_sq)
    dx_max = abs(ux) + hu
    dy_max = abs(uy) + hu
    r_hi = min(beta_m12_F, rat_upper_sqrt(dx_max * dx_max + dy_max * dy_max))
    v_max = rat_upper_sqrt(max(Fraction(0), P_LIM_F - rmin_sq))
    if r_lo > 0:
        uc_sq = ux * ux + uy * uy
        s_lo = rat_lower_sqrt(uc_sq)
        s_hi = rat_upper_sqrt(uc_sq)
        rs_lo = rat_lower_sqrt(r_lo * s_lo)
        if rs_lo > 0 and s_hi > 0:
            ec = (ux / s_hi, uy / s_hi)
            # Exact AM-GM identity: |u/|u| - u_c/|u_c|| <= |u - u_c| / sqrt(|u|*|u_c|) <= ru / sqrt(r_lo * s_lo),
            # plus |u_c/|u_c| - u_c/s_hi| = 1 - |u_c|/s_hi <= (s_hi - s_lo) / s_hi!
            de = ru / rs_lo + (s_hi - s_lo) / s_hi
        else:
            ec = (Fraction(0), Fraction(0))
            de = Fraction(1)
    else:
        ec = (Fraction(0), Fraction(0))
        de = Fraction(1)
    return {
        "ux": ux, "uy": uy, "hu": hu, "ru": ru,
        "r_lo": r_lo, "r_hi": r_hi, "v_max": v_max, "ec": ec, "de": de,
    }


def verify_4jump_Q(wc_r, wc_i, rw_F, uR_p, uL_p, ts_F, Us_F, beta_32_F, beta_max_F):
    """Pure exact-Q verification of Polar-Grouped Scale-Invariant 4-Jump Coupled Duality."""
    z0 = (Fraction(0), Fraction(0))
    # 1. Verify mandatory polar sign condition for T_2 (r=2) and T_3 (r=3):
    #    Re(ec * (t(0) + t(2))) + |t(0) + t(2)| * de <= gamma_0 * U_r
    for r_idx, up in ((2, uR_p), (3, uL_p)):
        t0r, t0i = ts_F[r_idx].get(0, z0)
        t2r, t2i = ts_F[r_idx].get(2, z0)
        sr, si = t0r + t2r, t0i + t2i
        ecr, eci = up["ec"]
        if (sr * ecr - si * eci) + cplx_abs_upper_Q(sr, si) * up["de"] > GAMMA0_F * Us_F[r_idx]:
            return False, Fraction(-1)

    wp = pow_discs_Q(wc_r, wc_i, rw_F, K_4J + 3)
    uRp = pow_discs_Q(uR_p["ux"], uR_p["uy"], uR_p["ru"], K_4J + 4)
    uLp = pow_discs_Q(uL_p["ux"], uL_p["uy"], uL_p["ru"], K_4J + 4)

    mon = {}
    for ex in ALL_EXPS_4J:
        pw, puR, puL = ex
        cr, ci, rad = wp[pw]
        if puR > 0:
            cr, ci, rad = mul_disc_Q(cr, ci, rad, *uRp[puR])
        if puL > 0:
            cr, ci, rad = mul_disc_Q(cr, ci, rad, *uLp[puL])
        mon[ex] = (cr, ci, rad)

    lb = Fraction(0)
    # 2. Polar-grouped (t_r(0) + t_r(2)) * u_r at r_hi * ec (with angular error r_hi * de):
    for r_idx, up in ((2, uR_p), (3, uL_p)):
        t0r, t0i = ts_F[r_idx].get(0, z0)
        t2r, t2i = ts_F[r_idx].get(2, z0)
        sr, si = t0r + t2r, t0i + t2i
        ecr, eci = up["ec"]
        lb += up["r_hi"] * ((sr * ecr - si * eci) - cplx_abs_upper_Q(sr, si) * up["de"])

    # 3. Remaining fixed terms grouped by exponent triple:
    for ex, rj_list in FIXED_BY_EXP_4J.items():
        cr, ci, rad = mon[ex]
        sr, si = Fraction(0), Fraction(0)
        for (r, j) in rj_list:
            tr, ti = ts_F[r].get(j, z0)
            sr += tr; si += ti
        lb += (sr * cr - si * ci)
        if rad > 0:
            lb -= cplx_abs_upper_Q(sr, si) * rad

    # 4. Unknown harmonics:
    bnds = {
        "vR": uR_p["r_hi"] * uR_p["v_max"],
        "vL": uL_p["r_hi"] * uL_p["v_max"],
        "b32R": uR_p["r_hi"] * beta_32_F,
        "b32L": uL_p["r_hi"] * beta_32_F,
        "bmaxR": uR_p["r_hi"] * beta_max_F,
        "bmaxL": uL_p["r_hi"] * beta_max_F,
    }
    for tag, apps in UNKNOWN_SPECS_4J:
        fac_b = bnds[tag]
        sr, si = Fraction(0), Fraction(0)
        for (r, j, ex) in apps:
            tr, ti = ts_F[r].get(j, z0)
            cr, ci, rad = mon[ex]
            sr += tr * cr - ti * ci
            si += tr * ci + ti * cr
            if rad > 0:
                lb -= fac_b * cplx_abs_upper_Q(tr, ti) * rad
        lb -= fac_b * cplx_abs_upper_Q(sr, si)

    rhs = GAMMA0_F * (Us_F[0] + Us_F[1] + uR_p["r_hi"] * Us_F[2] + uL_p["r_hi"] * Us_F[3])
    return lb > rhs, lb - rhs


def _mul_disc_f(a, Ra, b, Rb):
    return a * b, abs(a) * Rb + abs(b) * Ra + Ra * Rb


def _pow_discs_f(z, Rz, max_k):
    p = {0: (1.0 + 0j, 0.0), 1: (z, Rz)}
    for k in range(2, max_k + 1):
        p[k] = _mul_disc_f(*p[k - 1], z, Rz)
    return p


class FourJumpSolver:
    """Shared bank + NumPy fast screener + HiGHS LP + exact-Q verifier for 4-Jump Coupled Duality."""

    def __init__(self, auto_L1_opt_fn, beta_m12_F, beta_32_F, beta_max_F, r_by_h):
        self.auto_L1_opt = auto_L1_opt_fn
        self.beta_m12_F = beta_m12_F
        self.beta_32_F = beta_32_F
        self.beta_max_F = beta_max_F
        self.r_by_h = r_by_h
        self.bank_4j = []
        self._u_cache = {}
        self._np_cache = {"n": 0}
        self._lp_base = {}  # cache (N_th, n_gon) base trig rows!

    def get_u_polar(self, ux, uy, hu):
        key = (ux, uy, hu)
        if key not in self._u_cache:
            self._u_cache[key] = u_box_polar_Q(ux, uy, hu, self.beta_m12_F)
        return self._u_cache[key]

    def _add_bank(self, ts_F, Us_F, ws_list):
        wid = len(self.bank_4j)
        ts_c = [{j: complex(float(kr), float(ki)) for j, (kr, ki) in t.items()} for t in ts_F]
        Us_f = [float(U) for U in Us_F]
        self.bank_4j.append({
            "ts_F": ts_F, "Us_F": Us_F, "ws_list": ws_list,
            "ts_c": ts_c, "Us_f": Us_f,
        })
        return wid

    def _sync_np(self):
        n = len(self.bank_4j)
        if self._np_cache["n"] == n:
            return self._np_cache
        U0 = np.array([e["Us_f"][0] for e in self.bank_4j])
        U1 = np.array([e["Us_f"][1] for e in self.bank_4j])
        U2 = np.array([e["Us_f"][2] for e in self.bank_4j])
        U3 = np.array([e["Us_f"][3] for e in self.bank_4j])
        t2_02 = np.array([e["ts_c"][2].get(0, 0j) + e["ts_c"][2].get(2, 0j) for e in self.bank_4j])
        t3_02 = np.array([e["ts_c"][3].get(0, 0j) + e["ts_c"][3].get(2, 0j) for e in self.bank_4j])
        fix_sum = {}
        for ex, rj_list in FIXED_BY_EXP_4J.items():
            fix_sum[ex] = np.array([sum(e["ts_c"][r].get(j, 0j) for (r, j) in rj_list) for e in self.bank_4j])
        unk_t = {}
        for tag, apps in UNKNOWN_SPECS_4J:
            for (r, j, _) in apps:
                if (r, j) not in unk_t:
                    unk_t[(r, j)] = np.array([e["ts_c"][r].get(j, 0j) for e in self.bank_4j])
        self._np_cache = {
            "n": n, "U0": U0, "U1": U1, "U2": U2, "U3": U3,
            "t2_02": t2_02, "t3_02": t3_02, "fix_sum": fix_sum, "unk_t": unk_t,
        }
        return self._np_cache

    def try_bank_4j(self, wc_r, wc_i, rw_F, uR_p, uL_p):
        n = len(self.bank_4j)
        if n == 0:
            return -1
        bc = self._sync_np()
        ecR = complex(float(uR_p["ec"][0]), float(uR_p["ec"][1])); deR = float(uR_p["de"]); rR_hi = float(uR_p["r_hi"])
        ecL = complex(float(uL_p["ec"][0]), float(uL_p["ec"][1])); deL = float(uL_p["de"]); rL_hi = float(uL_p["r_hi"])
        sign_ok = (
            (np.real(bc["t2_02"] * ecR) + np.abs(bc["t2_02"]) * deR <= GAMMA0 * bc["U2"] - 1e-7)
            & (np.real(bc["t3_02"] * ecL) + np.abs(bc["t3_02"]) * deL <= GAMMA0 * bc["U3"] - 1e-7)
        )
        if not np.any(sign_ok):
            return -1
        wc = complex(float(wc_r), float(wc_i)); rw = float(rw_F)
        wp = _pow_discs_f(wc, rw, K_4J + 3)
        uRp = _pow_discs_f(complex(float(uR_p["ux"]), float(uR_p["uy"])), float(uR_p["ru"]), K_4J + 4)
        uLp = _pow_discs_f(complex(float(uL_p["ux"]), float(uL_p["uy"])), float(uL_p["ru"]), K_4J + 4)
        mon = {}
        for ex in ALL_EXPS_4J:
            pw, puR, puL = ex
            c, rad = wp[pw]
            if puR > 0: c, rad = _mul_disc_f(c, rad, *uRp[puR])
            if puL > 0: c, rad = _mul_disc_f(c, rad, *uLp[puL])
            mon[ex] = (c, rad)
        lb = rR_hi * (np.real(bc["t2_02"] * ecR) - np.abs(bc["t2_02"]) * deR) \
           + rL_hi * (np.real(bc["t3_02"] * ecL) - np.abs(bc["t3_02"]) * deL)
        for ex, arr in bc["fix_sum"].items():
            c, rad = mon[ex]
            lb = lb + np.real(arr * c)
            if rad > 0:
                lb = lb - np.abs(arr) * rad
        bnds = {
            "vR": rR_hi * float(uR_p["v_max"]), "vL": rL_hi * float(uL_p["v_max"]),
            "b32R": rR_hi * float(self.beta_32_F), "b32L": rL_hi * float(self.beta_32_F),
            "bmaxR": rR_hi * float(self.beta_max_F), "bmaxL": rL_hi * float(self.beta_max_F),
        }
        for tag, apps in UNKNOWN_SPECS_4J:
            fac_b = bnds[tag]
            s = np.zeros(n, dtype=np.complex128)
            for (r, j, ex) in apps:
                arr = bc["unk_t"][(r, j)]
                c, rad = mon[ex]
                s = s + arr * c
                if rad > 0:
                    lb = lb - fac_b * np.abs(arr) * rad
            lb = lb - fac_b * np.abs(s)
        rhs = GAMMA0 * (bc["U0"] + bc["U1"] + rR_hi * bc["U2"] + rL_hi * bc["U3"])
        margin = lb - rhs
        cands = np.flatnonzero(sign_ok & (margin > 1e-6))
        if len(cands) == 0:
            return -1
        cands = cands[np.argsort(-margin[cands])]
        for wid in cands[:6]:
            wid = int(wid)
            e = self.bank_4j[wid]
            ok, _ = verify_4jump_Q(wc_r, wc_i, rw_F, uR_p, uL_p, e["ts_F"], e["Us_F"], self.beta_32_F, self.beta_max_F)
            if ok:
                return wid
        return -1

    def _get_trig_block(self, N_th, n_gon):
        key = (N_th, n_gon)
        if key not in self._lp_base:
            c_gon = math.cos(math.pi / n_gon)
            phis = np.linspace(0, 2 * np.pi, n_gon, endpoint=False)
            th = np.linspace(0, 2 * np.pi, N_th, endpoint=False)
            ep_arr = np.exp(1j * phis)
            n_trows = 4 * N_th * n_gon
            # Store compact (n_trows, O_ERR_4J) for polynomial vars + diag block info!
            B_poly = np.zeros((n_trows, O_ERR_4J))
            row_i = 0
            for r in range(4):
                ks_r = KS_4J[r]; off_r = OFFS_4J[r]; nr = NS_4J[r]
                for ti in range(N_th):
                    t_val = th[ti]
                    for j_idx, j in enumerate(ks_r):
                        c = ep_arr * np.exp(-1j * j * t_val)
                        B_poly[row_i:row_i + n_gon, off_r + j_idx] += c.real
                        B_poly[row_i:row_i + n_gon, off_r + nr + j_idx] += -c.imag
                    row_i += n_gon
            self._lp_base[key] = (c_gon, ep_arr, B_poly)
        return self._lp_base[key]

    def solve_4jump_LP(self, wc_r, wc_i, rw_F, uR_p, uL_p, thorough=True, ultra=False):
        wc = complex(float(wc_r), float(wc_i)); rw = float(rw_F)
        ecR = complex(float(uR_p["ec"][0]), float(uR_p["ec"][1])); deR = float(uR_p["de"]); rR_hi = float(uR_p["r_hi"])
        ecL = complex(float(uL_p["ec"][0]), float(uL_p["ec"][1])); deL = float(uL_p["de"]); rL_hi = float(uL_p["r_hi"])
        wp = _pow_discs_f(wc, rw, K_4J + 3)
        uRp = _pow_discs_f(complex(float(uR_p["ux"]), float(uR_p["uy"])), float(uR_p["ru"]), K_4J + 4)
        uLp = _pow_discs_f(complex(float(uL_p["ux"]), float(uL_p["uy"])), float(uL_p["ru"]), K_4J + 4)
        mon = {}
        for ex in ALL_EXPS_4J:
            pw, puR, puL = ex
            c, rad = wp[pw]
            if puR > 0: c, rad = _mul_disc_f(c, rad, *uRp[puR])
            if puL > 0: c, rad = _mul_disc_f(c, rad, *uLp[puL])
            mon[ex] = (c, rad)

        A_eq_terms = []; err_terms = []
        for (r_idx, r_hi, ec, de) in ((2, rR_hi, ecR, deR), (3, rL_hi, ecL, deL)):
            ir0 = OFFS_4J[r_idx] + IDX_4J[r_idx][0]; ii0 = ir0 + NS_4J[r_idx]
            ir2 = OFFS_4J[r_idx] + IDX_4J[r_idx][2]; ii2 = ir2 + NS_4J[r_idx]
            A_eq_terms.append((ir0, ii0, r_hi * ec))
            A_eq_terms.append((ir2, ii2, r_hi * ec))
            if de > 0:
                err_terms.append(([(ir0, ii0, 1.0), (ir2, ii2, 1.0)], r_hi * de))
        for ex, rj_list in FIXED_BY_EXP_4J.items():
            c, rad = mon[ex]
            clist = []
            for (r, j) in rj_list:
                ir = OFFS_4J[r] + IDX_4J[r][j]; ii = ir + NS_4J[r]
                A_eq_terms.append((ir, ii, c))
                clist.append((ir, ii, 1.0))
            if rad > 0:
                err_terms.append((clist, rad))
        bnds = {
            "vR": rR_hi * float(uR_p["v_max"]), "vL": rL_hi * float(uL_p["v_max"]),
            "b32R": rR_hi * float(self.beta_32_F), "b32L": rL_hi * float(self.beta_32_F),
            "bmaxR": rR_hi * float(self.beta_max_F), "bmaxL": rL_hi * float(self.beta_max_F),
        }
        for tag, apps in UNKNOWN_SPECS_4J:
            fac_b = bnds[tag]
            clist = []
            for (r, j, ex) in apps:
                ir = OFFS_4J[r] + IDX_4J[r][j]; ii = ir + NS_4J[r]
                c, rad = mon[ex]
                clist.append((ir, ii, c))
                if rad > 0:
                    err_terms.append(([(ir, ii, 1.0)], fac_b * rad))
            if clist:
                err_terms.append((clist, fac_b))

        n_err = len(err_terms)
        if ultra:
            cfgs = ((32, 16, 256), (64, 28, 512), (96, 36, 1024))
        elif thorough:
            cfgs = ((32, 16, 256), (64, 28, 512))
        else:
            cfgs = ((32, 16, 256),)
        for (N_th, n_gon, den_cur) in cfgs:
            o_m = O_ERR_4J + n_err
            nv = o_m + 4 * N_th
            c_gon, ep_arr, B_poly = self._get_trig_block(N_th, n_gon)
            n_erows = n_err * n_gon
            n_trows = 4 * N_th * n_gon
            A_ub = np.zeros((n_erows + n_trows, nv))
            row_i = 0
            for ie, (clist, _) in enumerate(err_terms):
                for (ir, ii, mult) in clist:
                    c = ep_arr * mult
                    A_ub[row_i:row_i + n_gon, ir] += c.real
                    A_ub[row_i:row_i + n_gon, ii] += -c.imag
                A_ub[row_i:row_i + n_gon, O_ERR_4J + ie] = -c_gon
                row_i += n_gon
            A_ub[n_erows:, :O_ERR_4J] = B_poly
            for k_m in range(4 * N_th):
                A_ub[n_erows + k_m * n_gon : n_erows + (k_m + 1) * n_gon, o_m + k_m] = -c_gon
            b_ub = np.zeros(n_erows + n_trows)
            A_eq = np.zeros((1, nv))
            for (ir, ii, c) in A_eq_terms:
                A_eq[0, ir] += c.real; A_eq[0, ii] += -c.imag
            for ie, (_, wt) in enumerate(err_terms):
                A_eq[0, O_ERR_4J + ie] = -wt
            c_obj = np.zeros(nv)
            c_obj[o_m:o_m + N_th] = 1.0 / N_th
            c_obj[o_m + N_th:o_m + 2 * N_th] = 1.0 / N_th
            c_obj[o_m + 2 * N_th:o_m + 3 * N_th] = rR_hi / N_th
            c_obj[o_m + 3 * N_th:o_m + 4 * N_th] = rL_hi / N_th
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.array([1.0]),
                          bounds=[(None, None)] * O_ERR_4J + [(0.0, None)] * (nv - O_ERR_4J), method="highs")
            if not res.success:
                return -1
            if res.fun * c_gon >= 1.0 / GAMMA0 + 0.0001:
                return -1
            sc = max(1e-6, float(np.max(np.abs(res.x[:O_ERR_4J]))))
            x = res.x / sc
            ts_F = []
            U_est = []
            for r in range(4):
                off_r = OFFS_4J[r]; nr = NS_4J[r]
                t_d = {}
                vals = np.zeros(192, dtype=np.complex128)
                for j_idx, j in enumerate(KS_4J[r]):
                    kr = Fraction(round(x[off_r + j_idx] * den_cur), den_cur)
                    ki = Fraction(round(x[off_r + nr + j_idx] * den_cur), den_cur)
                    t_d[j] = (kr, ki)
                    if kr != 0 or ki != 0:
                        vals += complex(float(kr), float(ki)) * _EXP192[j]
                ts_F.append(t_d)
                U_est.append(float(np.mean(np.abs(vals))))
            ts_c = [{j: complex(float(kr), float(ki)) for j, (kr, ki) in t.items()} for t in ts_F]
            lhs_est = rR_hi * (((ts_c[2].get(0, 0j) + ts_c[2].get(2, 0j)) * ecR).real - abs(ts_c[2].get(0, 0j) + ts_c[2].get(2, 0j)) * deR) \
                    + rL_hi * (((ts_c[3].get(0, 0j) + ts_c[3].get(2, 0j)) * ecL).real - abs(ts_c[3].get(0, 0j) + ts_c[3].get(2, 0j)) * deL)
            for ex, rj_list in FIXED_BY_EXP_4J.items():
                c, rad = mon[ex]
                s = sum(ts_c[r].get(j, 0j) for (r, j) in rj_list)
                lhs_est += (s * c).real - abs(s) * rad
            for tag, apps in UNKNOWN_SPECS_4J:
                fac_b = bnds[tag]
                s = 0j
                for (r, j, ex) in apps:
                    c, rad = mon[ex]; tv = ts_c[r].get(j, 0j)
                    s += tv * c
                    if rad > 0:
                        lhs_est -= fac_b * abs(tv) * rad
                lhs_est -= fac_b * abs(s)
            if lhs_est <= GAMMA0 * (U_est[0] + U_est[1] + rR_hi * U_est[2] + rL_hi * U_est[3]) - 2e-4:
                continue
            Us_F = []; ws_list = []
            for r in range(4):
                Ur, wsr = self.auto_L1_opt(ts_F[r], M=192, w_den=2048)
                Us_F.append(Ur); ws_list.append(wsr)
            ok, _ = verify_4jump_Q(wc_r, wc_i, rw_F, uR_p, uL_p, ts_F, Us_F, self.beta_32_F, self.beta_max_F)
            if ok:
                wid = self._add_bank(ts_F, Us_F, ws_list)
                ts_sw = [
                    {j: ts_F[1].get(1 - j, (Fraction(0), Fraction(0))) for j in KS_4J[0]},
                    {j: ts_F[0].get(1 - j, (Fraction(0), Fraction(0))) for j in KS_4J[1]},
                    {j: ts_F[3].get(2 - j, (Fraction(0), Fraction(0))) for j in KS_4J[2]},
                    {j: ts_F[2].get(2 - j, (Fraction(0), Fraction(0))) for j in KS_4J[3]},
                ]
                if ts_sw != ts_F:
                    # Exact L^1-norm and reversed-weight identity: |T_sw(th)| = |T(-th)|!
                    Us_sw = [Us_F[1], Us_F[0], Us_F[3], Us_F[2]]
                    ws_sw = [
                        [ws_list[1][0]] + ws_list[1][1:][::-1],
                        [ws_list[0][0]] + ws_list[0][1:][::-1],
                        [ws_list[3][0]] + ws_list[3][1:][::-1],
                        [ws_list[2][0]] + ws_list[2][1:][::-1],
                    ]
                    self._add_bank(ts_sw, Us_sw, ws_sw)
                return wid
        return -1

    def kill_or_solve_4j(self, wc_r, wc_i, rw_F, uR_p, uL_p, thorough=True, ultra=False):
        wid = self.try_bank_4j(wc_r, wc_i, rw_F, uR_p, uL_p)
        if wid >= 0:
            return wid
        return self.solve_4jump_LP(wc_r, wc_i, rw_F, uR_p, uL_p, thorough=thorough, ultra=ultra)

    def solve_u_pair(self, cx, cy, hw, boxR, boxL, sym=False):
        uR_p = self.get_u_polar(*boxR)
        uL_p = self.get_u_polar(*boxL)
        if uR_p is None or uL_p is None:
            return {"t": "dead"}
        huR = boxR[2]; huL = boxL[2]
        # Skip LP at coarse root boxes h_u >= 1/4 when origin is inside (de == 1)!
        if not (huR >= Fraction(1, 4) or huL >= Fraction(1, 4)):
            w = self.kill_or_solve_4j(
                cx, cy, self.r_by_h[hw], uR_p, uL_p,
                thorough=(huR <= Fraction(1, 64) and huL <= Fraction(1, 64)),
                ultra=(huR <= Fraction(1, 256) and huL <= Fraction(1, 256)),
            )
            if w >= 0:
                return {"t": "leaf", "w": w}
        # Helper to split coarser u-box (or sym4 when sym=True)
        def do_split_u():
            if sym:
                h2 = huR / 2; ux, uy = boxR[0], boxR[1]
                kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
                subs = []
                for a in range(4):
                    if self.get_u_polar(*kids[a]) is None:
                        continue
                    for b in range(a, 4):
                        if self.get_u_polar(*kids[b]) is None:
                            continue
                        subs.append([a, b, self.solve_u_pair(cx, cy, hw, kids[a], kids[b], sym=(a == b))])
                return {"t": "sym4", "subs": subs}
            elif huR >= huL:
                h2 = huR / 2; ux, uy = boxR[0], boxR[1]
                kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
                return {"t": "spR", "k": [self.solve_u_pair(cx, cy, hw, kb, boxL, sym=False) for kb in kids]}
            else:
                h2 = huL / 2; ux, uy = boxL[0], boxL[1]
                kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
                return {"t": "spL", "k": [self.solve_u_pair(cx, cy, hw, boxR, kb, sym=False) for kb in kids]}

        def do_split_w():
            h2 = hw / 2
            return {"t": "spW", "k": [self.solve_u_pair(cx + sx * h2, cy + sy * h2, h2, boxR, boxL, sym=sym)
                                       for sx in (-1, 1) for sy in (-1, 1)]}

        # Interleaved refinement: u -> 1/64, then w -> 1/64, then u -> 1/128, then w -> 1/128, then u -> 1/256, then w -> 1/256, then u -> 1/512!
        if max(huR, huL) > Fraction(1, 64):
            return do_split_u()
        if hw > Fraction(1, 64):
            return do_split_w()
        if max(huR, huL) > Fraction(1, 128):
            return do_split_u()
        if hw > Fraction(1, 128):
            return do_split_w()
        if max(huR, huL) > Fraction(1, 256):
            return do_split_u()
        if hw > Fraction(1, 256):
            return do_split_w()
        if max(huR, huL) > Fraction(1, 512):
            return do_split_u()
        raise RuntimeError(f"FAILED 4-jump pair at w=({cx},{cy},hw={hw}) R={boxR} L={boxL}")

    def solve_box_4jump(self, cx, cy, hw):
        """Close ALL (u_R, u_L) in {|u| <= beta_(-1,2), Re(u) >= 0} for w-box (cx, cy, hw)!"""
        # Root cover of {|u| <= 0.513709, Re(u) >= 0}: 4 dyadic h=1/4 boxes covering [0, 1] x [-1/2, 1/2]
        # (Wait: |u| <= 0.513709 => uy in [-0.514, +0.514], slightly > 0.5! So cover [0, 1] x [-1, 1] with 2 h=1/2 boxes!)
        roots = [
            (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
            (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)),
        ]
        #Wait: at hw=1/32, split w to hw=1/64 FIRST for box155/161? Or start directly at hw!
        subs = []
        for a in range(len(roots)):
            for b in range(a, len(roots)):
                subs.append([a, b, self.solve_u_pair(cx, cy, hw, roots[a], roots[b], sym=(a == b))])
        return {"type": "dd_4jump_tree", "subs": subs}


# =========================================================================
# POLAR-GROUPED SCALE-INVARIANT 3-JUMP COUPLED DUALITY FOR BRANCH 4A (ND + DOUB)
# =========================================================================

KS_3J = KS_4J[:3]
NS_3J = NS_4J[:3]
IDX_3J = IDX_4J[:3]
OFFS_3J = OFFS_4J[:3]
O_ERR_3J = OFFS_3J[2] + 2 * NS_3J[2]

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
    ("vR",    [(2, 1, (0, 0)), (0, 2, (0, 0)), (1, 3, (2, 0))]),
    ("b32R",  [(2, 3, (0, 0)), (0, 4, (0, 2)), (1, 5, (4, 2))]),
    ("bmaxR", [(2, 4, (0, 0)), (0, 5, (0, 3)), (1, 6, (5, 3))]),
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


def verify_3jump_Q(wc_r, wc_i, rw_F, uR_p, cL_F, rL_F, ts_F, Us_F, beta_32_F, beta_max_F):
    """Exact-Q Polar-Grouped 3-Jump Duality for Branch 4A (ND-Left + Doubling-Right)."""
    z0 = (Fraction(0), Fraction(0))
    t0r, t0i = ts_F[2].get(0, z0)
    t2r, t2i = ts_F[2].get(2, z0)
    s2r, s2i = t0r + t2r, t0i + t2i
    ecr, eci = uR_p["ec"]
    if (s2r * ecr - s2i * eci) + cplx_abs_upper_Q(s2r, s2i) * uR_p["de"] > GAMMA0_F * Us_F[2]:
        return False, Fraction(-1)

    wp = pow_discs_Q(wc_r, wc_i, rw_F, 6)
    uRp = pow_discs_Q(uR_p["ux"], uR_p["uy"], uR_p["ru"], 6)
    mon = {}
    for ex in ALL_EXPS_3J:
        pw, puR = ex
        cr, ci, rad = wp[pw]
        if puR > 0:
            cr, ci, rad = mul_disc_Q(cr, ci, rad, *uRp[puR])
        mon[ex] = (cr, ci, rad)

    lb = uR_p["r_hi"] * ((s2r * ecr - s2i * eci) - cplx_abs_upper_Q(s2r, s2i) * uR_p["de"])
    for ex, rj_list in FIXED_BY_EXP_3J.items():
        cr, ci, rad = mon[ex]
        sr, si = Fraction(0), Fraction(0)
        for (r, j) in rj_list:
            tr, ti = ts_F[r].get(j, z0)
            sr += tr; si += ti
        lb += (sr * cr - si * ci)
        if rad > 0:
            lb -= cplx_abs_upper_Q(sr, si) * rad

    bnds = {
        "vR": uR_p["r_hi"] * uR_p["v_max"],
        "b32R": uR_p["r_hi"] * beta_32_F,
        "bmaxR": uR_p["r_hi"] * beta_max_F,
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
                lb -= fac_b * cplx_abs_upper_Q(tr, ti) * rad
        lb -= fac_b * cplx_abs_upper_Q(sr, si)

    for k, apps in LEFT_UNKS_3J:
        cLr, cLi = cL_F.get(k, z0)
        rLk = rL_F[k]
        abs_bL = cplx_abs_upper_Q(cLr, cLi) + rLk
        sr, si = Fraction(0), Fraction(0)
        for (r, j, ex) in apps:
            tr, ti = ts_F[r].get(j, z0)
            cr, ci, rad = mon[ex]
            sr += tr * cr - ti * ci
            si += tr * ci + ti * cr
            if rad > 0:
                lb -= abs_bL * cplx_abs_upper_Q(tr, ti) * rad
        lb += (sr * cLr - si * cLi) - cplx_abs_upper_Q(sr, si) * rLk

    rhs = GAMMA0_F * (Us_F[0] + Us_F[1] + uR_p["r_hi"] * Us_F[2])
    return lb > rhs, lb - rhs


class ThreeJumpSolver:
    """Fast Polar-Grouped 3-Jump Duality solver for Branch 4A (ND-Left + Doubling-Right)."""

    def __init__(self, auto_L1_opt_fn, beta_m12_F, beta_32_F, beta_max_F, r_by_h, profiles, children):
        self.auto_L1_opt = auto_L1_opt_fn
        self.beta_m12_F = beta_m12_F
        self.beta_32_F = beta_32_F
        self.beta_max_F = beta_max_F
        self.r_by_h = r_by_h
        self.profiles = profiles
        self.children = children
        self.bank_3j = []
        self._u_cache = {}
        self._np_cache = {"n": 0}
        self._lp_base = {}

    def get_u_polar(self, ux, uy, hu):
        key = (ux, uy, hu)
        if key not in self._u_cache:
            self._u_cache[key] = u_box_polar_Q(ux, uy, hu, self.beta_m12_F)
        return self._u_cache[key]

    def _add_bank(self, ts_F, Us_F, ws_list):
        wid = len(self.bank_3j)
        ts_c = [{j: complex(float(kr), float(ki)) for j, (kr, ki) in t.items()} for t in ts_F]
        Us_f = [float(U) for U in Us_F]
        self.bank_3j.append({"ts_F": ts_F, "Us_F": Us_F, "ws_list": ws_list, "ts_c": ts_c, "Us_f": Us_f})
        return wid

    def _sync_np(self):
        n = len(self.bank_3j)
        if self._np_cache["n"] == n:
            return self._np_cache
        U0 = np.array([e["Us_f"][0] for e in self.bank_3j])
        U1 = np.array([e["Us_f"][1] for e in self.bank_3j])
        U2 = np.array([e["Us_f"][2] for e in self.bank_3j])
        t2_02 = np.array([e["ts_c"][2].get(0, 0j) + e["ts_c"][2].get(2, 0j) for e in self.bank_3j])
        fix_sum = {ex: np.array([sum(e["ts_c"][r].get(j, 0j) for (r, j) in rj_list) for e in self.bank_3j])
                   for ex, rj_list in FIXED_BY_EXP_3J.items()}
        unk_t = {}
        for _, apps in RIGHT_UNKS_3J + LEFT_UNKS_3J:
            for (r, j, _) in apps:
                if (r, j) not in unk_t:
                    unk_t[(r, j)] = np.array([e["ts_c"][r].get(j, 0j) for e in self.bank_3j])
        self._np_cache = {"n": n, "U0": U0, "U1": U1, "U2": U2, "t2_02": t2_02, "fix_sum": fix_sum, "unk_t": unk_t}
        return self._np_cache

    def try_bank_3j(self, wc_r, wc_i, rw_F, uR_p, pL):
        n = len(self.bank_3j)
        if n == 0:
            return -1
        bc = self._sync_np()
        ecR = complex(float(uR_p["ec"][0]), float(uR_p["ec"][1])); deR = float(uR_p["de"]); rR_hi = float(uR_p["r_hi"])
        sign_ok = (np.real(bc["t2_02"] * ecR) + np.abs(bc["t2_02"]) * deR <= GAMMA0 * bc["U2"] - 1e-7)
        if not np.any(sign_ok):
            return -1
        wc = complex(float(wc_r), float(wc_i)); rw = float(rw_F)
        wp = _pow_discs_f(wc, rw, 6)
        uRp = _pow_discs_f(complex(float(uR_p["ux"]), float(uR_p["uy"])), float(uR_p["ru"]), 6)
        mon = {}
        for ex in ALL_EXPS_3J:
            pw, puR = ex
            c, rad = wp[pw]
            if puR > 0: c, rad = _mul_disc_f(c, rad, *uRp[puR])
            mon[ex] = (c, rad)
        lb = rR_hi * (np.real(bc["t2_02"] * ecR) - np.abs(bc["t2_02"]) * deR)
        for ex, arr in bc["fix_sum"].items():
            c, rad = mon[ex]
            lb = lb + np.real(arr * c)
            if rad > 0: lb = lb - np.abs(arr) * rad
        bnds = {"vR": rR_hi * float(uR_p["v_max"]), "b32R": rR_hi * float(self.beta_32_F), "bmaxR": rR_hi * float(self.beta_max_F)}
        for tag, apps in RIGHT_UNKS_3J:
            fb = bnds[tag]; s = np.zeros(n, dtype=np.complex128)
            for (r, j, ex) in apps:
                arr = bc["unk_t"][(r, j)]; c, rad = mon[ex]; s = s + arr * c
                if rad > 0: lb = lb - fb * np.abs(arr) * rad
            lb = lb - fb * np.abs(s)
        cL_F, rL_F = self.profiles[pL]
        for k, apps in LEFT_UNKS_3J:
            cLc = complex(float(cL_F[k][0]), float(cL_F[k][1])); rLk = float(rL_F[k]); abL = abs(cLc) + rLk
            s = np.zeros(n, dtype=np.complex128)
            for (r, j, ex) in apps:
                arr = bc["unk_t"][(r, j)]; c, rad = mon[ex]; s = s + arr * c
                if rad > 0: lb = lb - abL * np.abs(arr) * rad
            lb = lb + np.real(s * cLc) - np.abs(s) * rLk
        rhs = GAMMA0 * (bc["U0"] + bc["U1"] + rR_hi * bc["U2"])
        margin = lb - rhs
        cands = np.flatnonzero(sign_ok & (margin > 1e-6))
        if len(cands) == 0:
            return -1
        cands = cands[np.argsort(-margin[cands])]
        for wid in cands[:6]:
            wid = int(wid); e = self.bank_3j[wid]
            ok, _ = verify_3jump_Q(wc_r, wc_i, rw_F, uR_p, cL_F, rL_F, e["ts_F"], e["Us_F"], self.beta_32_F, self.beta_max_F)
            if ok:
                return wid
        return -1

    def _get_trig_block(self, N_th, n_gon):
        key = (N_th, n_gon)
        if key not in self._lp_base:
            c_gon = math.cos(math.pi / n_gon)
            phis = np.linspace(0, 2 * np.pi, n_gon, endpoint=False)
            th = np.linspace(0, 2 * np.pi, N_th, endpoint=False)
            ep_arr = np.exp(1j * phis)
            B_poly = np.zeros((3 * N_th * n_gon, O_ERR_3J))
            row_i = 0
            for r in range(3):
                ks_r = KS_3J[r]; off_r = OFFS_3J[r]; nr = NS_3J[r]
                for ti in range(N_th):
                    t_val = th[ti]
                    for j_idx, j in enumerate(ks_r):
                        c = ep_arr * np.exp(-1j * j * t_val)
                        B_poly[row_i:row_i + n_gon, off_r + j_idx] += c.real
                        B_poly[row_i:row_i + n_gon, off_r + nr + j_idx] += -c.imag
                    row_i += n_gon
            self._lp_base[key] = (c_gon, ep_arr, B_poly)
        return self._lp_base[key]

    def solve_3jump_LP(self, wc_r, wc_i, rw_F, uR_p, pL, thorough=True):
        cL_F, rL_F = self.profiles[pL]
        wc = complex(float(wc_r), float(wc_i)); rw = float(rw_F)
        ecR = complex(float(uR_p["ec"][0]), float(uR_p["ec"][1])); deR = float(uR_p["de"]); rR_hi = float(uR_p["r_hi"])
        wp = _pow_discs_f(wc, rw, 6)
        uRp = _pow_discs_f(complex(float(uR_p["ux"]), float(uR_p["uy"])), float(uR_p["ru"]), 6)
        mon = {}
        for ex in ALL_EXPS_3J:
            pw, puR = ex
            c, rad = wp[pw]
            if puR > 0: c, rad = _mul_disc_f(c, rad, *uRp[puR])
            mon[ex] = (c, rad)

        A_eq_terms = []; err_terms = []
        ir0 = OFFS_3J[2] + IDX_3J[2][0]; ii0 = ir0 + NS_3J[2]
        ir2 = OFFS_3J[2] + IDX_3J[2][2]; ii2 = ir2 + NS_3J[2]
        A_eq_terms += [(ir0, ii0, rR_hi * ecR), (ir2, ii2, rR_hi * ecR)]
        if deR > 0:
            err_terms.append(([(ir0, ii0, 1.0), (ir2, ii2, 1.0)], rR_hi * deR))
        for ex, rj_list in FIXED_BY_EXP_3J.items():
            c, rad = mon[ex]; clist = []
            for (r, j) in rj_list:
                ir = OFFS_3J[r] + IDX_3J[r][j]; ii = ir + NS_3J[r]
                A_eq_terms.append((ir, ii, c)); clist.append((ir, ii, 1.0))
            if rad > 0: err_terms.append((clist, rad))
        bnds = {"vR": rR_hi * float(uR_p["v_max"]), "b32R": rR_hi * float(self.beta_32_F), "bmaxR": rR_hi * float(self.beta_max_F)}
        for tag, apps in RIGHT_UNKS_3J:
            fb = bnds[tag]; clist = []
            for (r, j, ex) in apps:
                ir = OFFS_3J[r] + IDX_3J[r][j]; ii = ir + NS_3J[r]; c, rad = mon[ex]
                clist.append((ir, ii, c))
                if rad > 0: err_terms.append(([(ir, ii, 1.0)], fb * rad))
            err_terms.append((clist, fb))
        for k, apps in LEFT_UNKS_3J:
            cLc = complex(float(cL_F[k][0]), float(cL_F[k][1])); rLk = float(rL_F[k]); abL = abs(cLc) + rLk
            clist = []
            for (r, j, ex) in apps:
                ir = OFFS_3J[r] + IDX_3J[r][j]; ii = ir + NS_3J[r]; c, rad = mon[ex]
                if cLc != 0j:
                    A_eq_terms.append((ir, ii, c * cLc))
                clist.append((ir, ii, c))
                if rad > 0: err_terms.append(([(ir, ii, 1.0)], abL * rad))
            if rLk > 0: err_terms.append((clist, rLk))

        n_err = len(err_terms)
        cfgs = ((32, 16, 256), (64, 28, 512)) if thorough else ((32, 16, 256),)
        for (N_th, n_gon, den_cur) in cfgs:
            o_m = O_ERR_3J + n_err; nv = o_m + 3 * N_th
            c_gon, ep_arr, B_poly = self._get_trig_block(N_th, n_gon)
            n_erows = n_err * n_gon; n_trows = 3 * N_th * n_gon
            A_ub = np.zeros((n_erows + n_trows, nv)); row_i = 0
            for ie, (clist, _) in enumerate(err_terms):
                for (ir, ii, mult) in clist:
                    c = ep_arr * mult
                    A_ub[row_i:row_i + n_gon, ir] += c.real
                    A_ub[row_i:row_i + n_gon, ii] += -c.imag
                A_ub[row_i:row_i + n_gon, O_ERR_3J + ie] = -c_gon; row_i += n_gon
            A_ub[n_erows:, :O_ERR_3J] = B_poly
            for k_m in range(3 * N_th):
                A_ub[n_erows + k_m * n_gon : n_erows + (k_m + 1) * n_gon, o_m + k_m] = -c_gon
            A_eq = np.zeros((1, nv))
            for (ir, ii, c) in A_eq_terms:
                A_eq[0, ir] += c.real; A_eq[0, ii] += -c.imag
            for ie, (_, wt) in enumerate(err_terms):
                A_eq[0, O_ERR_3J + ie] = -wt
            c_obj = np.zeros(nv)
            c_obj[o_m:o_m + 2 * N_th] = 1.0 / N_th
            c_obj[o_m + 2 * N_th:o_m + 3 * N_th] = rR_hi / N_th
            res = linprog(c_obj, A_ub=A_ub, b_ub=np.zeros(n_erows + n_trows), A_eq=A_eq, b_eq=np.array([1.0]),
                          bounds=[(None, None)] * O_ERR_3J + [(0.0, None)] * (nv - O_ERR_3J), method="highs")
            if not res.success or res.fun * c_gon >= 1.0 / GAMMA0 + 0.0004:
                return -1
            sc = max(1e-6, float(np.max(np.abs(res.x[:O_ERR_3J]))))
            x = res.x / sc
            ts_F = []
            for r in range(3):
                off_r = OFFS_3J[r]; nr = NS_3J[r]; t_d = {}
                for j_idx, j in enumerate(KS_3J[r]):
                    kr = Fraction(round(x[off_r + j_idx] * den_cur), den_cur)
                    ki = Fraction(round(x[off_r + nr + j_idx] * den_cur), den_cur)
                    t_d[j] = (kr, ki)
                ts_F.append(t_d)
            Us_F = []; ws_list = []
            for r in range(3):
                Ur, wsr = self.auto_L1_opt(ts_F[r], M=192, w_den=2048)
                Us_F.append(Ur); ws_list.append(wsr)
            ok, _ = verify_3jump_Q(wc_r, wc_i, rw_F, uR_p, cL_F, rL_F, ts_F, Us_F, self.beta_32_F, self.beta_max_F)
            if ok:
                return self._add_bank(ts_F, Us_F, ws_list)
        return -1

    def solve_u_node(self, cx, cy, hw, boxR, pL):
        uR_p = self.get_u_polar(*boxR)
        if uR_p is None:
            return {"t": "dead"}
        huR = boxR[2]
        if huR < Fraction(1, 4):
            w = self.try_bank_3j(cx, cy, self.r_by_h[hw], uR_p, pL)
            if w < 0:
                w = self.solve_3jump_LP(cx, cy, self.r_by_h[hw], uR_p, pL, thorough=(huR <= Fraction(1, 32)))
            if w >= 0:
                return {"t": "leaf", "w": w}
        def do_spR():
            h2 = huR / 2; ux, uy = boxR[0], boxR[1]
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            return {"t": "spR", "k": [self.solve_u_node(cx, cy, hw, kb, pL) for kb in kids]}
        def do_spW():
            h2 = hw / 2
            return {"t": "spW", "k": [self.solve_u_node(cx + sx * h2, cy + sy * h2, h2, boxR, pL)
                                      for sx in (-1, 1) for sy in (-1, 1)]}
        if huR > Fraction(1, 32):
            return do_spR()
        if pL in self.children and pL == "ANY_ND":
            return {"t": "spL", "pL": pL, "subs": [self.solve_u_node(cx, cy, hw, boxR, ch) for ch in self.children[pL]]}
        if huR > Fraction(1, 64):
            return do_spR()
        if hw > Fraction(1, 64):
            return do_spW()
        if pL in self.children:
            return {"t": "spL", "pL": pL, "subs": [self.solve_u_node(cx, cy, hw, boxR, ch) for ch in self.children[pL]]}
        if huR > Fraction(1, 128):
            return do_spR()
        if hw > Fraction(1, 128):
            return do_spW()
        raise RuntimeError(f"FAILED 3-jump node at w=({cx},{cy},hw={hw}) R={boxR} pL={pL}")

    def solve_box_3jump(self, cx, cy, hw):
        roots = [
            (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
            (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)),
        ]
        return {"type": "nd_3jump_tree", "k": [self.solve_u_node(cx, cy, hw, rb, "ANY_ND") for rb in roots]}
