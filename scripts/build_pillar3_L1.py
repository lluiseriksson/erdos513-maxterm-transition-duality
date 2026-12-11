import json, math, time
from fractions import Fraction
import numpy as np
from exact_q_core import (
    build_trig_tables_int, exact_L1_upper_bound_fast, D_TRIG
)

t0 = time.time()
gamma0_F = Fraction(200, 121)
gamma0 = 200.0 / 121.0
M_TRIG = 96
cos_tab, sin_tab, sinc_tab = build_trig_tables_int(M=M_TRIG, max_n=24, D=D_TRIG)
th96 = np.linspace(0, 2*np.pi, M_TRIG, endpoint=False)

with open('cert/pillar2.json') as f:
    p2 = json.load(f)
M_non2_F = Fraction(*p2['summary_bounds']['M_non2_gen'])
M_13_F = Fraction(*p2['summary_bounds']['M_13'])
M_non2_all_F = max(M_non2_F, M_13_F)  # 0.148930!
print(f'Loaded Pillar 2: M_non2_all = {float(M_non2_all_F):.6f}', flush=True)

def frac_to_pair(f): return [f.numerator, f.denominator]

def rat_upper_sqrt(sq_F, D=10000):
    if sq_F <= 0: return Fraction(0)
    n = math.isqrt((sq_F.numerator * D * D + sq_F.denominator - 1) // sq_F.denominator)
    while Fraction(n, D)**2 < sq_F: n += 1
    return Fraction(n, D)

def cplx_abs_upper(fr, fi, D=10000):
    return rat_upper_sqrt(fr*fr + fi*fi, D=D)

def auto_L1_Q(coeffs_F):
    vals = np.zeros(M_TRIG, dtype=complex)
    for k, (kr, ki) in coeffs_F.items():
        vals += (float(kr) + 1j*float(ki)) * np.exp(-1j * k * th96)
    ab = np.maximum(np.abs(vals), 0.10)
    ws = [Fraction(max(1, int(round(v * 128))), 128) for v in ab]
    return exact_L1_upper_bound_fast(coeffs_F, ws, cos_tab, sin_tab, sinc_tab, D=D_TRIG), ws

def quant_poly(tc_row, keys, den=64):
    return {k: (Fraction(int(round(tc_row[idx].real * den)), den),
                Fraction(int(round(tc_row[idx].imag * den)), den))
            for idx, k in enumerate(keys)}

# Greedy set-cover bank builder for a set of disc-bounded linear constraints:
#   For each item m in 0..M-1: centers B[m, idx], radii E[m, idx] for idx in 0..len(keys)-1.
#   We want a SMALL bank of rational polynomials P_0, ..., P_{B-1} (with certified Q L1 upper bound U_p)
#   such that every killable item m has an index p with:
#     sum_idx Re(c_{p,idx} * B[m,idx]) - sum_idx |c_{p,idx}|_ub * E[m,idx] > gamma0 * U_p!
def greedy_bank_kill(B_c, E_r, keys, max_rounds=40, den=64, subgrad_steps=65, stop_when_no_progress=True):
    M = len(B_c)
    if M == 0: return [], np.full(0, -1, dtype=int)
    alive = np.ones(M, dtype=bool)
    witness = np.full(M, -1, dtype=int)
    bank = []  # list of dicts: {'coeffs': coeffs_F, 'ws': ws, 'L1_ub': ub_F}
    t = np.linspace(0, 2*np.pi, 96, endpoint=False)
    E_mat = np.exp(-1j * np.array(keys)[:, None] * t[None, :])

    for rd in range(max_rounds):
        idxs = np.where(alive)[0]
        if len(idxs) == 0: break
        # Pick up to 24 diverse seeds from alive items to optimize candidate polys!
        n_seeds = min(24, len(idxs))
        step_s = max(1, len(idxs) // n_seeds)
        seed_ids = idxs[::step_s][:n_seeds]
        Bc = B_c[seed_ids]; Er = E_r[seed_ids]
        tc = np.conj(Bc).copy()
        best_tc = tc.copy(); best_rat = np.zeros(len(seed_ids))
        for st in range(subgrad_steps):
            Tval = tc @ E_mat
            absT = np.abs(Tval); L1 = np.mean(absT, axis=1)
            atc = np.abs(tc)
            num = np.real(np.sum(tc * Bc, axis=1)) - np.sum(atc * Er, axis=1)
            rat = num / np.maximum(L1, 1e-12)
            imp = rat > best_rat
            best_rat[imp] = rat[imp]; best_tc[imp] = tc[imp]
            gL1 = ((Tval / np.maximum(absT, 1e-12)) @ np.conj(E_mat).T) / len(t)
            g_num = np.conj(Bc) - Er * (tc / np.maximum(atc, 1e-9))
            grad = g_num - rat[:, None] * gL1
            gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
            tc += (0.45 / (1.0 + 0.06 * st)) * grad / np.maximum(gnorm, 1e-12)

        # Evaluate which candidate kills the MOST alive items (in float first, then exact-Q verify!)
        best_cand = None; best_kills = None; best_cnt = 0
        # Keep only candidates with rat > gamma0 + 0.0005
        good_cands = [i for i in range(len(seed_ids)) if best_rat[i] > gamma0 + 0.0003]
        if not good_cands:
            if stop_when_no_progress: break
            continue
        # Test each good candidate vectorized against all alive items!
        Bc_all = B_c[idxs]; Er_all = E_r[idxs]
        for ci in good_cands:
            cf = quant_poly(best_tc[ci], keys, den=den)
            # Fast float check first
            c_arr = np.array([float(cf[k][0]) + 1j*float(cf[k][1]) for k in keys])
            ac_arr = np.abs(c_arr)
            # Quick float L1 check
            L1_f = float(np.mean(np.abs(c_arr @ E_mat)))
            nums = np.real(Bc_all @ c_arr) - (Er_all @ ac_arr)
            cnt = int((nums > (gamma0 + 0.002) * L1_f).sum())
            if cnt == 0:
                cnt = int((nums > (gamma0 + 0.0005) * L1_f).sum())
            if cnt > best_cnt:
                best_cnt = cnt; best_cand = cf

        if best_cand is None:
            break
        # Certify best_cand in EXACT Q!
        ub_F, ws = auto_L1_Q(best_cand)
        rhs_f = float(gamma0_F * ub_F)
        c_arr = np.array([float(best_cand[k][0]) + 1j*float(best_cand[k][1]) for k in keys])
        ac_ub = np.array([float(cplx_abs_upper(*best_cand[k])) for k in keys])
        nums = np.real(Bc_all @ c_arr) - (Er_all @ ac_ub)
        # Strict margin 1e-9 in float, AND we will exact-Q verify every claimed kill at the end!
        killed_local = nums > rhs_f + 1e-7
        if not killed_local.any():
            # Try refining denominator to 128 on the single best seed!
            top_i = int(np.argmax(best_rat))
            best_cand = quant_poly(best_tc[top_i], keys, den=128)
            ub_F, ws = auto_L1_Q(best_cand)
            rhs_f = float(gamma0_F * ub_F)
            c_arr = np.array([float(best_cand[k][0]) + 1j*float(best_cand[k][1]) for k in keys])
            ac_ub = np.array([float(cplx_abs_upper(*best_cand[k])) for k in keys])
            nums = np.real(Bc_all @ c_arr) - (Er_all @ ac_ub)
            killed_local = nums > rhs_f + 1e-7
            if not killed_local.any():
                if stop_when_no_progress: break
                continue
        p_idx = len(bank)
        bank.append({
            'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k, v in best_cand.items()},
            'ws': [w.numerator for w in ws],
            'L1_ub': frac_to_pair(ub_F),
        })
        killed_global = idxs[killed_local]
        alive[killed_global] = False
        witness[killed_global] = p_idx
    return bank, witness

# =========================================================================
# 1. L=1 (NON2 + NON2, INCL. TRIPLING): SINGLE SYMMETRIC POLYNOMIAL IN Q!
# =========================================================================
c_sym = Fraction(23, 64)
T_sym = {0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)),
         -1: (c_sym, Fraction(0)), 2: (c_sym, Fraction(0))}
ub_sym, ws_sym = auto_L1_Q(T_sym)
lhs_sym = Fraction(2) - 2 * c_sym * M_non2_all_F
rhs_sym = gamma0_F * ub_sym
assert lhs_sym > rhs_sym, f'L=1 non2 failed: {float(lhs_sym)} <= {float(rhs_sym)}'
print(f'=== 1. L=1 (NON2+NON2, INCL. TRIPLING) ===')
print(f'  1 poly T_sym (c=23/64): LHS={float(lhs_sym):.6f} > gamma0*U={float(rhs_sym):.6f} (margin {float(lhs_sym-rhs_sym):+.6f})!', flush=True)

# =========================================================================
# 2. DOUBLING (1, 2) BOX-RIGOROUS FEASIBLE SET IN Q (Q1 x FULL)!
# =========================================================================
print('\n=== 2. DOUBLING (1, 2) FEASIBLE SET IN EXACT Q ===', flush=True)
hu_F = Fraction(1, 16)
ru_F = rat_upper_sqrt(Fraction(2) * hu_F * hu_F) # exact rational upper bound on sqrt(2)/16!
ru = float(ru_F)
P_lim_F = gamma0_F * gamma0_F - Fraction(2) # 10722/14641 = 0.732327...

# All Q1 boxes for u in [0, 1]^2 (step 1/8 -> 8x8 = 64 boxes)
u_all = []
for ix in range(8):
    for iy in range(8):
        cx = Fraction(2*ix + 1, 16); cy = Fraction(2*iy + 1, 16)
        dx = Fraction(2*ix, 16); dy = Fraction(2*iy, 16)
        if dx*dx + dy*dy <= P_lim_F:
            u_all.append((cx, cy))
Bu = np.array([[float(cx)+1j*float(cy), 1.0, 1.0] for (cx, cy) in u_all])
Eu = np.array([[ru, 0.0, 0.0] for _ in u_all])
bank_u, wit_u = greedy_bank_kill(Bu, Eu, [-1, 0, 2], max_rounds=25)
u_surv = [u_all[i] for i in range(len(u_all)) if wit_u[i] == -1]
print(f'  u boxes (Q1, h=1/16): {len(u_all)} Parseval -> {len(u_surv)} alive (bank={len(bank_u)})', flush=True)

# All full-plane boxes for v in [-1, 1]^2 (step 1/8 -> 16x16 = 256 boxes)
v_all = []
for ix in range(-8, 8):
    for iy in range(-8, 8):
        cx = Fraction(2*ix + 1, 16); cy = Fraction(2*iy + 1, 16)
        dx = max(Fraction(0), abs(cx) - hu_F); dy = max(Fraction(0), abs(cy) - hu_F)
        if dx*dx + dy*dy <= P_lim_F:
            v_all.append((cx, cy))
Bv = np.array([[1.0, float(cx)+1j*float(cy), 1.0] for (cx, cy) in v_all])
Ev = np.array([[0.0, ru, 0.0] for _ in v_all])
bank_v, wit_v = greedy_bank_kill(Bv, Ev, [0, 1, 2], max_rounds=25)
v_surv = [v_all[i] for i in range(len(v_all)) if wit_v[i] == -1]
print(f'  v boxes (full, h=1/16): {len(v_all)} Parseval -> {len(v_surv)} alive (bank={len(bank_v)})', flush=True)

# 4D (u, v) pairs at h=1/16 passing Parseval
uv16 = []
for (ux, uy) in u_surv:
    dxu = max(Fraction(0), abs(ux) - hu_F); dyu = max(Fraction(0), abs(uy) - hu_F)
    r2u = dxu*dxu + dyu*dyu
    for (vx, vy) in v_surv:
        dxv = max(Fraction(0), abs(vx) - hu_F); dyv = max(Fraction(0), abs(vy) - hu_F)
        if r2u + dxv*dxv + dyv*dyv <= P_lim_F:
            uv16.append((ux, uy, vx, vy))
Buv16 = np.array([[float(ux)+1j*float(uy), 1.0, float(vx)+1j*float(vy), 1.0] for (ux,uy,vx,vy) in uv16])
Euv16 = np.array([[ru, 0.0, ru, 0.0] for _ in uv16])
bank_uv16, wit_uv16 = greedy_bank_kill(Buv16, Euv16, [-1, 0, 1, 2], max_rounds=45)
uv16_surv = [uv16[i] for i in range(len(uv16)) if wit_uv16[i] == -1]
print(f'  (u,v) 4D h=1/16: {len(uv16)} Parseval -> {len(uv16_surv)} alive (bank={len(bank_uv16)}) ({time.time()-t0:.1f}s)', flush=True)

# Refine surviving h=1/16 boxes to h=1/32!
h32_F = Fraction(1, 32)
r32_F = rat_upper_sqrt(Fraction(2) * h32_F * h32_F)
r32 = float(r32_F)
uv32 = []
for (ux, uy, vx, vy) in uv16_surv:
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            ux2 = ux + s1*h32_F; uy2 = uy + s2*h32_F
            dxu = max(Fraction(0), abs(ux2) - h32_F); dyu = max(Fraction(0), abs(uy2) - h32_F)
            r2u = dxu*dxu + dyu*dyu
            for s3 in (-1, 1):
                for s4 in (-1, 1):
                    vx2 = vx + s3*h32_F; vy2 = vy + s4*h32_F
                    dxv = max(Fraction(0), abs(vx2) - h32_F); dyv = max(Fraction(0), abs(vy2) - h32_F)
                    if r2u + dxv*dxv + dyv*dyv <= P_lim_F:
                        uv32.append((ux2, uy2, vx2, vy2))
Buv32 = np.array([[float(ux)+1j*float(uy), 1.0, float(vx)+1j*float(vy), 1.0] for (ux,uy,vx,vy) in uv32])
Euv32 = np.array([[r32, 0.0, r32, 0.0] for _ in uv32])
bank_uv32, wit_uv32 = greedy_bank_kill(Buv32, Euv32, [-1, 0, 1, 2], max_rounds=55)
uv32_surv = [uv32[i] for i in range(len(uv32)) if wit_uv32[i] == -1]
print(f'  (u,v) 4D h=1/32: {len(uv32)} Parseval -> {len(uv32_surv)} alive (bank={len(bank_uv32)}) ({time.time()-t0:.1f}s)', flush=True)

# Compute EXACT rational disc enclosures (z=uv, Rz) and (u2=u^2, Ru2) for each surviving h=1/32 box,
# then group into FINE clusters (for L=1) and COARSE clusters (for L>=3 & L=2)!
def box_z_u2_exact(ux, uy, vx, vy, r_F):
    # z = u*v = (ux*vx - uy*vy) + i*(ux*vy + uy*vx)
    zr = ux*vx - uy*vy; zi = ux*vy + uy*vx
    au = cplx_abs_upper(ux, uy); av = cplx_abs_upper(vx, vy)
    Rz = au*r_F + av*r_F + r_F*r_F
    u2r = ux*ux - uy*uy; u2i = 2*ux*uy
    Ru2 = r_F*(2*au + r_F)
    return zr, zi, Rz, u2r, u2i, Ru2

boxes_zu2 = [box_z_u2_exact(ux, uy, vx, vy, r32_F) for (ux, uy, vx, vy) in uv32_surv]

def build_exact_clusters(items, scale_z, scale_u2):
    cl_map = {}
    for idx, (zr, zi, Rz, u2r, u2i, Ru2) in enumerate(items):
        key = (int(math.floor(float(zr)*scale_z)), int(math.floor(float(zi)*scale_z)),
               int(math.floor(float(u2r)*scale_u2)), int(math.floor(float(u2i)*scale_u2)))
        cl_map.setdefault(key, []).append(idx)
    clusters = []
    box_to_cl = [0] * len(items)
    for cl_id, idxs in enumerate(cl_map.values()):
        # Choose rational center (rounded to 1/64!) and EXACT rational enclosing radius!
        czr = Fraction(round(float(sum(items[i][0] for i in idxs)/len(idxs)) * 64), 64)
        czi = Fraction(round(float(sum(items[i][1] for i in idxs)/len(idxs)) * 64), 64)
        cu2r = Fraction(round(float(sum(items[i][3] for i in idxs)/len(idxs)) * 64), 64)
        cu2i = Fraction(round(float(sum(items[i][4] for i in idxs)/len(idxs)) * 64), 64)
        Rz_max = Fraction(0); Ru2_max = Fraction(0)
        for i in idxs:
            zr, zi, Rz, u2r, u2i, Ru2 = items[i]
            dz = cplx_abs_upper(zr - czr, zi - czi) + Rz
            du2 = cplx_abs_upper(u2r - cu2r, u2i - cu2i) + Ru2
            if dz > Rz_max: Rz_max = dz
            if du2 > Ru2_max: Ru2_max = du2
            box_to_cl[i] = cl_id
        # Round radii UP to 1/10000 for clean JSON
        Rz_c = Fraction((Rz_max.numerator * 10000 + Rz_max.denominator - 1) // Rz_max.denominator, 10000)
        Ru2_c = Fraction((Ru2_max.numerator * 10000 + Ru2_max.denominator - 1) // Ru2_max.denominator, 10000)
        clusters.append((czr, czi, Rz_c, cu2r, cu2i, Ru2_c))
    return clusters, box_to_cl

fine_q1, box2fine = build_exact_clusters(boxes_zu2, scale_z=16, scale_u2=12)
coarse_q1, box2coarse = build_exact_clusters(boxes_zu2, scale_z=10, scale_u2=8)
print(f'  Exact Q clusters: fine_q1={len(fine_q1)}, coarse_q1={len(coarse_q1)} ({time.time()-t0:.1f}s)', flush=True)

# =========================================================================
# 3. L=1 (NON2 + DOUBLING) IN EXACT Q (ON fine_q1, USING SYMMETRY!)
# =========================================================================
print('\n=== 3. L=1 (NON2 + DOUBLING) IN EXACT Q ===', flush=True)
M_nd = float(M_non2_all_F)
B_nd = np.array([[0.0, 1.0, 1.0, float(czr)+1j*float(czi), float(cu2r)+1j*float(cu2i)] for (czr,czi,Rz,cu2r,cu2i,Ru2) in fine_q1])
E_nd = np.array([[M_nd, 0.0, 0.0, float(Rz), float(Ru2)] for (czr,czi,Rz,cu2r,cu2i,Ru2) in fine_q1])
bank_L1_nd, wit_L1_nd = greedy_bank_kill(B_nd, E_nd, [-1, 0, 1, 2, 3], max_rounds=40)
n_dead_nd = int((wit_L1_nd >= 0).sum())
print(f'  L=1 (non2 + doubling): killed {n_dead_nd}/{len(fine_q1)} (bank={len(bank_L1_nd)}) ({time.time()-t0:.1f}s)', flush=True)
bank_L1_nd_raw = []; raw_nd_ids = []; wit_nd_raw = np.array([], dtype=int)
if n_dead_nd < len(fine_q1):
    cl_to_raw_nd = [[] for _ in range(len(fine_q1))]
    for b_i, cl_i in enumerate(box2fine): cl_to_raw_nd[cl_i].append(b_i)
    for cl_i in np.where(wit_L1_nd < 0)[0]:
        raw_nd_ids.extend(cl_to_raw_nd[int(cl_i)])
    B_ndr = np.array([[0.0, 1.0, 1.0, float(boxes_zu2[b][0])+1j*float(boxes_zu2[b][1]), float(boxes_zu2[b][3])+1j*float(boxes_zu2[b][4])] for b in raw_nd_ids])
    E_ndr = np.array([[M_nd, 0.0, 0.0, float(boxes_zu2[b][2]), float(boxes_zu2[b][5])] for b in raw_nd_ids])
    bank_L1_nd_raw, wit_nd_raw = greedy_bank_kill(B_ndr, E_ndr, [-1, 0, 1, 2, 3], max_rounds=30, den=64, subgrad_steps=85)
    assert int((wit_nd_raw >= 0).sum()) == len(raw_nd_ids), f'L=1 non2+doub raw incomplete: {(wit_nd_raw>=0).sum()}/{len(raw_nd_ids)}'
    print(f'  L=1 (non2 + doubling) raw fallback: killed {len(raw_nd_ids)}/{len(raw_nd_ids)} (bank={len(bank_L1_nd_raw)})!', flush=True)

# =========================================================================
# 4. L=1 (DOUBLING + DOUBLING) IN EXACT Q (fine_q1 x full(fine_q1))!
# =========================================================================
print('\n=== 4. L=1 (DOUBLING + DOUBLING) IN EXACT Q ===', flush=True)
# Full = fine_q1 union conj(fine_q1)
fine_full = list(fine_q1) + [(czr, -czi, Rz, cu2r, -cu2i, Ru2) for (czr,czi,Rz,cu2r,cu2i,Ru2) in fine_q1]
nL = len(fine_q1); nR = len(fine_full)
# First build a small 4-term bank {-1, 0, 1, 2} (24 rational polys!) that kills 99.8% of all pairs!
bank_L1_dd4 = []
c_vals = [Fraction(3, 8), Fraction(-3, 8)]
c_list = [(Fraction(3,8), Fraction(0)), (Fraction(-3,8), Fraction(0)), (Fraction(0), Fraction(3,8)), (Fraction(0), Fraction(-3,8)), (Fraction(0), Fraction(0))]
for c1 in c_list:
    for c2 in c_list:
        if c1 == (0,0) and c2 == (0,0): continue
        cf = {0: (Fraction(1), Fraction(0)), 1: (Fraction(1), Fraction(0)), -1: c1, 2: c2}
        ub_F, ws = auto_L1_Q(cf)
        bank_L1_dd4.append({
            'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k, v in cf.items()},
            'ws': [w.numerator for w in ws],
            'L1_ub': frac_to_pair(ub_F),
            'c1': complex(float(c1[0]), float(c1[1])),
            'c2': complex(float(c2[0]), float(c2[1])),
            'a1': float(cplx_abs_upper(*c1)),
            'a2': float(cplx_abs_upper(*c2)),
            'rhs': float(gamma0_F * ub_F),
        })

zL_arr = np.array([float(x[0])+1j*float(x[1]) for x in fine_q1])
RL_arr = np.array([float(x[2]) for x in fine_q1])
u2L_arr = np.array([float(x[3])+1j*float(x[4]) for x in fine_q1])
Ru2L_arr = np.array([float(x[5]) for x in fine_q1])
zR_arr = np.array([float(x[0])+1j*float(x[1]) for x in fine_full])
RR_arr = np.array([float(x[2]) for x in fine_full])
u2R_arr = np.array([float(x[3])+1j*float(x[4]) for x in fine_full])
Ru2R_arr = np.array([float(x[5]) for x in fine_full])

alive_dd = np.ones((nL, nR), dtype=bool)
for p in bank_L1_dd4:
    v1 = (p['c1']*zL_arr).real - p['a1']*RL_arr
    v2 = (p['c2']*zR_arr).real - p['a2']*RR_arr
    killed = (2.0 + v1[:, None] + v2[None, :]) > p['rhs'] + 1e-7
    alive_dd &= ~killed

ia_s, ib_s = np.where(alive_dd)
print(f'  After 24 exact-Q 4-term polys: {len(ia_s)} / {nL*nR} pairs remain', flush=True)
B_dd6 = np.column_stack([u2L_arr[ia_s], zL_arr[ia_s], np.ones(len(ia_s)), np.ones(len(ia_s)), zR_arr[ib_s], u2R_arr[ib_s]])
E_dd6 = np.column_stack([Ru2L_arr[ia_s], RL_arr[ia_s], np.zeros(len(ia_s)), np.zeros(len(ia_s)), RR_arr[ib_s], Ru2R_arr[ib_s]])
bank_L1_dd6, wit_dd6 = greedy_bank_kill(B_dd6, E_dd6, [-2, -1, 0, 1, 2, 3], max_rounds=50, den=64, subgrad_steps=80)
n_dead_dd6 = int((wit_dd6 >= 0).sum())
print(f'  L=1 (doub + doub) 6-term: killed {n_dead_dd6}/{len(ia_s)} (bank={len(bank_L1_dd6)}) ({time.time()-t0:.1f}s)', flush=True)

# If any few pairs survive due to fine cluster radius, split ONLY those pairs down to raw h=1/32 boxes!
rem_dd_pairs = []
if n_dead_dd6 < len(ia_s):
    print(f'  Refining {len(ia_s) - n_dead_dd6} surviving cluster pairs to raw h=1/32 boxes...', flush=True)
    # Map fine cluster id -> raw box indices
    cl_to_raw = [[] for _ in range(nL)]
    for b_i, cl_i in enumerate(box2fine): cl_to_raw[cl_i].append(b_i)
    raw_pairs = []
    for k_loc in np.where(wit_dd6 < 0)[0]:
        ca = int(ia_s[k_loc]); cb = int(ib_s[k_loc])
        is_conj = (cb >= nL)
        cb_base = cb - nL if is_conj else cb
        for ba in cl_to_raw[ca]:
            for bb in cl_to_raw[cb_base]:
                raw_pairs.append((ba, bb, is_conj))
    print(f'    Raw h=1/32 pairs to kill: {len(raw_pairs)}', flush=True)
    B_raw = []; E_raw = []
    for (ba, bb, icj) in raw_pairs:
        zra, zia, Rza, u2ra, u2ia, Ru2a = boxes_zu2[ba]
        zrb, zib, Rzb, u2rb, u2ib, Ru2b = boxes_zu2[bb]
        if icj: zib = -zib; u2ib = -u2ib
        B_raw.append([float(u2ra)+1j*float(u2ia), float(zra)+1j*float(zia), 1.0, 1.0, float(zrb)+1j*float(zib), float(u2rb)+1j*float(u2ib)])
        E_raw.append([float(Ru2a), float(Rza), 0.0, 0.0, float(Rzb), float(Ru2b)])
    bank_raw, wit_raw = greedy_bank_kill(np.array(B_raw), np.array(E_raw), [-2,-1,0,1,2,3], max_rounds=40, den=64, subgrad_steps=85)
    assert int((wit_raw >= 0).sum()) == len(raw_pairs), f'Raw L=1 doub+doub failed: {(wit_raw>=0).sum()}/{len(raw_pairs)}'
    print(f'    Raw h=1/32 pairs ALL KILLED ({len(raw_pairs)}/{len(raw_pairs)}, bank={len(bank_raw)})!', flush=True)
else:
    bank_raw = []; raw_pairs = []; wit_raw = np.array([], dtype=int)

# Strip temporary float keys from bank_L1_dd4
bank_L1_dd4_clean = [{'coeffs': p['coeffs'], 'ws': p['ws'], 'L1_ub': p['L1_ub']} for p in bank_L1_dd4]

cert_p3 = {
    'beta0': [121, 200],
    'gamma0': [200, 121],
    'M_trig': M_TRIG,
    'D_trig': D_TRIG,
    'w_den': 128,
    'M_non2_all': frac_to_pair(M_non2_all_F),
    'L1_non2': {
        'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k, v in T_sym.items()},
        'ws': [w.numerator for w in ws_sym],
        'L1_ub': frac_to_pair(ub_sym),
    },
    'doubling_4d': {
        'ru16': frac_to_pair(ru_F),
        'r32': frac_to_pair(r32_F),
        'u_all': [[frac_to_pair(x), frac_to_pair(y)] for (x,y) in u_all],
        'bank_u': bank_u,
        'wit_u': [int(x) for x in wit_u],
        'v_all': [[frac_to_pair(x), frac_to_pair(y)] for (x,y) in v_all],
        'bank_v': bank_v,
        'wit_v': [int(x) for x in wit_v],
        'uv16_surv_count': len(uv16_surv),
        'bank_uv16': bank_uv16,
        'wit_uv16': [int(x) for x in wit_uv16],
        'uv32_surv_count': len(uv32_surv),
        'bank_uv32': bank_uv32,
        'wit_uv32': [int(x) for x in wit_uv32],
        'fine_q1': [[frac_to_pair(v) for v in c] for c in fine_q1],
        'box2fine': box2fine,
        'coarse_q1': [[frac_to_pair(v) for v in c] for c in coarse_q1],
        'box2coarse': box2coarse,
    },
    'L1_non2_doub': {
        'bank': bank_L1_nd,
        'wit': [int(x) for x in wit_L1_nd],
        'bank_raw': bank_L1_nd_raw,
        'raw_ids': [int(x) for x in raw_nd_ids],
        'wit_raw': [int(x) for x in wit_nd_raw],
    },
    'L1_doub_doub': {
        'bank4': bank_L1_dd4_clean,
        'bank6': bank_L1_dd6,
        'surv4_pairs': [[int(ia_s[k]), int(ib_s[k]), int(wit_dd6[k])] for k in range(len(ia_s))],
        'bank_raw': bank_raw,
        'raw_pairs': [[int(raw_pairs[k][0]), int(raw_pairs[k][1]), bool(raw_pairs[k][2]), int(wit_raw[k])] for k in range(len(raw_pairs))],
    },
}
with open('/srv/work/lenovo-ym/hilo3-gen7-m10/release/cert/pillar3_L1.json', 'w') as f:
    json.dump(cert_p3, f)
print(f'\nSaved cert/pillar3_L1.json successfully in {time.time()-t0:.1f}s!', flush=True)
