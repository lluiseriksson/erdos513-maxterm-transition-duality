import json, math, time
from fractions import Fraction
import numpy as np
from exact_q_core import (
    build_trig_tables_int, exact_L1_upper_bound_fast, D_TRIG
)

t0 = time.time()
gamma0_F = Fraction(200, 121)
gamma0 = 200.0 / 121.0
P_lim_F = gamma0_F * gamma0_F - Fraction(2)
M_TRIG = 96
cos_tab, sin_tab, sinc_tab = build_trig_tables_int(M=M_TRIG, max_n=24, D=D_TRIG)
th96 = np.linspace(0, 2*np.pi, M_TRIG, endpoint=False)

with open('cert/pillar2.json') as f: p2 = json.load(f)
with open('cert/pillar3_L1.json') as f: p3 = json.load(f)

def frac_to_pair(f): return [f.numerator, f.denominator]
def pair_to_frac(p): return Fraction(p[0], p[1])

def rat_upper_sqrt(sq_F, D=10000):
    if sq_F <= 0: return Fraction(0)
    n = math.isqrt((sq_F.numerator * D * D + sq_F.denominator - 1) // sq_F.denominator)
    while Fraction(n, D)**2 < sq_F: n += 1
    return Fraction(n, D)

def rat_lower_sqrt(sq_F, D=10000):
    if sq_F <= 0: return Fraction(0)
    n = math.isqrt((sq_F.numerator * D * D) // sq_F.denominator)
    while Fraction(n + 1, D)**2 <= sq_F: n += 1
    return Fraction(n, D)

def cplx_abs_upper(fr, fi, D=10000):
    return rat_upper_sqrt(fr*fr + fi*fi, D=D)

def round_up_frac(f, D=10000):
    if f <= 0: return Fraction(0)
    return Fraction((f.numerator * D + f.denominator - 1) // f.denominator, D)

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

def quant_poly(tc_row, keys, den=64):
    sc = max(1e-6, float(np.max(np.abs(tc_row))))
    v = tc_row / sc
    return {k: (Fraction(int(round(v[idx].real * den)), den),
                Fraction(int(round(v[idx].imag * den)), den))
            for idx, k in enumerate(keys)}

# Unified non2+tripling caps for L>=3 (EXACT from Pillar 2!):
Rz_nt_F  = max(pair_to_frac(p2['summary_bounds']['M_non2_gen']), pair_to_frac(p2['summary_bounds']['M_13']))
Rb3_nt_F = max(pair_to_frac(p2['summary_bounds']['b3_main']), pair_to_frac(p2['summary_bounds']['b3_2314']), pair_to_frac(p2['summary_bounds']['b3_13']))
Rb4_nt_F = max(pair_to_frac(p2['summary_bounds']['b4_gen']), pair_to_frac(p2['summary_bounds']['b4_13']))
print(f'Unified non2+tripling caps (exact Q): Rz={float(Rz_nt_F):.5f}, Rb3={float(Rb3_nt_F):.5f}, Rb4={float(Rb4_nt_F):.5f}', flush=True)

# Doubling coarse clusters (full = coarse_q1 U conj(coarse_q1)) from Pillar 3!
coarse_q1 = [tuple(pair_to_frac(x) for x in c) for c in p3['doubling_4d']['coarse_q1']]
coarse_full = list(coarse_q1) + [(czr, -czi, Rz, cu2r, -cu2i, Ru2) for (czr,czi,Rz,cu2r,cu2i,Ru2) in coarse_q1]
nC = len(coarse_full)
cz_c_f = np.array([float(x[0])+1j*float(x[1]) for x in coarse_full])
Rz_c_f = np.array([float(x[2]) for x in coarse_full])
cu2_c_f = np.array([float(x[3])+1j*float(x[4]) for x in coarse_full])
Ru2_c_f = np.array([float(x[5]) for x in coarse_full])
print(f'Loaded {nC} exact-Q coarse doubling clusters.', flush=True)

# 1. Exact-Q Midpoint 3-term bank on FULL circle (28 Pythagorean vectors x 3 weights)
pyth = [(pair_to_frac(p[0]), pair_to_frac(p[1])) for p in p2['pyth28']]
mid3_bank = []
for (ux, uy) in pyth:
    for cF in [Fraction(5, 8), Fraction(7, 8), Fraction(9, 8)]:
        cf = {0: (Fraction(1), Fraction(0)), 1: (cF, Fraction(0)), -1: (cF*ux, -cF*uy)}
        ub_F, ws = auto_L1_Q_opt(cf)
        mid3_bank.append({
            'ux': ux, 'uy': uy, 'c': cF, 'L1_ub': ub_F, 'ws': [w.numerator for w in ws],
            'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k, v in cf.items()},
            'rhs': gamma0_F * ub_F,
        })

def box_r2_minmax_Q(cx, cy, h):
    dx0 = max(Fraction(0), abs(cx) - h); dy0 = max(Fraction(0), abs(cy) - h)
    dx1 = abs(cx) + h; dy1 = abs(cy) + h
    return dx0*dx0 + dy0*dy0, dx1*dx1 + dy1*dy1

def mid3_kill_box_Q(cx, cy, h):
    r2min, r2max = box_r2_minmax_Q(cx, cy, h)
    if r2min > P_lim_F: return ('parseval', -1)
    if r2min == 0: return None
    sr_min = rat_lower_sqrt(r2min); sr_max = rat_upper_sqrt(r2max)
    if sr_min == 0: return None
    for idx, p in enumerate(mid3_bank):
        lre = p['ux']*cx + p['uy']*cy - h*(abs(p['ux']) + abs(p['uy']))
        div = sr_max if lre >= 0 else sr_min
        if Fraction(1) + p['c']*sr_min + p['c']*(lre / div) > p['rhs']:
            return ('mid3', idx)
    return None

# Build exact full-plane quadtree covering [-1, 1]^2 down to h = 1/32!
quad_dead = []
boxes32 = []
stack = [(Fraction(0), Fraction(0), Fraction(1))]
while stack:
    cx, cy, h = stack.pop()
    res = mid3_kill_box_Q(cx, cy, h)
    if res is not None:
        quad_dead.append((cx, cy, h, res[0], res[1]))
        continue
    if h > Fraction(1, 32):
        nh = h / 2
        for sx in (-1, 1):
            for sy in (-1, 1): stack.append((cx + sx*nh, cy + sy*nh, nh))
    else:
        boxes32.append((cx, cy, h))
print(f'1. Full-plane quadtree (exact Q): {len(quad_dead)} Parseval/Mid3 dead, {len(boxes32)} alive at h=1/32 ({time.time()-t0:.1f}s)', flush=True)

# Helper: exact rational disc operations (rounded cleanly UP to D=10000 for compactness!)
def disc_mul_Q(c1r, c1i, R1, c2r, c2i, R2):
    cr = c1r*c2r - c1i*c2i; ci = c1r*c2i + c1i*c2r
    R = cplx_abs_upper(c1r, c1i)*R2 + cplx_abs_upper(c2r, c2i)*R1 + R1*R2
    return cr, ci, round_up_frac(R, 10000)

def disc_pow_Q(cr, ci, R, m):
    ar, ai, aR = cr, ci, R
    for _ in range(m - 1): ar, ai, aR = disc_mul_Q(ar, ai, aR, cr, ci, R)
    return ar, ai, aR

def enclose_discs_Q(dlist):
    # dlist: list of (cr, ci, R) Fractions
    if not dlist: return Fraction(0), Fraction(0), Fraction(0)
    # Center rounded to 1/128
    n = len(dlist)
    mr = Fraction(round(float(sum(x[0] for x in dlist)/n) * 128), 128)
    mi = Fraction(round(float(sum(x[1] for x in dlist)/n) * 128), 128)
    Rmax = Fraction(0)
    for (cr, ci, R) in dlist:
        d = cplx_abs_upper(cr - mr, ci - mi) + R
        if d > Rmax: Rmax = d
    return mr, mi, round_up_frac(Rmax, 10000)

# Fast greedy bank builder that returns exact-Q certified shared polynomial bank + witnesses!
def greedy_kill_exact_Q(B_c, E_r, keys, max_polys=60, den=64, subgrad_steps=75):
    M = len(B_c)
    if M == 0: return [], np.full(0, -1, dtype=int)
    alive = np.ones(M, dtype=bool)
    witness = np.full(M, -1, dtype=int)
    bank = []
    t = np.linspace(0, 2*np.pi, 96, endpoint=False)
    E_mat = np.exp(-1j * np.array(keys)[:, None] * t[None, :])

    # First run batch subgradient ONCE on a sample (or all if M <= 4000) to discover strong candidate directions!
    for rd in range(max_polys):
        idxs = np.where(alive)[0]
        if len(idxs) == 0: break
        n_seeds = min(28, len(idxs))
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

        good = [i for i in range(len(seed_ids)) if best_rat[i] > gamma0 + 2e-4]
        if not good: break
        Bc_all = B_c[idxs]; Er_all = E_r[idxs]
        best_cf = None; best_cnt = 0
        for ci in good:
            cf = quant_poly(best_tc[ci], keys, den=den)
            c_arr = np.array([float(cf[k][0]) + 1j*float(cf[k][1]) for k in keys])
            ac_arr = np.abs(c_arr)
            L1_f = float(np.mean(np.abs(c_arr @ E_mat)))
            nums = np.real(Bc_all @ c_arr) - (Er_all @ ac_arr)
            cnt = int((nums > (gamma0 + 1.5e-3) * L1_f).sum())
            if cnt == 0: cnt = int((nums > (gamma0 + 3e-4) * L1_f).sum())
            if cnt > best_cnt: best_cnt = cnt; best_cf = cf
        if best_cf is None: break

        ub_F, ws = auto_L1_Q_opt(best_cf)
        rhs_f = float(gamma0_F * ub_F)
        c_arr = np.array([float(best_cf[k][0]) + 1j*float(best_cf[k][1]) for k in keys])
        ac_ub = np.array([float(cplx_abs_upper(*best_cf[k])) for k in keys])
        nums = np.real(Bc_all @ c_arr) - (Er_all @ ac_ub)
        kloc = nums > rhs_f + 1e-6
        if not kloc.any():
            # Try den=128 on top seed
            top_i = int(np.argmax(best_rat))
            best_cf = quant_poly(best_tc[top_i], keys, den=128)
            ub_F, ws = auto_L1_Q_opt(best_cf)
            rhs_f = float(gamma0_F * ub_F)
            c_arr = np.array([float(best_cf[k][0]) + 1j*float(best_cf[k][1]) for k in keys])
            ac_ub = np.array([float(cplx_abs_upper(*best_cf[k])) for k in keys])
            nums = np.real(Bc_all @ c_arr) - (Er_all @ ac_ub)
            kloc = nums > rhs_f + 1e-6
            if not kloc.any(): break

        p_idx = len(bank)
        bank.append({
            'coeffs': {str(k): [frac_to_pair(v[0]), frac_to_pair(v[1])] for k, v in best_cf.items()},
            'ws': [w.numerator for w in ws],
            'L1_ub': frac_to_pair(ub_F),
        })
        kglob = idxs[kloc]
        alive[kglob] = False
        witness[kglob] = p_idx
    return bank, witness

# Run full exact-Q graph elimination stage on a given box list!
def run_exact_Q_stage(boxes, stage_name, max_rounds=12):
    N = len(boxes)
    # Exact rational box radii r_i >= sqrt(2)*h_i
    h_F = boxes[0][2]
    r_F = rat_upper_sqrt(Fraction(2) * h_F * h_F)
    zc_f = np.array([float(b[0])+1j*float(b[1]) for b in boxes])
    ri_f = np.full(N, float(r_F))
    r2min_Q = [box_r2_minmax_Q(b[0], b[1], b[2])[0] for b in boxes]
    z2_Q = [disc_pow_Q(b[0], b[1], r_F, 2) for b in boxes]
    z3_Q = [disc_pow_Q(b[0], b[1], r_F, 3) for b in boxes]

    # Round 0a: Edge Parseval + 4-term exact-Q
    adj = np.zeros((N, N), dtype=bool)
    for i in range(N):
        for j in range(N):
            if r2min_Q[i] + r2min_Q[j] <= P_lim_F:
                adj[i, j] = True
    ii0, jj0 = np.where(adj)
    B4 = np.column_stack([zc_f[ii0], np.ones(len(ii0)), np.ones(len(ii0)), zc_f[jj0]])
    E4 = np.column_stack([ri_f[ii0], np.zeros(len(ii0)), np.zeros(len(ii0)), ri_f[jj0]])
    bank_r0, wit_r0 = greedy_kill_exact_Q(B4, E4, [-1,0,1,2], max_polys=70, den=64, subgrad_steps=65)
    adj[ii0[wit_r0 >= 0], jj0[wit_r0 >= 0]] = False

    # Round 0b: non2+tripling start_ok / end_ok via 4-term
    Rz_nt_f = float(Rz_nt_F); Rb3_nt_f = float(Rb3_nt_F); Rb4_nt_f = float(Rb4_nt_F)
    B4s = np.column_stack([np.zeros(N), np.ones(N), np.ones(N), zc_f])
    E4s = np.column_stack([np.full(N, Rz_nt_f), np.zeros(N), np.zeros(N), ri_f])
    bank_s0, wit_s0 = greedy_kill_exact_Q(B4s, E4s, [-1,0,1,2], max_polys=25, den=64, subgrad_steps=65)
    sok_nt = (wit_s0 < 0); eok_nt = sok_nt.copy()

    # Round 0c: Doubling boundary pairs (c in 0..nC-1, i in 0..N-1) via 5-term {-2: u2_c, -1: z_c, 0:1, 1:1, 2: z_i}
    # Pre-filter with 4-term Parseval:
    ic_d, ii_d = np.meshgrid(np.arange(nC), np.arange(N), indexing='ij')
    ic_d = ic_d.ravel(); ii_d = ii_d.ravel()
    Bdi = np.column_stack([cu2_c_f[ic_d], cz_c_f[ic_d], np.ones(len(ic_d)), np.ones(len(ic_d)), zc_f[ii_d]])
    Edi = np.column_stack([Ru2_c_f[ic_d], Rz_c_f[ic_d], np.zeros(len(ic_d)), np.zeros(len(ic_d)), ri_f[ii_d]])
    bank_d0, wit_d0 = greedy_kill_exact_Q(Bdi, Edi, [-2,-1,0,1,2], max_polys=55, den=64, subgrad_steps=65)
    doub_L = np.zeros((nC, N), dtype=bool)
    doub_L[ic_d[wit_d0 < 0], ii_d[wit_d0 < 0]] = True
    doub_R = doub_L.copy()

    print(f'\n=== [{stage_name}] N={N}, R0: edges={int(adj.sum())} (bank={len(bank_r0)}), nt_s={int(sok_nt.sum())} (bank={len(bank_s0)}), doub={int(doub_L.sum())} (bank={len(bank_d0)}) ({time.time()-t0:.1f}s) ===', flush=True)

    rounds_cert = []
    for rd in range(1, max_rounds + 1):
        sok = sok_nt | doub_L.any(axis=0)
        eok = eok_nt | doub_R.any(axis=0)
        while True:
            na = adj & (adj.any(0)|sok)[:,None] & (adj.any(1)|eok)[None,:]
            if na.sum() == adj.sum(): break
            adj = na
        if adj.sum() == 0:
            print(f'  [{stage_name}] Round {rd}: >>> COLLAPSED TO 0 EDGES IN EXACT Q! <<< ({time.time()-t0:.1f}s)', flush=True)
            break

        # Exact-Q disc enclosures cm2, cp3, cm3, cp4!
        cm2_Q = [(Fraction(0),Fraction(0),Fraction(0))]*N
        cp3_Q = [(Fraction(0),Fraction(0),Fraction(0))]*N
        cm3_Q = [(Fraction(0),Fraction(0),Fraction(0))]*N
        cp4_Q = [(Fraction(0),Fraction(0),Fraction(0))]*N
        for i in range(N):
            z2r, z2i, R2 = z2_Q[i]
            dlist = [disc_mul_Q(boxes[p][0], boxes[p][1], r_F, z2r, z2i, R2) for p in np.where(adj[:, i])[0]]
            if sok_nt[i]: dlist.append(disc_mul_Q(Fraction(0), Fraction(0), Rz_nt_F, z2r, z2i, R2))
            for c_i in np.where(doub_L[:, i])[0]:
                c = coarse_full[c_i]
                dlist.append(disc_mul_Q(c[0], c[1], c[2], z2r, z2i, R2))
            if dlist: cm2_Q[i] = enclose_discs_Q(dlist)

            dlist = [disc_mul_Q(boxes[q][0], boxes[q][1], r_F, z2r, z2i, R2) for q in np.where(adj[i, :])[0]]
            if eok_nt[i]: dlist.append(disc_mul_Q(Fraction(0), Fraction(0), Rz_nt_F, z2r, z2i, R2))
            for c_i in np.where(doub_R[:, i])[0]:
                c = coarse_full[c_i]
                dlist.append(disc_mul_Q(c[0], c[1], c[2], z2r, z2i, R2))
            if dlist: cp3_Q[i] = enclose_discs_Q(dlist)

        for i in range(N):
            z3r, z3i, R3 = z3_Q[i]
            dlist = [disc_mul_Q(cm2_Q[p][0], cm2_Q[p][1], cm2_Q[p][2], z3r, z3i, R3) for p in np.where(adj[:, i])[0]]
            if sok_nt[i]: dlist.append(disc_mul_Q(Fraction(0), Fraction(0), Rb3_nt_F, z3r, z3i, R3))
            for c_i in np.where(doub_L[:, i])[0]:
                c = coarse_full[c_i]
                dlist.append(disc_mul_Q(c[3], c[4], c[5], z3r, z3i, R3))
            if dlist: cm3_Q[i] = enclose_discs_Q(dlist)

            dlist = [disc_mul_Q(cp3_Q[q][0], cp3_Q[q][1], cp3_Q[q][2], z3r, z3i, R3) for q in np.where(adj[i, :])[0]]
            if eok_nt[i]: dlist.append(disc_mul_Q(Fraction(0), Fraction(0), Rb3_nt_F, z3r, z3i, R3))
            for c_i in np.where(doub_R[:, i])[0]:
                c = coarse_full[c_i]
                dlist.append(disc_mul_Q(c[3], c[4], c[5], z3r, z3i, R3))
            if dlist: cp4_Q[i] = enclose_discs_Q(dlist)

        cm2_f = np.array([float(x[0])+1j*float(x[1]) for x in cm2_Q]); Rm2_f = np.array([float(x[2]) for x in cm2_Q])
        cp3_f = np.array([float(x[0])+1j*float(x[1]) for x in cp3_Q]); Rp3_f = np.array([float(x[2]) for x in cp3_Q])
        cm3_f = np.array([float(x[0])+1j*float(x[1]) for x in cm3_Q]); Rm3_f = np.array([float(x[2]) for x in cm3_Q])
        cp4_f = np.array([float(x[0])+1j*float(x[1]) for x in cp4_Q]); Rp4_f = np.array([float(x[2]) for x in cp4_Q])

        # Refine sok_nt, eok_nt
        s_idx = np.where(sok_nt & adj.any(1))[0]
        if len(s_idx) > 0:
            Bs = np.column_stack([np.zeros(len(s_idx)), np.zeros(len(s_idx)), np.zeros(len(s_idx)), np.ones(len(s_idx)), np.ones(len(s_idx)), zc_f[s_idx], cp3_f[s_idx], cp4_f[s_idx]])
            Es = np.column_stack([np.full(len(s_idx), Rb4_nt_f), np.full(len(s_idx), Rb3_nt_f), np.full(len(s_idx), Rz_nt_f), np.zeros(len(s_idx)), np.zeros(len(s_idx)), ri_f[s_idx], Rp3_f[s_idx], Rp4_f[s_idx]])
            bank_sn, wit_sn = greedy_kill_exact_Q(Bs, Es, [-3,-2,-1,0,1,2,3,4], max_polys=15, den=64, subgrad_steps=75)
            sok_nt[s_idx[wit_sn >= 0]] = False
        else: bank_sn, wit_sn = [], np.array([], dtype=int)

        e_idx = np.where(eok_nt & adj.any(0))[0]
        if len(e_idx) > 0:
            Be = np.column_stack([cm3_f[e_idx], cm2_f[e_idx], zc_f[e_idx], np.ones(len(e_idx)), np.ones(len(e_idx)), np.zeros(len(e_idx)), np.zeros(len(e_idx)), np.zeros(len(e_idx))])
            Ee = np.column_stack([Rm3_f[e_idx], Rm2_f[e_idx], ri_f[e_idx], np.zeros(len(e_idx)), np.zeros(len(e_idx)), np.full(len(e_idx), Rz_nt_f), np.full(len(e_idx), Rb3_nt_f), np.full(len(e_idx), Rb4_nt_f)])
            bank_en, wit_en = greedy_kill_exact_Q(Be, Ee, [-3,-2,-1,0,1,2,3,4], max_polys=15, den=64, subgrad_steps=75)
            eok_nt[e_idx[wit_en >= 0]] = False
        else: bank_en, wit_en = [], np.array([], dtype=int)

        # Refine doub_L, doub_R
        dcl, dil = np.where(doub_L & adj.any(1)[None, :])
        if len(dcl) > 0:
            Bdl = np.column_stack([cu2_c_f[dcl], cz_c_f[dcl], np.ones(len(dcl)), np.ones(len(dcl)), zc_f[dil], cp3_f[dil], cp4_f[dil]])
            Edl = np.column_stack([Ru2_c_f[dcl], Rz_c_f[dcl], np.zeros(len(dcl)), np.zeros(len(dcl)), ri_f[dil], Rp3_f[dil], Rp4_f[dil]])
            bank_dl, wit_dl = greedy_kill_exact_Q(Bdl, Edl, [-2,-1,0,1,2,3,4], max_polys=25, den=64, subgrad_steps=75)
            doub_L[dcl[wit_dl >= 0], dil[wit_dl >= 0]] = False
        else: bank_dl, wit_dl = [], np.array([], dtype=int)

        dcr, dir_ = np.where(doub_R & adj.any(0)[None, :])
        if len(dcr) > 0:
            Bdr = np.column_stack([cm3_f[dir_], cm2_f[dir_], zc_f[dir_], np.ones(len(dcr)), np.ones(len(dcr)), cz_c_f[dcr], cu2_c_f[dcr]])
            Edr = np.column_stack([Rm3_f[dir_], Rm2_f[dir_], ri_f[dir_], np.zeros(len(dcr)), np.zeros(len(dcr)), Rz_c_f[dcr], Ru2_c_f[dcr]])
            bank_dr, wit_dr = greedy_kill_exact_Q(Bdr, Edr, [-3,-2,-1,0,1,2,3], max_polys=25, den=64, subgrad_steps=75)
            doub_R[dcr[wit_dr >= 0], dir_[wit_dr >= 0]] = False
        else: bank_dr, wit_dr = [], np.array([], dtype=int)

        # Eliminate interior edges with 8-term!
        ii, jj = np.where(adj)
        B8 = np.column_stack([cm3_f[ii], cm2_f[ii], zc_f[ii], np.ones(len(ii)), np.ones(len(ii)), zc_f[jj], cp3_f[jj], cp4_f[jj]])
        E8 = np.column_stack([Rm3_f[ii], Rm2_f[ii], ri_f[ii], np.zeros(len(ii)), np.zeros(len(ii)), ri_f[jj], Rp3_f[jj], Rp4_f[jj]])
        bank_e8, wit_e8 = greedy_kill_exact_Q(B8, E8, [-3,-2,-1,0,1,2,3,4], max_polys=40, den=64, subgrad_steps=80)
        nb = int(adj.sum())
        adj[ii[wit_e8 >= 0], jj[wit_e8 >= 0]] = False
        na = int(adj.sum())
        nn = int((adj.any(1)|adj.any(0)).sum())
        rounds_cert.append({
            'round': rd,
            'cm2': [[frac_to_pair(v) for v in x] for x in cm2_Q],
            'cp3': [[frac_to_pair(v) for v in x] for x in cp3_Q],
            'cm3': [[frac_to_pair(v) for v in x] for x in cm3_Q],
            'cp4': [[frac_to_pair(v) for v in x] for x in cp4_Q],
            'bank_sn': bank_sn, 'killed_sn': [[int(s_idx[k]), int(wit_sn[k])] for k in range(len(s_idx)) if wit_sn[k] >= 0],
            'bank_en': bank_en, 'killed_en': [[int(e_idx[k]), int(wit_en[k])] for k in range(len(e_idx)) if wit_en[k] >= 0],
            'bank_dl': bank_dl, 'killed_dl': [[int(dcl[k]), int(dil[k]), int(wit_dl[k])] for k in range(len(dcl)) if wit_dl[k] >= 0],
            'bank_dr': bank_dr, 'killed_dr': [[int(dcr[k]), int(dir_[k]), int(wit_dr[k])] for k in range(len(dcr)) if wit_dr[k] >= 0],
            'bank_e8': bank_e8, 'killed_e8': [[int(ii[k]), int(jj[k]), int(wit_e8[k])] for k in range(len(ii)) if wit_e8[k] >= 0],
        })
        print(f'  [{stage_name}] Round {rd}: {nb} -> {na} edges ({nn} nodes, bank_e8={len(bank_e8)}, nt_s={int((sok_nt&adj.any(1)).sum())}, doub_L={int((doub_L&adj.any(1)[None,:]).sum())}) ({time.time()-t0:.1f}s)', flush=True)
        if na == nb:
            break

    # Final degree prune
    sok = sok_nt | doub_L.any(axis=0); eok = eok_nt | doub_R.any(axis=0)
    while True:
        na = adj & (adj.any(0)|sok)[:,None] & (adj.any(1)|eok)[None,:]
        if na.sum() == adj.sum(): break
        adj = na

    stage_cert = {
        'boxes': [[frac_to_pair(b[0]), frac_to_pair(b[1]), frac_to_pair(b[2])] for b in boxes],
        'r_box': frac_to_pair(r_F),
        'bank_r0': bank_r0, 'killed_r0': [[int(ii0[k]), int(jj0[k]), int(wit_r0[k])] for k in range(len(ii0)) if wit_r0[k] >= 0],
        'bank_s0': bank_s0, 'killed_s0': [[int(k), int(wit_s0[k])] for k in range(N) if wit_s0[k] >= 0],
        'bank_d0': bank_d0, 'killed_d0': [[int(ic_d[k]), int(ii_d[k]), int(wit_d0[k])] for k in range(len(ic_d)) if wit_d0[k] >= 0],
        'rounds': rounds_cert,
        'surviving_nodes': [int(x) for x in np.where(adj.any(1) | adj.any(0))[0]],
    }
    return adj.sum() == 0, stage_cert

stages_cert = []
cur_boxes = boxes32
cur_h_inv = 32
collapsed = False
for st_idx in range(1, 5):
    ok_st, c_st = run_exact_Q_stage(cur_boxes, f'STAGE {st_idx} (h=1/{cur_h_inv})', max_rounds=12)
    stages_cert.append(c_st)
    if ok_st:
        collapsed = True
        break
    surv_ids = c_st['surviving_nodes']
    next_boxes = []
    for idx in surv_ids:
        cx, cy, h = cur_boxes[idx]; nh = h / 2
        for sx in (-1, 1):
            for sy in (-1, 1): next_boxes.append((cx + sx*nh, cy + sy*nh, nh))
    cur_h_inv *= 2
    print(f'\n>>> Subdividing {len(surv_ids)} surviving boxes -> {len(next_boxes)} boxes at h=1/{cur_h_inv}! <<<', flush=True)
    cur_boxes = next_boxes

assert collapsed, 'Pillar 5 did not collapse after 4 stages!'

tot_polys = len(mid3_bank)
for c_st in stages_cert:
    tot_polys += len(c_st['bank_r0']) + len(c_st['bank_s0']) + len(c_st['bank_d0'])
    for r in c_st['rounds']:
        tot_polys += len(r['bank_sn'])+len(r['bank_en'])+len(r['bank_dl'])+len(r['bank_dr'])+len(r['bank_e8'])
print(f'\n>>> PILLAR 5 (L>=3 + INF, ALL BOUNDARIES) 100% CLOSED IN EXACT Q! Stages={len(stages_cert)}, Total polys={tot_polys}, elapsed={time.time()-t0:.1f}s <<<', flush=True)

cert_p5 = {
    'beta0': [121, 200], 'gamma0': [200, 121], 'M_trig': M_TRIG, 'D_trig': D_TRIG, 'w_den': 256,
    'Rz_nt': frac_to_pair(Rz_nt_F), 'Rb3_nt': frac_to_pair(Rb3_nt_F), 'Rb4_nt': frac_to_pair(Rb4_nt_F),
    'mid3_bank': [{'ux': frac_to_pair(p['ux']), 'uy': frac_to_pair(p['uy']), 'c': frac_to_pair(p['c']),
                   'coeffs': p['coeffs'], 'ws': p['ws'], 'L1_ub': frac_to_pair(p['L1_ub'])} for p in mid3_bank],
    'quad_dead': [[frac_to_pair(x[0]), frac_to_pair(x[1]), frac_to_pair(x[2]), x[3], int(x[4])] for x in quad_dead],
    'stages': stages_cert,
}
with open('/srv/work/lenovo-ym/hilo3-gen7-m10/release/cert/pillar5_graph.json', 'w') as f:
    json.dump(cert_p5, f)
print('Saved cert/pillar5_graph.json cleanly!', flush=True)
