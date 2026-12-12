#!/usr/bin/env python3
"""
Surgical Parallel Exact-Q Repair of cert/pillar4_L2.json.gz under the true
certified q_red = 1 bound beta_21 <= 0.734193 (replacing the invalid beta_max = 0.568035
on doubling harmonics c_{k0+2}(4) and c_{k0-1}(-2)).

Repairs in place:
  1. All K=5 2-jump doubling leaves (checks under rR[5] = beta_m12^4 * beta_21; re-solves any failing).
  2. All failing 3-jump leaves (via ThreeJumpSolver with beta_21).
  3. All failing 4-jump leaves (parallelized across 8 workers via FourJumpSolver with beta_21).
  4. Prunes unreferenced witnesses from bank_3j and bank_4j and writes cert/pillar4_L2.json.gz.
"""

import gzip
import json
import math
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

REPO = "/srv/work/lenovo-ym/hilo3-gen9-c51-v7/erdos513-maxterm-transition-duality"
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import verify_zero_float as vzf
import four_jump_4b as fj
from exact_q_core import build_trig_tables_int, exact_L1_upper_bound_fast, D_TRIG

GAMMA0_F = Fraction(200, 121)
GAMMA0 = 200.0 / 121.0

def f2p(f):
    f = Fraction(f)
    return [f.numerator, f.denominator]

def serialize_poly(coeffs_F, ws_F, U_F, w_den=2048):
    return {
        "coeffs": [[k, f2p(kr), f2p(ki)] for k, (kr, ki) in sorted(coeffs_F.items()) if kr != 0 or ki != 0],
        "ws_num": [int(w * w_den) for w in ws_F],
        "w_den": w_den,
        "U": f2p(U_F),
    }

# Globals for worker processes (fork-shared on Linux!)
_G = {}

def _auto_L1_192(coeffs_F, M=192, w_den=2048):
    cos192, sin192, sinc192, th192 = _G["trig192"]
    items = [(k, complex(float(kr), float(ki))) for k, (kr, ki) in coeffs_F.items()]
    a = {}; b = {}
    for k, ck in items:
        for l, cl in items:
            p = ck * np.conj(cl); d = k - l
            if d == 0: a[0] = a.get(0, 0.0) + p.real
            elif d > 0: a[d] = a.get(d, 0.0) + p.real; b[d] = b.get(d, 0.0) + p.imag
            else: a[-d] = a.get(-d, 0.0) + p.real; b[-d] = b.get(-d, 0.0) - p.imag
    Aj = np.full(192, a.get(0, 0.0))
    for n in range(1, max(a.keys(), default=0) + 1):
        sc = math.sin(n * math.pi / 192) / (n * math.pi / 192)
        Aj += sc * (a.get(n, 0.0) * np.cos(n * th192) + b.get(n, 0.0) * np.sin(n * th192))
    sq = np.sqrt(np.maximum(Aj, 1e-8))
    ws = [Fraction(max(1, int(round(v * w_den))), w_den) for v in sq]
    return exact_L1_upper_bound_fast(coeffs_F, ws, cos192, sin192, sinc192, D=D_TRIG), ws

def _make_r_by_h():
    d = {}
    for p in range(1, 13):
        h = Fraction(1, 1 << p)
        d[h] = vzf.rat_upper_sqrt(Fraction(2) * h * h)
    return d

def _repair_4j_tree_worker(task):
    """Repair one dd_4jump_tree root pair (box_idx, sub_idx, cx, cy, hw, boxR, boxL, sym, node)."""
    box_idx, sub_idx, cx, cy, hw, boxR, boxL, sym, node = task
    beta_m12 = _G["beta_m12"]
    beta_32 = _G["beta_32"]
    beta_21 = _G["beta_21"]
    bank_4j_init = _G["bank_4j_parsed"]
    r_by_h = _G["r_by_h"]

    solver = fj.FourJumpSolver(_auto_L1_192, beta_m12, beta_32, beta_21, r_by_h)
    # Seed solver bank with existing bank_4j_parsed (reusing pre-parsed ts_F/Us_F, no ws needed for old entries)
    for ts_F, Us_F, ts_c, Us_f in bank_4j_init:
        solver.bank_4j.append({"ts_F": ts_F, "Us_F": Us_F, "ws_list": None, "ts_c": ts_c, "Us_f": Us_f})
    orig_n = len(solver.bank_4j)

    # Allow slightly deeper refinement if needed
    def solve_u_pair_deep(cx_, cy_, hw_, boxR_, boxL_, sym_=False):
        uR_p = solver.get_u_polar(*boxR_)
        uL_p = solver.get_u_polar(*boxL_)
        if uR_p is None or uL_p is None:
            return {"t": "dead"}
        huR = boxR_[2]; huL = boxL_[2]
        if not (huR >= Fraction(1, 4) or huL >= Fraction(1, 4)):
            w = solver.kill_or_solve_4j(
                cx_, cy_, r_by_h[hw_], uR_p, uL_p,
                thorough=(huR <= Fraction(1, 64) and huL <= Fraction(1, 64)),
                ultra=(huR <= Fraction(1, 256) and huL <= Fraction(1, 256)),
            )
            if w >= 0:
                return {"t": "leaf", "w": w}
        def do_split_u():
            if sym_:
                h2 = huR / 2; ux, uy = boxR_[0], boxR_[1]
                kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
                subs = []
                for a in range(4):
                    if solver.get_u_polar(*kids[a]) is None: continue
                    for b in range(a, 4):
                        if solver.get_u_polar(*kids[b]) is None: continue
                        subs.append([a, b, solve_u_pair_deep(cx_, cy_, hw_, kids[a], kids[b], sym_=(a == b))])
                return {"t": "sym4", "subs": subs}
            elif huR >= huL:
                h2 = huR / 2; ux, uy = boxR_[0], boxR_[1]
                kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
                return {"t": "spR", "k": [solve_u_pair_deep(cx_, cy_, hw_, kb, boxL_, sym_=False) for kb in kids]}
            else:
                h2 = huL / 2; ux, uy = boxL_[0], boxL_[1]
                kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
                return {"t": "spL", "k": [solve_u_pair_deep(cx_, cy_, hw_, boxR_, kb, sym_=False) for kb in kids]}
        def do_split_w():
            h2 = hw_ / 2
            return {"t": "spW", "k": [solve_u_pair_deep(cx_ + sx * h2, cy_ + sy * h2, h2, boxR_, boxL_, sym_=sym_)
                                      for sx in (-1, 1) for sy in (-1, 1)]}
        for lim_u, lim_w in ((64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024)):
            if max(huR, huL) > Fraction(1, lim_u): return do_split_u()
            if hw_ > Fraction(1, lim_w): return do_split_w()
        raise RuntimeError(f"FAILED 4-jump pair at w=({cx_},{cy_},hw={hw_}) R={boxR_} L={boxL_}")

    stats = {"checked": 0, "kept": 0, "repaired_bank": 0, "repaired_lp_or_split": 0}

    def repair_node(cx_, cy_, hw_, boxR_, boxL_, sym_, nd):
        t = nd["t"]
        if t == "dead":
            return nd
        elif t == "leaf":
            stats["checked"] += 1
            uR_p = solver.get_u_polar(*boxR_)
            uL_p = solver.get_u_polar(*boxL_)
            rw_h = r_by_h[hw_]
            wid = nd["w"]
            e = solver.bank_4j[wid]
            ok, _ = fj.verify_4jump_Q(cx_, cy_, rw_h, uR_p, uL_p, e["ts_F"], e["Us_F"], beta_32, beta_21)
            if ok:
                stats["kept"] += 1
                return nd
            # Try existing bank first!
            w2 = solver.try_bank_4j(cx_, cy_, rw_h, uR_p, uL_p)
            if w2 >= 0:
                stats["repaired_bank"] += 1
                return {"t": "leaf", "w": w2}
            stats["repaired_lp_or_split"] += 1
            return solve_u_pair_deep(cx_, cy_, hw_, boxR_, boxL_, sym_=sym_)
        elif t == "sym4":
            ux, uy, hu = boxR_; h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            new_subs = []
            for a, b, sub in nd["subs"]:
                new_subs.append([a, b, repair_node(cx_, cy_, hw_, kids[a], kids[b], a == b, sub)])
            return {"t": "sym4", "subs": new_subs}
        elif t == "spR":
            ux, uy, hu = boxR_; h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            return {"t": "spR", "k": [repair_node(cx_, cy_, hw_, kb, boxL_, False, sub) for kb, sub in zip(kids, nd["k"])]}
        elif t == "spL":
            ux, uy, hu = boxL_; h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            return {"t": "spL", "k": [repair_node(cx_, cy_, hw_, boxR_, kb, False, sub) for kb, sub in zip(kids, nd["k"])]}
        elif t == "spW":
            h2 = hw_ / 2
            kids_w = [(cx_ + sx * h2, cy_ + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            return {"t": "spW", "k": [repair_node(bx, by, bh, boxR_, boxL_, sym_, sub) for (bx, by, bh), sub in zip(kids_w, nd["k"])]}
        else:
            raise AssertionError(f"Unknown 4j node {t}")

    repaired = repair_node(cx, cy, hw, boxR, boxL, sym, node)
    new_entries = []
    for e in solver.bank_4j[orig_n:]:
        new_entries.append({f"T{r}": serialize_poly(e["ts_F"][r], e["ws_list"][r], e["Us_F"][r], w_den=2048) for r in range(4)})
    return (box_idx, sub_idx, repaired, new_entries, stats)


def main():
    t0 = time.time()
    print("=== SURGICAL REPAIR OF cert/pillar4_L2.json.gz WITH TRUE beta_21 ===", flush=True)
    with open(os.path.join(REPO, "cert/pillar2.json")) as f:
        p2 = json.load(f)
    with open(os.path.join(REPO, "cert/pillar3_L1.json")) as f:
        p3 = json.load(f)
    p4_path = os.path.join(REPO, "cert/pillar4_L2.json.gz")
    with gzip.open(p4_path, "rt", encoding="utf-8") as f:
        p4 = json.load(f)

    cos96, sin96, sinc96 = build_trig_tables_int(M=96, max_n=48, D=D_TRIG)
    cos192, sin192, sinc192 = build_trig_tables_int(M=192, max_n=24, D=D_TRIG)
    th192 = np.linspace(0, 2 * np.pi, 192, endpoint=False)
    _G["trig192"] = (cos192, sin192, sinc192, th192)

    # Extract exact beta_m12, beta_32, beta_21 from upgraded pillar2.json
    c28 = vzf.p2f(p2["c28"])
    w_den2 = int(p2["w_den"])
    beta_m12 = Fraction(0); beta_32 = Fraction(0)
    for e in p2["hard_2A"]:
        if (e["s"], e["q"]) in ((-1, 2), (3, 2)):
            cs = vzf.parse_coeffs(e["coeffs"])
            ws = [Fraction(n, w_den2) for n in e["ws"]]
            U_tmp = vzf.exact_L1_upper_bound(cs, ws, cos96, sin96, sinc96)
            val_tmp = (GAMMA0_F * U_tmp - cs[0][0] - cs[2][0]) / c28
            if e["s"] == -1 and val_tmp > beta_m12: beta_m12 = val_tmp
            elif e["s"] == 3 and val_tmp > beta_32: beta_32 = val_tmp
    beta_21 = vzf.p2f(p2["summary_bounds"]["beta_21"])
    print(f"Bounds: beta_m12={float(beta_m12):.6f}, beta_32={float(beta_32):.6f}, beta_21={float(beta_21):.6f}", flush=True)

    r_by_h = _make_r_by_h()
    _G["beta_m12"] = beta_m12
    _G["beta_32"] = beta_32
    _G["beta_21"] = beta_21
    _G["r_by_h"] = r_by_h

    # Parse profiles & children
    profs = {}; children_map = {}
    for pname, pd in p4["profiles"].items():
        profs[pname] = ({int(k): (vzf.p2f(v[0]), vzf.p2f(v[1])) for k, v in pd["c"].items()},
                        {int(k): vzf.p2f(v) for k, v in pd["r"].items()})
        if pd["children"]:
            children_map[pname] = list(pd["children"])

    # ------------------------------------------------------------------
    # STEP 1: Check the 5 K=5 doubling 2-jump leaves!
    # ------------------------------------------------------------------
    print("\n--- Step 1: Checking K=5 2-jump doubling leaves under beta_21 ---", flush=True)
    # Reconstruct raw_q1_zu2 -> max_b2_d
    d4 = p3["doubling_4d"]
    r32 = vzf.p2f(d4["r32"])
    h16 = Fraction(1, 16); h32 = Fraction(1, 32)
    P_LIM = GAMMA0_F * GAMMA0_F - Fraction(2)
    u_all = [(vzf.p2f(a), vzf.p2f(b)) for a, b in d4["u_all"]]
    v_all = [(vzf.p2f(a), vzf.p2f(b)) for a, b in d4["v_all"]]
    u_surv = [u_all[i] for i, w in enumerate(d4["wit_u"]) if w == -1]
    v_surv = [v_all[i] for i, w in enumerate(d4["wit_v"]) if w == -1]
    uv16 = []
    for (ux, uy) in u_surv:
        r2u = max(Fraction(0), abs(ux)-h16)**2 + max(Fraction(0), abs(uy)-h16)**2
        for (vx, vy) in v_surv:
            if r2u + max(Fraction(0), abs(vx)-h16)**2 + max(Fraction(0), abs(vy)-h16)**2 <= P_LIM:
                uv16.append((ux, uy, vx, vy))
    uv16_surv = [uv16[i] for i, w in enumerate(d4["wit_uv16"]) if w == -1]
    uv32 = []
    for (ux, uy, vx, vy) in uv16_surv:
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                ux2, uy2 = ux + s1*h32, uy + s2*h32
                r2u = max(Fraction(0), abs(ux2)-h32)**2 + max(Fraction(0), abs(uy2)-h32)**2
                for s3 in (-1, 1):
                    for s4 in (-1, 1):
                        vx2, vy2 = vx + s3*h32, vy + s4*h32
                        if r2u + max(Fraction(0), abs(vx2)-h32)**2 + max(Fraction(0), abs(vy2)-h32)**2 <= P_LIM:
                            uv32.append((ux2, uy2, vx2, vy2))
    uv32_surv = [uv32[i] for i, w in enumerate(d4["wit_uv32"]) if w == -1]
    max_b2_d = Fraction(0)
    for (ux, uy, vx, vy) in uv32_surv:
        zr = ux*vx - uy*vy; zi = ux*vy + uy*vx
        au = vzf.cplx_abs_upper(ux, uy); av = vzf.cplx_abs_upper(vx, vy)
        Rz = au*r32 + av*r32 + r32*r32
        v = vzf.cplx_abs_upper(zr, zi) + Rz
        if v > max_b2_d: max_b2_d = v
    max_b3_d = beta_m12 * beta_m12
    max_b4_d = (beta_m12 ** 3) * beta_32
    C0_5 = {k: (Fraction(0), Fraction(0)) for k in (2, 3, 4, 5)}
    R_ANY_DOUB_5 = {2: max_b2_d, 3: max_b3_d, 4: max_b4_d, 5: (beta_m12 ** 4) * beta_21}

    bank_2j = [(int(e["K"]), vzf.parse_coeffs(e["T1"]["coeffs"]), vzf.parse_coeffs(e["T2"]["coeffs"]),
                vzf.p2f(e["T1"]["U"]), vzf.p2f(e["T2"]["U"])) for e in p4["bank_2j"]]
    cL5, rL5 = profs["ANY_ND"]
    cL4 = {k: cL5[k] for k in (2, 3, 4)}; rL4 = {k: rL5[k] for k in (2, 3, 4)}
    k5_fail = 0
    for bi, b in enumerate(p4["doub_box_certs"]):
        nd = b["tree"]
        if nd.get("type") == "split_4ab" and nd["nd_doub"].get("type") == "nd_doub_leaf":
            wid = nd["nd_doub"]["wid"]
            K, t1, t2, U1, U2 = bank_2j[wid]
            if K == 5:
                cx, cy, h = vzf.p2f(b["cx"]), vzf.p2f(b["cy"]), vzf.p2f(b["h"])
                ok = vzf.verify_2jump_Q(cx, cy, r_by_h[h], C0_5, R_ANY_DOUB_5, cL5, rL5, 5, t1, t2, U1, U2)
                print(f"  box[{bi}] w=({cx},{cy},h={h}) wid={wid} K=5 with beta_21: {'PASS' if ok else 'FAIL'}", flush=True)
                if not ok:
                    k5_fail += 1
                    # Try existing bank_2j!
                    fixed = False
                    for wid2, (K2, t1_, t2_, U1_, U2_) in enumerate(bank_2j):
                        if K2 <= 4:
                            if vzf.verify_2jump_Q(cx, cy, r_by_h[h], {k: C0_5[k] for k in (2,3,4)}, {k: R_ANY_DOUB_5[k] for k in (2,3,4)}, cL4, rL4, K2, t1_, t2_, U1_, U2_):
                                nd["nd_doub"]["wid"] = wid2
                                fixed = True
                                print(f"    -> Repaired with bank_2j[{wid2}] (K={K2})!", flush=True)
                                break
                        elif K2 == 5:
                            if vzf.verify_2jump_Q(cx, cy, r_by_h[h], C0_5, R_ANY_DOUB_5, cL5, rL5, 5, t1_, t2_, U1_, U2_):
                                nd["nd_doub"]["wid"] = wid2
                                fixed = True
                                print(f"    -> Repaired with bank_2j[{wid2}] (K=5)!", flush=True)
                                break
                    if not fixed:
                        # Solve via 3-jump tree (we'll handle in Step 2 below!)
                        print(f"    -> Will replace box[{bi}].nd_doub with nd_3jump_tree in Step 2!", flush=True)
                        nd["nd_doub"] = {"type": "NEEDS_3J"}

    # ------------------------------------------------------------------
    # STEP 2: Repair all 3-jump trees under beta_21!
    # ------------------------------------------------------------------
    print("\n--- Step 2: Repairing 3-jump trees under beta_21 ---", flush=True)
    solver_3j = fj.ThreeJumpSolver(_auto_L1_192, beta_m12, beta_32, beta_21, r_by_h, profs, children_map)
    for e in p4["bank_3j"]:
        ts_F = [vzf.parse_coeffs(e[f"T{r}"]["coeffs"]) for r in range(3)]
        Us_F = [vzf.p2f(e[f"T{r}"]["U"]) for r in range(3)]
        ts_c = [{j: complex(float(kr), float(ki)) for j, (kr, ki) in t.items()} for t in ts_F]
        Us_f = [float(U) for U in Us_F]
        solver_3j.bank_3j.append({"ts_F": ts_F, "Us_F": Us_F, "ws_list": None, "ts_c": ts_c, "Us_f": Us_f})
    orig_3j_n = len(solver_3j.bank_3j)

    s3_stats = {"checked": 0, "kept": 0, "repaired_bank": 0, "repaired_lp_or_split": 0}
    def repair_3j_node(cx, cy, hw, boxR, pL, nd):
        t = nd["t"]
        if t == "dead": return nd
        elif t == "leaf":
            s3_stats["checked"] += 1
            uR_p = solver_3j.get_u_polar(*boxR)
            rw_h = r_by_h[hw]
            e = solver_3j.bank_3j[nd["w"]]
            cL_F, rL_F = profs[pL]
            ok, _ = fj.verify_3jump_Q(cx, cy, rw_h, uR_p, cL_F, rL_F, e["ts_F"], e["Us_F"], beta_32, beta_21)
            if ok:
                s3_stats["kept"] += 1
                return nd
            w2 = solver_3j.try_bank_3j(cx, cy, rw_h, uR_p, pL)
            if w2 >= 0:
                s3_stats["repaired_bank"] += 1
                return {"t": "leaf", "w": w2}
            s3_stats["repaired_lp_or_split"] += 1
            return solver_3j.solve_u_node(cx, cy, hw, boxR, pL)
        elif t == "spR":
            ux, uy, hu = boxR; h2 = hu / 2
            kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            return {"t": "spR", "k": [repair_3j_node(cx, cy, hw, kb, pL, sub) for kb, sub in zip(kids, nd["k"])]}
        elif t == "spW":
            h2 = hw / 2
            kids_w = [(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
            return {"t": "spW", "k": [repair_3j_node(bx, by, bh, boxR, pL, sub) for (bx, by, bh), sub in zip(kids_w, nd["k"])]}
        elif t == "spL":
            return {"t": "spL", "pL": pL, "subs": [repair_3j_node(cx, cy, hw, boxR, ch, sub) for ch, sub in zip(children_map[pL], nd["subs"])]}
        else:
            raise AssertionError(f"Unknown 3j node {t}")

    def walk_repair_3j(cx, cy, h, node):
        tp = node.get("type")
        if tp == "split_4ab":
            if node["nd_doub"].get("type") == "NEEDS_3J":
                node["nd_doub"] = solver_3j.solve_box_3jump(cx, cy, h)
            else:
                walk_repair_3j(cx, cy, h, node["nd_doub"])
            walk_repair_3j(cx, cy, h, node["doub_doub"])
        elif tp in ("split_box", "nd_doub_split_box", "dd_split_box"):
            for kd in node["kids"]:
                if kd["kind"] == "sub":
                    walk_repair_3j(vzf.p2f(kd["cx"]), vzf.p2f(kd["cy"]), vzf.p2f(kd["h"]), kd["tree"])
        elif tp == "nd_3jump_tree":
            roots = [(Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2))]
            node["k"] = [repair_3j_node(cx, cy, h, rb, "ANY_ND", sub) for rb, sub in zip(roots, node["k"])]

    for b in p4["doub_box_certs"]:
        walk_repair_3j(vzf.p2f(b["cx"]), vzf.p2f(b["cy"]), vzf.p2f(b["h"]), b["tree"])
    for e in solver_3j.bank_3j[orig_3j_n:]:
        p4["bank_3j"].append({f"T{r}": serialize_poly(e["ts_F"][r], e["ws_list"][r], e["Us_F"][r], w_den=2048) for r in range(3)})
    print(f"  3-jump repair DONE in {time.time()-t0:.1f}s! stats={s3_stats}, added {len(solver_3j.bank_3j)-orig_3j_n} new witnesses.", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: Parallel repair of all 4-jump trees across 8 workers!
    # ------------------------------------------------------------------
    print("\n--- Step 3: Parallel repair of all 4-jump trees under beta_21 ---", flush=True)
    bank_4j_parsed = []
    for e in p4["bank_4j"]:
        ts_F = [vzf.parse_coeffs(e[f"T{r}"]["coeffs"]) for r in range(4)]
        Us_F = [vzf.p2f(e[f"T{r}"]["U"]) for r in range(4)]
        ts_c = [{j: complex(float(kr), float(ki)) for j, (kr, ki) in t.items()} for t in ts_F]
        Us_f = [float(U) for U in Us_F]
        bank_4j_parsed.append((ts_F, Us_F, ts_c, Us_f))
    _G["bank_4j_parsed"] = bank_4j_parsed
    orig_4j_n = len(bank_4j_parsed)

    # Collect all dd_4jump_tree nodes (and split each into its 3 root pairs for fine-grained parallelism!)
    tasks_4j = []
    tree_refs = []
    roots = [(Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2))]

    def collect_4j(cx, cy, h, node):
        tp = node.get("type")
        if tp == "split_4ab":
            collect_4j(cx, cy, h, node["nd_doub"])
            collect_4j(cx, cy, h, node["doub_doub"])
        elif tp in ("split_box", "nd_doub_split_box", "dd_split_box"):
            for kd in node["kids"]:
                if kd["kind"] == "sub":
                    collect_4j(vzf.p2f(kd["cx"]), vzf.p2f(kd["cy"]), vzf.p2f(kd["h"]), kd["tree"])
        elif tp == "dd_4jump_tree":
            tid = len(tree_refs)
            tree_refs.append(node)
            for si, (a, b, sub) in enumerate(node["subs"]):
                tasks_4j.append((tid, si, cx, cy, h, roots[a], roots[b], a == b, sub))

    for b in p4["doub_box_certs"]:
        collect_4j(vzf.p2f(b["cx"]), vzf.p2f(b["cy"]), vzf.p2f(b["h"]), b["tree"])
    print(f"  Collected {len(tasks_4j)} 4-jump root-pair subtrees across {len(tree_refs)} dd_4jump_trees. Running on 8 workers...", flush=True)

    tot_stats = {"checked": 0, "kept": 0, "repaired_bank": 0, "repaired_lp_or_split": 0}
    with mp.Pool(8) as pool:
        for (tid, si, repaired, new_entries, st) in pool.imap_unordered(_repair_4j_tree_worker, tasks_4j):
            offset = len(p4["bank_4j"]) - orig_4j_n
            # Remap any wid >= orig_4j_n in repaired by +offset
            if offset != 0 and new_entries:
                def remap(nd):
                    t = nd["t"]
                    if t == "leaf":
                        if nd["w"] >= orig_4j_n:
                            nd["w"] += offset
                    elif t == "sym4":
                        for _, _, sub in nd["subs"]: remap(sub)
                    elif t in ("spR", "spL", "spW"):
                        for sub in nd["k"]: remap(sub)
                remap(repaired)
            p4["bank_4j"].extend(new_entries)
            tree_refs[tid]["subs"][si][2] = repaired
            for k in tot_stats:
                tot_stats[k] += st[k]
            print(f"    [tid={tid} sub={si}] checked={st['checked']} kept={st['kept']} bank={st['repaired_bank']} lp/sp={st['repaired_lp_or_split']} new_w={len(new_entries)} (elapsed {time.time()-t0:.1f}s)", flush=True)

    print(f"  4-jump repair DONE in {time.time()-t0:.1f}s! tot_stats={tot_stats}, bank_4j={orig_4j_n} -> {len(p4['bank_4j'])}", flush=True)

    # ------------------------------------------------------------------
    # STEP 4: Prune unreferenced witnesses in bank_3j and bank_4j to keep compact!
    # ------------------------------------------------------------------
    used_3j = set()
    used_4j = set()
    def collect_used_3j(nd):
        t = nd["t"]
        if t == "leaf": used_3j.add(nd["w"])
        elif t in ("spR", "spW"):
            for sub in nd["k"]: collect_used_3j(sub)
        elif t == "spL":
            for sub in nd["subs"]: collect_used_3j(sub)
    def collect_used_4j(nd):
        t = nd["t"]
        if t == "leaf": used_4j.add(nd["w"])
        elif t == "sym4":
            for _, _, sub in nd["subs"]: collect_used_4j(sub)
        elif t in ("spR", "spL", "spW"):
            for sub in nd["k"]: collect_used_4j(sub)
    def walk_all_trees(node, fn3, fn4):
        tp = node.get("type")
        if tp == "split_4ab":
            walk_all_trees(node["nd_doub"], fn3, fn4)
            walk_all_trees(node["doub_doub"], fn3, fn4)
        elif tp in ("split_box", "nd_doub_split_box", "dd_split_box"):
            for kd in node["kids"]:
                if kd["kind"] == "sub":
                    walk_all_trees(kd["tree"], fn3, fn4)
        elif tp == "nd_3jump_tree":
            for sub in node["k"]: fn3(sub)
        elif tp == "dd_4jump_tree":
            for _, _, sub in node["subs"]: fn4(sub)
    for b in p4["doub_box_certs"]:
        walk_all_trees(b["tree"], collect_used_3j, collect_used_4j)

    old2new_3j = {old: i for i, old in enumerate(sorted(used_3j))}
    old2new_4j = {old: i for i, old in enumerate(sorted(used_4j))}
    def remap_3j(nd):
        t = nd["t"]
        if t == "leaf": nd["w"] = old2new_3j[nd["w"]]
        elif t in ("spR", "spW"):
            for sub in nd["k"]: remap_3j(sub)
        elif t == "spL":
            for sub in nd["subs"]: remap_3j(sub)
    def remap_4j(nd):
        t = nd["t"]
        if t == "leaf": nd["w"] = old2new_4j[nd["w"]]
        elif t == "sym4":
            for _, _, sub in nd["subs"]: remap_4j(sub)
        elif t in ("spR", "spL", "spW"):
            for sub in nd["k"]: remap_4j(sub)
    for b in p4["doub_box_certs"]:
        walk_all_trees(b["tree"], remap_3j, remap_4j)
    p4["bank_3j"] = [p4["bank_3j"][old] for old in sorted(used_3j)]
    p4["bank_4j"] = [p4["bank_4j"][old] for old in sorted(used_4j)]
    print(f"  Pruned banks: bank_3j={len(p4['bank_3j'])}, bank_4j={len(p4['bank_4j'])}", flush=True)

    with gzip.open(p4_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(p4, f, separators=(",", ":"))
    print(f"\nSAVED REPAIRED {p4_path} in {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
