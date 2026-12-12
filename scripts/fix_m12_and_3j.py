#!/usr/bin/env python3
"""
1. Add exact 17-cell fine (-1, 2) certificate (pyth_fine, M=192, w_den=512) -> beta_m12_fine <= 0.505891
   into cert/pillar2.json so Pillar 1 Subcase (iii-b) has:
     |b_L(2)| <= (564/1000)*beta_m12_fine^2 <= 0.144342 < u_G*(S_uv_gen - u_G) < M_non2_gen,
     |b_L(3)| <= beta_m12_fine^4 <= 0.065498 < b3_main = 0.069556,
     |b_L(4)| <= beta_m12_fine^6 <= 0.016763 < b4_std = 0.045912,
     |b_L(5)| <= beta_m12_fine^8 <= 0.004290 < u_G^4 = 0.041006,
   placing Subcase (iii-b) strictly inside G_std, GenA, GenB, AND ANY_ND!
2. Cleanly repair the 67 failing 3-jump leaves in cert/pillar4_L2.json.gz under beta_21 <= 0.734193
   using non-empty children_map (keeping all repaired 4-jump trees & bank_4j intact!).
"""
import gzip, json, math, os, sys, time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

REPO = "/srv/work/lenovo-ym/hilo3-gen9-c51-v7/erdos513-maxterm-transition-duality"
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import verify_zero_float as vzf
import four_jump_4b as fj
from exact_q_core import build_trig_tables_int, exact_L1_upper_bound_fast, D_TRIG

t0 = time.time()
GAMMA0_F = Fraction(200, 121); GAMMA0 = 200.0 / 121.0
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

cos96, sin96, sinc96 = build_trig_tables_int(M=96, max_n=48, D=D_TRIG)
cos192, sin192, sinc192 = build_trig_tables_int(M=192, max_n=24, D=D_TRIG)
th192 = np.linspace(0, 2 * np.pi, 192, endpoint=False)

def auto_L1_192(coeffs_F, M=192, w_den=2048):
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

# --- PART 1: Fine (-1, 2) certificate in cert/pillar2.json ---
p2_path = os.path.join(REPO, "cert/pillar2.json")
with open(p2_path) as f:
    p2 = json.load(f)
pyth_fine = [(vzf.p2f(u[0]), vzf.p2f(u[1])) for u in p2["pyth_fine"]]
c_fine = vzf.p2f(p2["c_fine"])
i0 = pyth_fine.index((Fraction(1), Fraction(0)))
i1 = pyth_fine.index((Fraction(0), Fraction(1)))
q1_fine = list(range(i0, i1 + 1))

W_DEN_F = 512
hard_m12_fine = []
beta_m12_fine = Fraction(0)
for idx in q1_fine:
    ux, uy = pyth_fine[idx]
    N_th = 96; th = np.linspace(0, 2 * np.pi, N_th, endpoint=False)
    base = complex(float(ux), -float(uy)) * np.exp(1j * th)
    nv = 4 + N_th; n_gon = 24; c_gon = np.cos(np.pi / n_gon)
    phis = np.linspace(0, 2 * np.pi, n_gon, endpoint=False)
    A = []; b = []
    for j in range(N_th):
        e2 = np.exp(-2j * th[j])
        for phi in phis:
            ep = np.exp(1j * phi); c2 = ep * e2
            row = np.zeros(nv)
            row[0] = ep.real; row[1] = -ep.imag; row[2] = c2.real; row[3] = -c2.imag; row[4 + j] = -c_gon
            A.append(row); b.append(-(ep * base[j]).real)
    c_obj = np.zeros(nv); c_obj[0] = -1.0; c_obj[2] = -1.0; c_obj[4:] = GAMMA0 / N_th
    res = linprog(c_obj, A_ub=np.array(A), b_ub=np.array(b), bounds=[(-10, 10)] * 4 + [(0, None)] * N_th, method="highs")
    coeffs = {
        0: (Fraction(round(res.x[0] * 256), 256), Fraction(round(res.x[1] * 256), 256)),
        2: (Fraction(round(res.x[2] * 256), 256), Fraction(round(res.x[3] * 256), 256)),
        -1: (ux, -uy),
    }
    U_F, ws = auto_L1_192(coeffs, w_den=W_DEN_F)
    rhs = (GAMMA0_F * U_F - coeffs[0][0] - coeffs[2][0]) / c_fine
    if rhs > beta_m12_fine: beta_m12_fine = rhs
    hard_m12_fine.append({
        "s": -1, "q": 2, "u1": idx,
        "coeffs": {str(k): [f2p(v[0]), f2p(v[1])] for k, v in sorted(coeffs.items())},
        "ws_num": [int(w * W_DEN_F) for w in ws],
        "w_den": W_DEN_F, "M_trig": 192, "U": f2p(U_F),
    })

p2["hard_2A_m12_fine"] = hard_m12_fine
p2["summary_bounds"]["beta_m12_fine"] = f2p(beta_m12_fine)
with open(p2_path, "w") as f:
    json.dump(p2, f, separators=(",", ":"))
print(f"PART 1 DONE: beta_m12_fine <= {float(beta_m12_fine):.6f}, ^4={float(beta_m12_fine**4):.6f} < b3_main={float(vzf.p2f(p2['summary_bounds']['b3_main'])):.6f} ({len(hard_m12_fine)} cells)", flush=True)

# --- PART 2: Repair 3-jump trees cleanly with non-empty children_map ---
c28 = vzf.p2f(p2["c28"]); w_den2 = int(p2["w_den"])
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

with gzip.open("/srv/work/lenovo-ym/hilo3-gen9-c51-v7/pillar4_L2.v6.json.gz", "rt", encoding="utf-8") as f:
    p4_v6 = json.load(f)
p4_path = os.path.join(REPO, "cert/pillar4_L2.json.gz")
with gzip.open(p4_path, "rt", encoding="utf-8") as f:
    p4 = json.load(f)

p4["bank_3j"] = p4_v6["bank_3j"]
def restore_nd_doub(cur_node, v6_node):
    tp = cur_node.get("type")
    assert tp == v6_node.get("type")
    if tp == "split_4ab":
        cur_node["nd_doub"] = v6_node["nd_doub"]
    elif tp == "split_box":
        for ck, vk in zip(cur_node["kids"], v6_node["kids"]):
            if ck["kind"] == "sub":
                restore_nd_doub(ck["tree"], vk["tree"])
for cb, vb in zip(p4["doub_box_certs"], p4_v6["doub_box_certs"]):
    restore_nd_doub(cb["tree"], vb["tree"])

profs = {}; nonempty_children = {}
for pname, pd in p4["profiles"].items():
    profs[pname] = ({int(k): (vzf.p2f(v[0]), vzf.p2f(v[1])) for k, v in pd["c"].items()},
                    {int(k): vzf.p2f(v) for k, v in pd["r"].items()})
    if pd["children"]:
        nonempty_children[pname] = list(pd["children"])

r_by_h = {Fraction(1, 1 << p): vzf.rat_upper_sqrt(Fraction(2) * Fraction(1, 1 << p) ** 2) for p in range(1, 13)}
solver_3j = fj.ThreeJumpSolver(auto_L1_192, beta_m12, beta_32, beta_21, r_by_h, profs, nonempty_children)
for e in p4["bank_3j"]:
    ts_F = [vzf.parse_coeffs(e[f"T{r}"]["coeffs"]) for r in range(3)]
    Us_F = [vzf.p2f(e[f"T{r}"]["U"]) for r in range(3)]
    ts_c = [{j: complex(float(kr), float(ki)) for j, (kr, ki) in t.items()} for t in ts_F]
    Us_f = [float(U) for U in Us_F]
    solver_3j.bank_3j.append({"ts_F": ts_F, "Us_F": Us_F, "ws_list": None, "ts_c": ts_c, "Us_f": Us_f})
orig_3j_n = len(solver_3j.bank_3j)

stats = {"checked": 0, "kept": 0, "bank": 0, "lp_sp": 0}
def repair_3j(cx, cy, hw, boxR, pL, nd):
    t = nd["t"]
    if t == "dead": return nd
    elif t == "leaf":
        stats["checked"] += 1
        uR_p = solver_3j.get_u_polar(*boxR)
        e = solver_3j.bank_3j[nd["w"]]
        cL_F, rL_F = profs[pL]
        ok, _ = fj.verify_3jump_Q(cx, cy, r_by_h[hw], uR_p, cL_F, rL_F, e["ts_F"], e["Us_F"], beta_32, beta_21)
        if ok:
            stats["kept"] += 1
            return nd
        w2 = solver_3j.try_bank_3j(cx, cy, r_by_h[hw], uR_p, pL)
        if w2 >= 0:
            stats["bank"] += 1
            return {"t": "leaf", "w": w2}
        stats["lp_sp"] += 1
        return solver_3j.solve_u_node(cx, cy, hw, boxR, pL)
    elif t == "spR":
        ux, uy, hu = boxR; h2 = hu / 2
        kids = [(ux + sx * h2, uy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
        return {"t": "spR", "k": [repair_3j(cx, cy, hw, kb, pL, sub) for kb, sub in zip(kids, nd["k"])]}
    elif t == "spW":
        h2 = hw / 2
        kids_w = [(cx + sx * h2, cy + sy * h2, h2) for sx in (-1, 1) for sy in (-1, 1)]
        return {"t": "spW", "k": [repair_3j(bx, by, bh, boxR, pL, sub) for (bx, by, bh), sub in zip(kids_w, nd["k"])]}
    elif t == "spL":
        assert pL in nonempty_children
        return {"t": "spL", "pL": pL, "subs": [repair_3j(cx, cy, hw, boxR, ch, sub) for ch, sub in zip(nonempty_children[pL], nd["subs"])]}
    else:
        raise AssertionError(f"Unknown 3j node {t}")

def walk_3j(cx, cy, h, node):
    tp = node.get("type")
    if tp == "split_4ab":
        walk_3j(cx, cy, h, node["nd_doub"])
    elif tp in ("split_box", "nd_doub_split_box"):
        for kd in node["kids"]:
            if kd["kind"] == "sub":
                walk_3j(vzf.p2f(kd["cx"]), vzf.p2f(kd["cy"]), vzf.p2f(kd["h"]), kd["tree"])
    elif tp == "nd_3jump_tree":
        roots = [(Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2))]
        node["k"] = [repair_3j(cx, cy, h, rb, "ANY_ND", sub) for rb, sub in zip(roots, node["k"])]

for b in p4["doub_box_certs"]:
    walk_3j(vzf.p2f(b["cx"]), vzf.p2f(b["cy"]), vzf.p2f(b["h"]), b["tree"])

for e in solver_3j.bank_3j[orig_3j_n:]:
    p4["bank_3j"].append({f"T{r}": serialize_poly(e["ts_F"][r], e["ws_list"][r], e["Us_F"][r], w_den=2048) for r in range(3)})

used_3j = set()
def walk_u3(nd):
    t = nd["t"]
    if t == "leaf": used_3j.add(nd["w"])
    elif t in ("spR", "spW"):
        for s in nd["k"]: walk_u3(s)
    elif t == "spL":
        assert len(nd["subs"]) > 0
        for s in nd["subs"]: walk_u3(s)
def walk_trees(node, fn):
    tp = node.get("type")
    if tp == "split_4ab": walk_trees(node["nd_doub"], fn)
    elif tp in ("split_box", "nd_doub_split_box"):
        for kd in node["kids"]:
            if kd["kind"] == "sub": walk_trees(kd["tree"], fn)
    elif tp == "nd_3jump_tree":
        for s in node["k"]: fn(s)

for b in p4["doub_box_certs"]: walk_trees(b["tree"], walk_u3)
old2new = {old: i for i, old in enumerate(sorted(used_3j))}
def remap_u3(nd):
    t = nd["t"]
    if t == "leaf": nd["w"] = old2new[nd["w"]]
    elif t in ("spR", "spW"):
        for s in nd["k"]: remap_u3(s)
    elif t == "spL":
        for s in nd["subs"]: remap_u3(s)
for b in p4["doub_box_certs"]: walk_trees(b["tree"], remap_u3)
p4["bank_3j"] = [p4["bank_3j"][old] for old in sorted(used_3j)]

with gzip.open(p4_path, "wt", encoding="utf-8", compresslevel=6) as f:
    json.dump(p4, f, separators=(",", ":"))
print(f"PART 2 DONE in {time.time()-t0:.1f}s! stats={stats}, bank_3j={len(p4['bank_3j'])}, bank_4j={len(p4['bank_4j'])}", flush=True)
