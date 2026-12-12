"""
Adversarial & AST Zero-Float Test Suite for Erdős #513 / C_51 (B <= 121/200).
Runs under `pytest -W error`.

Covers:
  1. Strict AST audit (0, 0, 0, 0) on verify_zero_float.py (zero float literals,
     zero float()/complex() calls, zero forbidden math/numpy/scipy imports).
  2. Full positive verification of all 5 pillars via verify_zero_float.verify_all().
  3. Thirteen (13) adversarial negative mutation controls across ALL 5 certificate JSONs:
     - M01: Weakened beta0/gamma0 header in pillar2.json
     - M02: Tampered Q_5 polynomial coefficient in pillar2.json (breaks Bernstein positivity)
     - M03: Dropped Pythagorean unit-circle vector in pyth28 (breaks circle coverage)
     - M04: Tampered Tripling direct Re(b(3)) rhs_bound in pillar2.json
     - M05: Tampered L=1 non2+non2 L1_ub in pillar3_L1.json
     - M06: Shrunk fine_q1 doubling cluster radius in pillar3_L1.json (breaks disc containment)
     - M07: Dropped pair in L1_doub_doub surv4_pairs in pillar3_L1.json
     - M08: Dropped upper-half quadtree dead box in pillar4_L2.json (breaks area/coverage)
     - M09: Tampered cubic Bernstein cap b3_23_hi in pillar4_L2.json
     - M10: Weakened 2-jump witness L1_ub in pillar4_L2.json
     - M11: Dropped child in ND profile tree in pillar4_L2.json
     - M12: Tampered Pillar 5 Stage 3 edge kill / dropped Stage 1 box in pillar5_graph.json
     - M13: Tampered Pillar 1 monotone |w| cap in pillar1_monotone.json
"""

import ast
import copy
import json
import os
import shutil
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import verify_zero_float as vzf

CERT_DIR = os.path.join(ROOT, "cert")


def test_ast_zero_float_audit():
    """Strict AST (0, 0, 0, 0) zero-float audit on verify_zero_float.py."""
    src_path = os.path.join(ROOT, "verify_zero_float.py")
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=src_path)

    n_float_lit = 0
    n_float_call = 0
    n_bad_import = 0
    n_bad_attr = 0

    allowed_modules = {"gzip", "json", "sys", "os", "hashlib", "fractions", "math"}
    allowed_math_names = {"gcd", "lcm", "isqrt"}
    forbidden_calls = {"float", "complex"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            n_float_lit += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
            n_float_call += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed_modules:
                    n_bad_import += 1
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in allowed_modules:
                n_bad_import += 1
            elif mod == "math":
                for alias in node.names:
                    if alias.name not in allowed_math_names:
                        n_bad_import += 1
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
            if node.attr not in allowed_math_names:
                n_bad_attr += 1

    assert (n_float_lit, n_float_call, n_bad_import, n_bad_attr) == (0, 0, 0, 0), (
        f"AST audit failed: {(n_float_lit, n_float_call, n_bad_import, n_bad_attr)}"
    )


def _make_mutated_cert_dir(tmp_path, target_file, mutator):
    cdir = tmp_path / "cert"
    cdir.mkdir(parents=True, exist_ok=True)
    for fn in ("pillar1_monotone.json", "pillar2.json", "pillar3_L1.json", "pillar4_L2.json", "pillar5_graph.json"):
        src = vzf.resolve_cert_path(CERT_DIR, fn)
        if fn == target_file:
            data = vzf.load_cert_json(CERT_DIR, fn)
            mutator(data)
            with open(cdir / fn, "w", encoding="utf-8") as f:
                json.dump(data, f, separators=(",", ":"))
        else:
            os.symlink(src, cdir / os.path.basename(src))
    return str(cdir)


@pytest.fixture(scope="module")
def trig_tables():
    cos96, sin96, sinc96 = vzf.build_trig_tables_int(M=96, max_n=48, D=vzf.D_TRIG)
    cos192, sin192, sinc192 = vzf.build_trig_tables_int(M=192, max_n=24, D=vzf.D_TRIG)
    return cos96, sin96, sinc96, cos192, sin192, sinc192


@pytest.fixture(scope="module")
def verified_p2_p3(trig_tables):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2 = vzf.verify_pillar2(CERT_DIR, cos96, sin96, sinc96, cos192, sin192, sinc192)
    p3, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = vzf.verify_pillar3(CERT_DIR, p2, cos96, sin96, sinc96)
    return p2, p3, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv


def test_full_positive_verification(trig_tables, verified_p2_p3):
    """Positive end-to-end verification of all 5 pillars (including monotone q_k -> inf)."""
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verified_p2_p3
    vzf.verify_pillar4(CERT_DIR, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)
    st0_boxes = vzf.verify_pillar5(CERT_DIR, p2, coarse_q1, cos96, sin96, sinc96)
    vzf.verify_pillar1_monotone(CERT_DIR, p2, coarse_q1, st0_boxes, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M01_tampered_beta0_rejected(tmp_path, trig_tables):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    cdir = _make_mutated_cert_dir(tmp_path, "pillar2.json", lambda d: d.__setitem__("beta0", [122, 200]))
    with pytest.raises(AssertionError):
        vzf.verify_pillar2(cdir, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M02_tampered_Q5_bernstein_rejected(tmp_path, trig_tables):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    def mut(d):
        num, den = d["Q_universal"]["B_uv"]["qt"][0]
        d["Q_universal"]["B_uv"]["qt"][0] = [num - den, den]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar2(cdir, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M03_dropped_pyth28_vector_rejected(tmp_path, trig_tables):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    def mut(d):
        d["pyth28"].pop(3)
    cdir = _make_mutated_cert_dir(tmp_path, "pillar2.json", mut)
    with pytest.raises((AssertionError, IndexError)):
        vzf.verify_pillar2(cdir, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M04_tampered_tripling_dir_rhs_rejected(tmp_path, trig_tables):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    def mut(d):
        num, den = d["tripling_13_dir_uy"]["polys"]["0"]["rhs_bound"]
        d["tripling_13_dir_uy"]["polys"]["0"]["rhs_bound"] = [num - den, den]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar2(cdir, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M05_tampered_L1_non2_L1ub_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, _, _, _ = trig_tables
    p2 = verified_p2_p3[0]
    def mut(d):
        num, den = d["L1_non2"]["L1_ub"]
        d["L1_non2"]["L1_ub"] = [num - den, den]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar3_L1.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar3(cdir, p2, cos96, sin96, sinc96)


def test_M06_shrunk_doubling_cluster_radius_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, _, _, _ = trig_tables
    p2 = verified_p2_p3[0]
    def mut(d):
        d["doubling_4d"]["fine_q1"][0][2] = [1, 1000000]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar3_L1.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar3(cdir, p2, cos96, sin96, sinc96)


def test_M07_dropped_L1_doub_doub_pair_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, _, _, _ = trig_tables
    p2 = verified_p2_p3[0]
    def mut(d):
        d["L1_doub_doub"]["surv4_pairs"] = []
    cdir = _make_mutated_cert_dir(tmp_path, "pillar3_L1.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar3(cdir, p2, cos96, sin96, sinc96)


def test_M08_dropped_L2_quadtree_box_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verified_p2_p3
    def mut(d):
        d["quad_dead"].pop(0)
    cdir = _make_mutated_cert_dir(tmp_path, "pillar4_L2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar4(cdir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M09_tampered_cubic_bernstein_cap_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verified_p2_p3
    def mut(d):
        d["params"]["b3_23_hi"] = [1, 1000]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar4_L2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar4(cdir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M10_tampered_2jump_L1_ub_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verified_p2_p3
    def mut(d):
        num, den = d["bank_2j"][0]["T1"]["U"]
        d["bank_2j"][0]["T1"]["U"] = [num - den, den]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar4_L2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar4(cdir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M11_dropped_ND_profile_child_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verified_p2_p3
    def mut(d):
        d["profiles"]["G_2314"]["children"].pop()
    cdir = _make_mutated_cert_dir(tmp_path, "pillar4_L2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar4(cdir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M12_tampered_pillar5_stage_kill_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, _, _, _ = trig_tables
    p2, _, coarse_q1, _, _, _, _, _ = verified_p2_p3
    def mut(d):
        d["stages"][-1]["rounds"] = []
    cdir = _make_mutated_cert_dir(tmp_path, "pillar5_graph.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar5(cdir, p2, coarse_q1, cos96, sin96, sinc96)


def test_M13_tampered_pillar1_monotone_wcap_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, _, _, _, _, _ = verified_p2_p3
    st0_boxes = vzf.verify_pillar5(CERT_DIR, p2, coarse_q1, cos96, sin96, sinc96)
    def mut(d):
        d["W_cap"] = [570, 1000]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar1_monotone.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar1_monotone(cdir, p2, coarse_q1, st0_boxes, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M14_tampered_4jump_L1_ub_rejected(tmp_path, trig_tables, verified_p2_p3):
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verified_p2_p3
    def mut(d):
        assert len(d["bank_4j"]) > 0
        num, den = d["bank_4j"][0]["T2"]["U"]
        d["bank_4j"][0]["T2"]["U"] = [num - den, den]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar4_L2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar4(cdir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M15_q1_counterexamples_covered_and_tampered_beta21_rejected(tmp_path, trig_tables, verified_p2_p3):
    """Regression control for adversarial audit #1427:
    Explicit trigonometric polynomials with c(0)=c(1)=1 and ||H||_inf < 200/121 achieve
    |c(2)| = 0.7001 and |c(3)| = 0.5811 (strictly above beta_max = 0.568035).
    Confirm beta_21 > 0.7001, beta_31 > 0.5811, beta_41 <= beta_max, and that lowering
    beta_21 to 0.7000 or dropping a q_red=1 resonant pair is rejected by verify_pillar2."""
    from fractions import Fraction
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2 = verified_p2_p3[0]
    sb = p2["summary_bounds"]
    beta_21 = vzf.p2f(sb["beta_21"])
    beta_31 = vzf.p2f(sb["beta_31"])
    beta_41 = vzf.p2f(sb["beta_41"])
    beta_max = vzf.p2f(sb["beta_max"])
    assert beta_21 > Fraction(7001, 10000), f"beta_21={beta_21} fails to cover |c(2)|=0.7001 counterexample"
    assert beta_31 > Fraction(5811, 10000), f"beta_31={beta_31} fails to cover |c(3)|=0.5811 counterexample"
    assert beta_41 <= beta_max

    # Lowering beta_21 below the 0.7001 counterexample MUST be rejected
    cdir1 = _make_mutated_cert_dir(tmp_path / "m15a", "pillar2.json",
                                   lambda d: d["summary_bounds"].__setitem__("beta_21", [7000, 10000]))
    with pytest.raises(AssertionError):
        vzf.verify_pillar2(cdir1, cos96, sin96, sinc96, cos192, sin192, sinc192)

    # Dropping (5, 1) from A_single alg_pairs MUST be rejected
    def drop_51(d):
        d["Q_universal"]["A_single"]["alg_pairs"] = [
            p for p in d["Q_universal"]["A_single"]["alg_pairs"] if tuple(p) != (5, 1)
        ]
    cdir2 = _make_mutated_cert_dir(tmp_path / "m15b", "pillar2.json", drop_51)
    with pytest.raises(AssertionError):
        vzf.verify_pillar2(cdir2, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M16_tampered_rev23_y23cap_above_uG_rejected(tmp_path, trig_tables, verified_p2_p3):
    """Confirm Pillar 1 reverse (2,3) routing to GenA asserts y_23_cap <= u_G = 9/20 = 0.45."""
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, _, _, _, _, _ = verified_p2_p3
    st0_boxes = vzf.verify_pillar5(CERT_DIR, p2, coarse_q1, cos96, sin96, sinc96)
    cdir = _make_mutated_cert_dir(tmp_path, "pillar1_monotone.json",
                                  lambda d: d.__setitem__("y_23_cap", [46, 100]))
    with pytest.raises(AssertionError):
        vzf.verify_pillar1_monotone(cdir, p2, coarse_q1, st0_boxes, cos96, sin96, sinc96, cos192, sin192, sinc192)


def test_M17_tampered_3jump_L1_ub_rejected(tmp_path, trig_tables, verified_p2_p3):
    """Confirm 3-jump doubling witnesses in pillar4_L2.json are strictly checked."""
    cos96, sin96, sinc96, cos192, sin192, sinc192 = trig_tables
    p2, _, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv = verified_p2_p3
    def mut(d):
        assert len(d["bank_3j"]) > 0
        num, den = d["bank_3j"][0]["T2"]["U"]
        d["bank_3j"][0]["T2"]["U"] = [num - den, den]
    cdir = _make_mutated_cert_dir(tmp_path, "pillar4_L2.json", mut)
    with pytest.raises(AssertionError):
        vzf.verify_pillar4(cdir, p2, coarse_q1, fine_q1, raw_q1_zu2, box2fine, box2coarse, uv32_surv, cos96, sin96, sinc96, cos192, sin192, sinc192)
