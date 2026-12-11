/-
  Erdos513/CertCheck.lean
  Pure-kernel Lean 4.36.0 (`by decide`, ZERO `native_decide`, ZERO `Classical.choice`, ZERO `sorry`)
  verification of all exported exact-Q certificates!
-/

import Erdos513.RatArith
import Erdos513.AnalyticReductions
import Erdos513.CertData

namespace Erdos513

/-- Verify all vectors in a Pythagorean circle have unit norm and consecutive dot >= 2*c^2 - 1. -/
def checkPythCircle (vecs : List (Int × Int × Int)) (cNum cDen : Int) : Bool :=
  match vecs with
  | [] => false
  | first :: rest =>
      let allUnit := vecs.all (fun (x, y, d) => isPythUnit x y d)
      let rec go (prev : Int × Int × Int) : List (Int × Int × Int) → Bool
        | [] =>
            let (px, py, pd) := prev
            let (fx, fy, fd) := first
            arcCovers px py pd fx fy fd cNum cDen
        | cur :: tl =>
            let (px, py, pd) := prev
            let (cx, cy, cd) := cur
            arcCovers px py pd cx cy cd cNum cDen && go cur tl
      allUnit && go first rest

/-- Check every Bernstein coefficient in every subinterval is >= 0. -/
def checkAllBernsteinNonneg (subs : List (List Int)) : Bool :=
  subs.all (fun cs => cs.all (fun c => decide (0 ≤ c)))

/-- Verify exact e_k^3 == sec8_v[k] for Tripling sectors k = 0, 1, 2. -/
def checkTriplingSectorCubes : Bool :=
  let e0 : ZC := ⟨1, 0⟩
  let e1 : ZC := ⟨260, 69⟩
  let e2 : ZC := ⟨209, 120⟩
  let e1_3 := ZC.pow e1 3
  let e2_3 := ZC.pow e2 3
  let d1 : Int := 269 ^ 3
  let d2 : Int := 241 ^ 3
  match sec8Vecs with
  | (x0, y0, z0) :: (x1, y1, z1) :: (x2, y2, z2) :: _ =>
      (intEq (e0.re * z0) x0 && intEq (e0.im * z0) y0) &&
      (intEq (e1_3.re * z1) (x1 * d1) && intEq (e1_3.im * z1) (y1 * d1)) &&
      (intEq (e2_3.re * z2) (x2 * d2) && intEq (e2_3.im * z2) (y2 * d2))
  | _ => false

/-- Exact integer-interval AM-GM L^1 check for L=1 (non2 + non2) symmetric polynomial
    T(th) = (1/L) * (t_{-1} e^{i th} + t_0 + t_1 e^{-i th} + t_2 e^{-2i th}),
    verifying Re(t_0 + t_1) - (|t_{-1}| + |t_2|) * M_non2 > (200/121) * U_AMGM! -/
def checkL1Non2Exact : Bool :=
  let D : Int := 1048576
  let L : Int := l1CoeffsDen
  let W : Int := l1WeightsDen
  match l1CoeffsNum with
  | [tm1, t0, t1, t2] =>
      let a0 : Int := tm1 * tm1 + t0 * t0 + t1 * t1 + t2 * t2
      let a1 : Int := 2 * (tm1 * t0 + t0 * t1 + t1 * t2)
      let a2 : Int := 2 * (tm1 * t1 + t0 * t2)
      let a3 : Int := 2 * (tm1 * t2)
      let mulIvHi (an : Int) (slo shi clo chi : Int) : Int :=
        let alo := if an ≥ 0 then an * slo else an * shi
        let ahi := if an ≥ 0 then an * shi else an * slo
        max (max (alo * clo) (alo * chi)) (max (ahi * clo) (ahi * chi))
      let s1 := l1Sinc96.getD 1 (0, 0)
      let s2 := l1Sinc96.getD 2 (0, 0)
      let s3 := l1Sinc96.getD 3 (0, 0)
      -- Accumulate exact rational sum sum_j (w_j + Aj_hi / w_j) using common integer scale:
      -- Each term: (w_num / W) + (Aj_num * W) / (L^2 * D^2 * w_num)
      -- Multiply entire term by 10^9 and take ceiling integer so total_scaled >= sum * 10^9!
      let S : Int := 1000000000
      let denomA : Int := L * L * D * D
      let ceilDiv (a b : Int) : Int := (a + b - 1) / b
      let rec loop (j : Nat) (ws : List Int) (acc : Int) : Int :=
        match ws with
        | [] => acc
        | wn :: rest =>
            let c1 := l1Cos96.getD ((1 * j) % 96) (0, 0)
            let c2 := l1Cos96.getD ((2 * j) % 96) (0, 0)
            let c3 := l1Cos96.getD ((3 * j) % 96) (0, 0)
            let aj0 : Int := a0 * D * D
              + mulIvHi a1 s1.1 s1.2 c1.1 c1.2
              + mulIvHi a2 s2.1 s2.2 c2.1 c2.2
              + mulIvHi a3 s3.1 s3.2 c3.1 c3.2
            let aj : Int := if aj0 < 0 then 0 else aj0
            let tW : Int := ceilDiv (wn * S) W
            let tA : Int := ceilDiv (aj * W * S) (denomA * wn)
            loop (j + 1) rest (acc + tW + tA)
      let totalS := loop 0 l1WeightsNum 0
      -- U <= totalS / (192 * S).
      -- Check LHS > (200/121) * U:
      -- LHS = (t0 + t1)/L - (|tm1| + |t2|)/L * (mNon2Cap100k / 100000)
      let absInt (z : Int) : Int := if z < 0 then -z else z
      let lhsNum : Int := (t0 + t1) * 100000 - (absInt tm1 + absInt t2) * mNon2Cap100k
      -- Need: lhsNum / (L * 100000) > 200 * totalS / (121 * 192 * S)
      decide (lhsNum * 121 * 192 * S > 200 * totalS * L * 100000)
  | _ => false

/-- Executable Stage 3 graph collapse verifier (16 nodes, 2 Disc-8 rounds -> 0 surviving edges!). -/
def stage3FinalEdges : List (Nat × Nat) :=
  let afterR0 := stage3InitEdges.filter (fun e => !stage3KilledR0.contains e)
  stage3KilledRounds.foldl (fun edges kills => edges.filter (fun e => !kills.contains e)) afterR0

def checkStage3Collapsed : Bool :=
  stage3FinalEdges.isEmpty

theorem pythFine_certified : checkPythCircle pythFineVecs cFineNum cFineDen = true := by decide
theorem pyth28_certified : checkPythCircle pyth28Vecs c28Num c28Den = true := by decide
theorem pyth16_certified : checkPythCircle pyth16Vecs c16Num c16Den = true := by decide
theorem sec8_certified : checkPythCircle sec8Vecs cSecNum cSecDen = true := by decide
theorem tripling_cubes_certified : checkTriplingSectorCubes = true := by decide

theorem q4_A_bernstein_certified : checkAllBernsteinNonneg qBern_A_single = true := by decide
theorem q5_B_bernstein_certified : checkAllBernsteinNonneg qBern_B_uv = true := by decide
theorem q5_C_bernstein_certified : checkAllBernsteinNonneg qBern_C_uy = true := by decide
theorem q5_D_bernstein_certified : checkAllBernsteinNonneg qBern_D_uw = true := by decide

theorem psi_A_bernstein_certified : checkAllBernsteinNonneg psiBern_A_single = true := by decide
theorem psi_B_bernstein_certified : checkAllBernsteinNonneg psiBern_B_uv = true := by decide
theorem psi_C_bernstein_certified : checkAllBernsteinNonneg psiBern_C_uy = true := by decide
theorem psi_D_bernstein_certified : checkAllBernsteinNonneg psiBern_D_uw = true := by decide

theorem cubic_23_hi_certified : checkAllBernsteinNonneg cubicBern_b3_23_hi = true := by decide
theorem cubic_Th1_certified : checkAllBernsteinNonneg cubicBern_b3_Th1 = true := by decide
theorem cubic_Th2a_certified : checkAllBernsteinNonneg cubicBern_b3_Th2a = true := by decide
theorem cubic_Th2b_certified : checkAllBernsteinNonneg cubicBern_b3_Th2b = true := by decide
theorem cubic_Th3_certified : checkAllBernsteinNonneg cubicBern_b3_Th3 = true := by decide

set_option maxRecDepth 8192 in
theorem l1_non2_exact_certified : checkL1Non2Exact = true := by decide
set_option maxRecDepth 8192 in
theorem p4_quadtree_area_certified : p4QuadAreas4096.foldl (· + ·) 0 = 2 * 4096 := by decide
set_option maxRecDepth 8192 in
theorem p5_quadtree_area_certified : p5QuadAreas4096.foldl (· + ·) 0 = 4 * 4096 := by decide
theorem stage3_collapsed_certified : checkStage3Collapsed = true := by decide

/-- Connect Stage 3 collapse directly to `empty_graph_no_chains`! -/
def stage3Graph : TransGraph stage3N :=
  { adj := fun u v => stage3FinalEdges.contains (u.val, v.val) = true
    sok := fun _ => True
    eok := fun _ => True }

theorem stage3_no_chains :
    (∀ (L : Nat) (_ : L ≥ 1) (path : Fin (L + 1) → Fin stage3N), ¬ ValidFiniteChain stage3Graph L path) ∧
    (∀ (path : Int → Fin stage3N), ¬ ValidInfChain stage3Graph path) ∧
    (∀ (path : Nat → Fin stage3N), ¬ ValidRightInfChain stage3Graph path) ∧
    (∀ (path : Nat → Fin stage3N), ¬ ValidLeftInfChain stage3Graph path) := by
  apply empty_graph_no_chains stage3Graph
  intro u v hadj
  have hemp : stage3FinalEdges = [] := rfl
  change stage3FinalEdges.contains (u.val, v.val) = true at hadj
  rw [hemp] at hadj
  cases hadj

end Erdos513
