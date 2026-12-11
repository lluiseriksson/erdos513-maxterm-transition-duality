/-
  Erdos513/RatArith.lean
  Pure-kernel Lean 4.36.0 (Init-only, ZERO Classical.choice, ZERO sorry)
  foundations for exact integer/rational interval arithmetic, AM-GM L^1
  soundness, Bernstein positivity, Pythagorean circle covering, triple-angle
  bounds, truncated-disc algebraic secant bounds, and polar 4-jump duality.
-/

namespace Erdos513

/-- Exact rational number represented as numerator / positive denominator. -/
structure Q where
  num : Int
  den : Nat
  den_pos : den > 0 := by decide
  deriving Repr

namespace Q

def ofInt (n : Int) : Q := ⟨n, 1, Nat.zero_lt_one⟩

def mk' (n : Int) (d : Nat) (h : d > 0) : Q := ⟨n, d, h⟩

def add (a b : Q) : Q :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def neg (a : Q) : Q := ⟨-a.num, a.den, a.den_pos⟩

def sub (a b : Q) : Q := add a (neg b)

def mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def le (a b : Q) : Prop := a.num * (b.den : Int) ≤ b.num * (a.den : Int)

def lt (a b : Q) : Prop := a.num * (b.den : Int) < b.num * (a.den : Int)

def ble (a b : Q) : Bool := a.num * (b.den : Int) ≤ b.num * (a.den : Int)

def blt (a b : Q) : Bool := a.num * (b.den : Int) < b.num * (a.den : Int)

theorem le_of_ble {a b : Q} (h : ble a b = true) : le a b := by
  unfold ble at h
  unfold le
  exact of_decide_eq_true h

theorem lt_of_blt {a b : Q} (h : blt a b = true) : lt a b := by
  unfold blt at h
  unfold lt
  exact of_decide_eq_true h

end Q

/-- Constructive choice-free proof that every integer square is nonnegative. -/
theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat n =>
      exact Int.natCast_nonneg (n * n)
  | negSucc n =>
      have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := rfl
      rw [h]
      exact Int.natCast_nonneg ((n + 1) * (n + 1))

private theorem int_le_of_sub_nonneg {a b : Int} (h : 0 ≤ b - a) : a ≤ b :=
  Int.sub_nonneg.mp h

private theorem int_sub_nonneg_of_le {a b : Int} (h : a ≤ b) : 0 ≤ b - a :=
  Int.sub_nonneg.mpr h

/-- Exact integer-based AM-GM soundness lemma (choice-free!):
    4 * w^2 * a <= (w^2 + a)^2. -/
theorem amgm_sq_sound (w a : Int) :
    4 * w * w * a ≤ (w * w + a) * (w * w + a) := by
  have h : 0 ≤ (w * w - a) * (w * w - a) := int_sq_nonneg (w * w - a)
  apply int_le_of_sub_nonneg
  have h1 : (w * w + a) * (w * w + a) = w * w * (w * w) + 2 * (w * w * a) + a * a := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm a (w * w)]
    omega
  have h2 : (w * w - a) * (w * w - a) = w * w * (w * w) - 2 * (w * w * a) + a * a := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm a (w * w)]
    omega
  have h3 : 4 * w * w * a = 4 * (w * w * a) := by
    rw [Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
  rw [h1, h3]
  rw [h2] at h
  omega

/-- Zero-axiom constructive Int equality via Int.decLe. -/
def intEq (a b : Int) : Bool :=
  decide (a ≤ b) && decide (b ≤ a)

/-- Exact Pythagorean unit-circle check: x^2 + y^2 = d^2. -/
def isPythUnit (x y : Int) (d : Int) : Bool :=
  decide (0 < d) && intEq (x * x + y * y) (d * d)

/-- Exact consecutive arc coverage check. -/
def arcCovers (x1 y1 d1 x2 y2 d2 c_num c_den : Int) : Bool :=
  (x1 * x2 + y1 * y2) * (c_den * c_den) >= (2 * c_num * c_num - c_den * c_den) * d1 * d2

/-- Exact algebraic truncated-disc secant identity (zero square roots, choice-free!):
    (R - x) * (R + X) >= (R - X) * (R + x) for R >= 0 and x <= X. -/
theorem trunc_disc_secant (R X x : Int) (hR : R ≥ 0) (hx : x ≤ X) :
    (R - x) * (R + X) ≥ (R - X) * (R + x) := by
  have h2R : 0 ≤ 2 * R := Int.mul_nonneg (by decide) hR
  have hXx : 0 ≤ X - x := int_sub_nonneg_of_le hx
  have hmul : 0 ≤ (2 * R) * (X - x) := Int.mul_nonneg h2R hXx
  apply int_le_of_sub_nonneg
  have h1 : (R - x) * (R + X) = R * R + R * X - x * R - x * X := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
  have h2 : (R - X) * (R + x) = R * R + R * x - X * R - X * x := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
  have h3 : (2 * R) * (X - x) = 2 * (R * X) - 2 * (R * x) := by
    rw [Int.mul_sub, Int.mul_assoc, Int.mul_assoc]
  rw [h1, h2, Int.mul_comm x R, Int.mul_comm X R, Int.mul_comm x X]
  rw [h3] at hmul
  omega

/-- Exact triple-angle cubic bound for our 8-sector Tripling partition. -/
theorem tripling_sector_triple_angle_bounds :
    4 * (991 : Int) ^ 3 - 3 * 991 * (1000 : Int) ^ 2 < 92 * (1000 : Int) ^ 3 / 100 ∧
    4 * (991 : Int) ^ 2 * ((1000 : Int) ^ 2 - (991 : Int) ^ 2) ≤ (266 : Int) ^ 2 * (1000 : Int) ^ 2 := by
  decide

/-- Monotonicity of the triple-angle cubic f(c) = 4 c^3 - 3 c on [1/2, 1] (choice-free!). -/
theorem triple_angle_cubic_mono (D a b : Int) (hD : D > 0) (ha : 2 * a ≥ D) (hab : a ≤ b) :
    4 * b * b * b - 3 * D * D * b ≥ 4 * a * a * a - 3 * D * D * a := by
  have hD0 : 0 ≤ D := Int.le_of_lt hD
  have h2a0 : 0 ≤ 2 * a := Int.le_trans hD0 ha
  have h2ab : 2 * a ≤ 2 * b := Int.mul_le_mul_of_nonneg_left hab (by decide)
  have hb : D ≤ 2 * b := Int.le_trans ha h2ab
  have h2b0 : 0 ≤ 2 * b := Int.le_trans hD0 hb
  have hD2_1 : D * D ≤ (2 * b) * (2 * b) := Int.mul_le_mul hb hb hD0 h2b0
  have hD2_2 : D * D ≤ (2 * b) * (2 * a) := Int.mul_le_mul hb ha hD0 h2b0
  have hD2_3 : D * D ≤ (2 * a) * (2 * a) := Int.mul_le_mul ha ha hD0 h2a0
  have hq : 0 ≤ 4 * (b * b) + 4 * (b * a) + 4 * (a * a) - 3 * (D * D) := by
    have e1 : (2 * b) * (2 * b) = 4 * (b * b) := by
      rw [Int.mul_assoc, Int.mul_comm b (2 * b), Int.mul_assoc, ← Int.mul_assoc 2 2]; rfl
    have e2 : (2 * b) * (2 * a) = 4 * (b * a) := by
      rw [Int.mul_assoc, Int.mul_comm b (2 * a), Int.mul_assoc, Int.mul_comm a b, ← Int.mul_assoc 2 2]; rfl
    have e3 : (2 * a) * (2 * a) = 4 * (a * a) := by
      rw [Int.mul_assoc, Int.mul_comm a (2 * a), Int.mul_assoc, ← Int.mul_assoc 2 2]; rfl
    rw [e1] at hD2_1; rw [e2] at hD2_2; rw [e3] at hD2_3
    omega
  have hnn : 0 ≤ (b - a) * (4 * (b * b) + 4 * (b * a) + 4 * (a * a) - 3 * (D * D)) :=
    Int.mul_nonneg (int_sub_nonneg_of_le hab) hq
  apply int_le_of_sub_nonneg
  have hl : (b - a) * (4 * (b * b) + 4 * (b * a) + 4 * (a * a) - 3 * (D * D)) =
      4 * (b * (b * b)) - 4 * (a * (a * a)) - 3 * (D * D * b) + 3 * (D * D * a) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    have t1 : b * (4 * (b * b)) = 4 * (b * (b * b)) := by rw [Int.mul_left_comm]
    have t2 : b * (4 * (b * a)) = 4 * (b * (b * a)) := by rw [Int.mul_left_comm]
    have t3 : b * (4 * (a * a)) = 4 * (b * (a * a)) := by rw [Int.mul_left_comm]
    have t4 : a * (4 * (b * b)) = 4 * (b * (b * a)) := by
      rw [Int.mul_left_comm, Int.mul_comm a (b * b), Int.mul_assoc]
    have t5 : a * (4 * (b * a)) = 4 * (b * (a * a)) := by
      rw [Int.mul_left_comm, Int.mul_left_comm a b a]
    have t6 : a * (4 * (a * a)) = 4 * (a * (a * a)) := by rw [Int.mul_left_comm]
    have t7 : b * (3 * (D * D)) = 3 * (D * D * b) := by
      rw [Int.mul_left_comm, Int.mul_comm b (D * D)]
    have t8 : a * (3 * (D * D)) = 3 * (D * D * a) := by
      rw [Int.mul_left_comm, Int.mul_comm a (D * D)]
    rw [t1, t2, t3, t4, t5, t6, t7, t8]
    omega
  have r1 : 4 * b * b * b = 4 * (b * (b * b)) := by rw [Int.mul_assoc, Int.mul_assoc]
  have r2 : 4 * a * a * a = 4 * (a * (a * a)) := by rw [Int.mul_assoc, Int.mul_assoc]
  have r3 : 3 * D * D * b = 3 * (D * D * b) := by rw [Int.mul_assoc 3 D D, Int.mul_assoc]
  have r4 : 3 * D * D * a = 3 * (D * D * a) := by rw [Int.mul_assoc 3 D D, Int.mul_assoc]
  rw [hl] at hnn
  rw [r1, r2, r3, r4]
  omega

/-- Binomial coefficient C(n, k) in Init-only Lean 4. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

/-- Exact Bernstein polynomial evaluation (scaled by common denominator D^n). -/
def bernsteinEvalScaled (coeffs : List Int) (n : Nat) (p D : Int) : Int :=
  let rec go : Nat → List Int → Int
    | _, [] => 0
    | j, c :: cs =>
        let bn : Int := (binom n j : Int)
        c * bn * (p ^ j) * ((D - p) ^ (n - j)) + go (j + 1) cs
  go 0 coeffs

/-- Fundamental Bernstein Positivity Theorem (choice-free!). -/
theorem bernstein_nonneg_of_coeffs_nonneg (coeffs : List Int) (n : Nat) (p D : Int)
    (hp0 : 0 ≤ p) (hpD : p ≤ D)
    (hcoeffs : ∀ c ∈ coeffs, 0 ≤ c) :
    0 ≤ bernsteinEvalScaled coeffs n p D := by
  unfold bernsteinEvalScaled
  suffices ∀ (k : Nat) (cs : List Int), (∀ c ∈ cs, 0 ≤ c) → 0 ≤ bernsteinEvalScaled.go n p D k cs from
    this 0 coeffs hcoeffs
  intro k cs
  induction cs generalizing k with
  | nil =>
      intro _
      exact Int.le_refl 0
  | cons c cs ih =>
      intro hmem
      show 0 ≤ c * (binom n k : Int) * p ^ k * (D - p) ^ (n - k) + bernsteinEvalScaled.go n p D (k + 1) cs
      have hc : 0 ≤ c := hmem c (List.Mem.head cs)
      have hcs : 0 ≤ bernsteinEvalScaled.go n p D (k + 1) cs :=
        ih (k + 1) (fun x hx => hmem x (List.Mem.tail c hx))
      have hb : (0 : Int) ≤ (binom n k : Int) := Int.natCast_nonneg _
      have hpj : (0 : Int) ≤ p ^ k := Int.pow_nonneg hp0
      have hdp : (0 : Int) ≤ (D - p) ^ (n - k) := Int.pow_nonneg (int_sub_nonneg_of_le hpD)
      have ht1 : 0 ≤ c * (binom n k : Int) := Int.mul_nonneg hc hb
      have ht2 : 0 ≤ c * (binom n k : Int) * p ^ k := Int.mul_nonneg ht1 hpj
      have ht3 : 0 ≤ c * (binom n k : Int) * p ^ k * (D - p) ^ (n - k) := Int.mul_nonneg ht2 hdp
      exact Int.add_nonneg ht3 hcs

/-- Exact 1-line AM-GM polar unit-vector difference inequality (zero trig, choice-free!):
      2 * r * s - 2 * (ux * cx + uy * cy) <= (ux - cx)^2 + (uy - cy)^2. -/
theorem unit_vec_diff_amgm (ux uy cx cy r s : Int)
    (hr : r * r = ux * ux + uy * uy) (hs : s * s = cx * cx + cy * cy) :
    2 * r * s - 2 * (ux * cx + uy * cy) ≤ (ux - cx) * (ux - cx) + (uy - cy) * (uy - cy) := by
  have h : 0 ≤ (r - s) * (r - s) := int_sq_nonneg (r - s)
  apply int_le_of_sub_nonneg
  have h1 : (ux - cx) * (ux - cx) = ux * ux - 2 * (ux * cx) + cx * cx := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm cx ux]; omega
  have h2 : (uy - cy) * (uy - cy) = uy * uy - 2 * (uy * cy) + cy * cy := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm cy uy]; omega
  have h3 : (r - s) * (r - s) = r * r - 2 * (r * s) + s * s := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm s r]; omega
  have h4 : 2 * r * s = 2 * (r * s) := Int.mul_assoc 2 r s
  rw [h3, hr, hs] at h
  rw [h1, h2, h4]
  omega

/-- Exact polar sign-grouping lower bound (choice-free!):
    If 0 <= r <= rMax and xLo <= x <= 0, then rMax * xLo <= r * x. -/
theorem polar_scale_group_lb (r rMax xLo x : Int)
    (hr0 : 0 ≤ r) (hr : r ≤ rMax) (hlo : xLo ≤ x) (hx : x ≤ 0) :
    rMax * xLo ≤ r * x := by
  have h1 : 0 ≤ (rMax - r) * (-xLo) :=
    Int.mul_nonneg (int_sub_nonneg_of_le hr) (Int.neg_nonneg_of_nonpos (Int.le_trans hlo hx))
  have h2 : 0 ≤ r * (x - xLo) := Int.mul_nonneg hr0 (int_sub_nonneg_of_le hlo)
  have hsum : 0 ≤ (rMax - r) * (-xLo) + r * (x - xLo) := Int.add_nonneg h1 h2
  apply int_le_of_sub_nonneg
  have e1 : (rMax - r) * (-xLo) = -(rMax * xLo) + r * xLo := by
    rw [Int.sub_mul, Int.mul_neg, Int.mul_neg]; omega
  have e2 : r * (x - xLo) = r * x - r * xLo := Int.mul_sub r x xLo
  rw [e1, e2] at hsum
  omega

end Erdos513
