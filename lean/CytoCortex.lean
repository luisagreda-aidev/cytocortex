/-
  CytoCortex (Paper III — Glypton v7): Machine-Checked Formal Invariants
  Standalone Bare Lean 4.36.0 (zero Mathlib, zero external axioms, zero warnings)
  Author: Luis Eduardo Agreda Gonzalez
-/

namespace CytoCortex

-- ============================================================================
-- Helper arithmetic lemmas over Int (bare Lean 4.36.0, zero Mathlib)
-- ============================================================================
theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hn hn
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hmul
    exact hmul

-- ============================================================================
-- Exact Ordered Rational Field Q (self-contained, zero Mathlib)
-- ============================================================================
structure Q where
  num : Int
  den : Nat
  den_pos : den > 0
deriving DecidableEq

namespace Q

def ofInt (n : Int) : Q := ⟨n, 1, by omega⟩
def zero : Q := ofInt 0
def one  : Q := ofInt 1
def negOne : Q := ofInt (-1)
def half : Q := ⟨1, 2, by omega⟩

def add (a b : Q) : Q :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def neg (a : Q) : Q := ⟨-a.num, a.den, a.den_pos⟩
def sub (a b : Q) : Q := add a (neg b)

def mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def eqv (a b : Q) : Prop := a.num * b.den = b.num * a.den
def le  (a b : Q) : Prop := a.num * b.den ≤ b.num * a.den
def lt  (a b : Q) : Prop := a.num * b.den < b.num * a.den

infix:50 " ≈ " => eqv
infix:50 " ≤q " => le
infix:50 " <q " => lt
infixl:65 " +q " => add
infixl:65 " -q " => sub
infixl:70 " *q " => mul

theorem eqv_refl (a : Q) : a ≈ a := rfl
theorem eqv_symm {a b : Q} (h : a ≈ b) : b ≈ a := h.symm

theorem eqv_trans {a b c : Q} (hab : a ≈ b) (hbc : b ≈ c) : a ≈ c := by
  unfold eqv at *
  have hb : (b.den : Int) ≠ 0 := by have := b.den_pos; omega
  have h1 : a.num * (c.den : Int) * (b.den : Int) = b.num * (a.den : Int) * (c.den : Int) := by
    calc a.num * (c.den : Int) * (b.den : Int)
        = (a.num * (b.den : Int)) * (c.den : Int) := by rw [Int.mul_right_comm]
      _ = (b.num * (a.den : Int)) * (c.den : Int) := by rw [hab]
  have h2 : c.num * (a.den : Int) * (b.den : Int) = b.num * (a.den : Int) * (c.den : Int) := by
    calc c.num * (a.den : Int) * (b.den : Int)
        = (c.num * (b.den : Int)) * (a.den : Int) := by rw [Int.mul_right_comm]
      _ = (b.num * (c.den : Int)) * (a.den : Int) := by rw [hbc]
      _ = b.num * (a.den : Int) * (c.den : Int) := by rw [Int.mul_right_comm]
  exact Int.eq_of_mul_eq_mul_right hb (h1.trans h2.symm)

theorem add_zero (a : Q) : a +q zero ≈ a := by
  unfold eqv add zero ofInt; simp

theorem zero_add (a : Q) : zero +q a ≈ a := by
  unfold eqv add zero ofInt; simp

theorem add_comm (a b : Q) : a +q b ≈ b +q a := by
  unfold eqv add
  simp only [Int.natCast_mul]
  rw [Int.add_comm, Int.mul_comm (a.den : Int) (b.den : Int)]

theorem mul_zero (a : Q) : a *q zero ≈ zero := by
  unfold eqv mul zero ofInt; simp

theorem zero_mul (a : Q) : zero *q a ≈ zero := by
  unfold eqv mul zero ofInt; simp

theorem mul_one (a : Q) : a *q one ≈ a := by
  unfold eqv mul one ofInt; simp

theorem one_mul (a : Q) : one *q a ≈ a := by
  unfold eqv mul one ofInt; simp

theorem mul_comm (a b : Q) : a *q b ≈ b *q a := by
  unfold eqv mul
  simp only [Int.natCast_mul]
  rw [Int.mul_comm a.num b.num, Int.mul_comm (a.den : Int) (b.den : Int)]

theorem neg_neg (a : Q) : neg (neg a) = a := by
  cases a; unfold neg; simp

theorem sub_self (a : Q) : a -q a ≈ zero := by
  unfold eqv sub add neg zero ofInt
  have h : a.num * (a.den : Int) + -a.num * (a.den : Int) = 0 := by
    rw [Int.neg_mul]; omega
  simp [h]

theorem sq_nonneg (a : Q) : zero ≤q (a *q a) := by
  unfold le mul zero ofInt
  simp only [Int.zero_mul, Int.natCast_one, Int.mul_one]
  exact int_sq_nonneg a.num

theorem add_nonneg {a b : Q} (ha : zero ≤q a) (hb : zero ≤q b) : zero ≤q (a +q b) := by
  unfold le add zero ofInt at *
  simp only [Int.zero_mul, Int.natCast_one, Int.mul_one] at *
  have ha' : 0 ≤ a.num * (b.den : Int) := Int.mul_nonneg ha (by have := b.den_pos; omega)
  have hb' : 0 ≤ b.num * (a.den : Int) := Int.mul_nonneg hb (by have := a.den_pos; omega)
  exact Int.add_nonneg ha' hb'

theorem mul_nonneg {a b : Q} (ha : zero ≤q a) (hb : zero ≤q b) : zero ≤q (a *q b) := by
  unfold le mul zero ofInt at *
  simp only [Int.zero_mul, Int.natCast_one, Int.mul_one] at *
  exact Int.mul_nonneg ha hb

theorem le_refl (a : Q) : a ≤q a := Int.le_refl _

theorem le_of_eqv {a b : Q} (h : a ≈ b) : a ≤q b := by
  unfold le; unfold eqv at h; omega

theorem eqv_add_compat {a a' b b' : Q} (ha : a ≈ a') (hb : b ≈ b') : (a +q b) ≈ (a' +q b') := by
  unfold eqv add at *
  simp only [Int.natCast_mul]
  have h1 : a.num * (b.den : Int) * ((a'.den : Int) * (b'.den : Int))
          = a'.num * (b'.den : Int) * ((a.den : Int) * (b.den : Int)) := by
    calc a.num * (b.den : Int) * ((a'.den : Int) * (b'.den : Int))
        = (a.num * (a'.den : Int)) * ((b.den : Int) * (b'.den : Int)) := by
            simp only [Int.mul_assoc, Int.mul_left_comm]
      _ = (a'.num * (a.den : Int)) * ((b.den : Int) * (b'.den : Int)) := by rw [ha]
      _ = a'.num * (b'.den : Int) * ((a.den : Int) * (b.den : Int)) := by
            simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have h2 : b.num * (a.den : Int) * ((a'.den : Int) * (b'.den : Int))
          = b'.num * (a'.den : Int) * ((a.den : Int) * (b.den : Int)) := by
    calc b.num * (a.den : Int) * ((a'.den : Int) * (b'.den : Int))
        = (b.num * (b'.den : Int)) * ((a.den : Int) * (a'.den : Int)) := by
            simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      _ = (b'.num * (b.den : Int)) * ((a.den : Int) * (a'.den : Int)) := by rw [hb]
      _ = b'.num * (a'.den : Int) * ((a.den : Int) * (b.den : Int)) := by
            simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [Int.add_mul, Int.add_mul, h1, h2]

theorem eqv_mul_compat {a a' b b' : Q} (ha : a ≈ a') (hb : b ≈ b') : (a *q b) ≈ (a' *q b') := by
  unfold eqv mul at *
  simp only [Int.natCast_mul]
  calc a.num * b.num * ((a'.den : Int) * (b'.den : Int))
      = (a.num * (a'.den : Int)) * (b.num * (b'.den : Int)) := by
          simp only [Int.mul_assoc, Int.mul_left_comm]
    _ = (a'.num * (a.den : Int)) * (b'.num * (b.den : Int)) := by rw [ha, hb]
    _ = a'.num * b'.num * ((a.den : Int) * (b.den : Int)) := by
          simp only [Int.mul_assoc, Int.mul_left_comm]

theorem sub_add_cancel (a b : Q) : (a -q b) +q b ≈ a := by
  unfold eqv sub add neg
  simp only [Int.natCast_mul]
  have h : (a.num * (b.den : Int) + -b.num * (a.den : Int)) * (b.den : Int)
           + b.num * ((a.den : Int) * (b.den : Int))
           = a.num * ((b.den : Int) * (b.den : Int)) := by
    rw [Int.add_mul, Int.neg_mul, Int.neg_mul, Int.mul_assoc, Int.mul_assoc]
    omega
  rw [h]
  simp only [Int.mul_left_comm, Int.mul_comm]

end Q

open Q

-- ============================================================================
-- PILLAR 1: PYRAMIDAL DENDRON (Non-Monotonic dCaAP Coincidence)
-- ============================================================================

def dcaapWindow (x : Int) : Int :=
  if x == 1 then 1 else 0

theorem dendron_nonmonotonic_witness :
    dcaapWindow 0 < dcaapWindow 1 ∧ dcaapWindow 2 < dcaapWindow 1 := by
  decide

theorem dendron_solves_xor_single_unit :
    ∀ a b : Nat, a ≤ 1 → b ≤ 1 →
      dcaapWindow (Int.ofNat (a + b)) = (if (a + b) % 2 == 1 then 1 else 0) := by
  intro a b ha hb
  match a, b with
  | 0, 0 => decide
  | 0, 1 => decide
  | 1, 0 => decide
  | 1, 1 => decide
  | a + 2, _ => omega
  | _, b + 2 => omega

theorem monotone_unit_cannot_separate_xor :
    ¬ ∃ (f : Int → Int),
        (∀ x y : Int, x ≤ y → f x ≤ f y) ∧
        f 0 < f 1 ∧ f 2 < f 1 := by
  rintro ⟨f, hmono, _, h21⟩
  have h12 : f 1 ≤ f 2 := hmono 1 2 (by omega)
  omega

-- ============================================================================
-- PILLAR 2: SURPRISE-SHUNTING INTERNEURON (Exact Event-Triggered State Invariance)
-- ============================================================================

def effBeta (m beta : Q) : Q := m *q beta
def effLam  (m lam : Q)  : Q := Q.one -q (m *q (Q.one -q lam))

def shuntDeltaUpdate (S lam beta m ksq v k : Q) : Q :=
  let leff := effLam m lam
  let beff := effBeta m beta
  (leff *q (S *q (Q.one -q (beff *q ksq)))) +q (beff *q (v *q k))

theorem shunt_veto_zero_write (beta : Q) :
    effBeta Q.zero beta ≈ Q.zero :=
  Q.zero_mul beta

theorem shunt_veto_unit_retention (lam : Q) :
    effLam Q.zero lam ≈ Q.one := by
  unfold effLam Q.eqv Q.sub Q.add Q.neg Q.mul Q.one Q.zero Q.ofInt
  simp

theorem shunt_filler_state_invariant (S lam beta ksq v k : Q) :
    shuntDeltaUpdate S lam beta Q.zero ksq v k ≈ S := by
  unfold shuntDeltaUpdate effLam effBeta Q.eqv Q.sub Q.add Q.neg Q.mul Q.one Q.zero Q.ofInt
  simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul, Int.mul_one,
             Int.one_mul, Int.add_zero, Int.neg_zero]
  simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

def repeatVetoFiller (T : Nat) (S lam beta ksq v k : Q) : Q :=
  match T with
  | 0 => S
  | t + 1 => shuntDeltaUpdate (repeatVetoFiller t S lam beta ksq v k) lam beta Q.zero ksq v k

theorem shunt_multi_step_filler_invariance (T : Nat) (S lam beta ksq v k : Q) :
    repeatVetoFiller T S lam beta ksq v k ≈ S := by
  induction T with
  | zero => exact Q.eqv_refl S
  | succ t ih =>
    unfold repeatVetoFiller
    exact Q.eqv_trans (shunt_filler_state_invariant _ lam beta ksq v k) ih

theorem divisive_shunt_denom_ge_one (g : Int) (hg : 0 ≤ g) :
    1 ≤ 1 + g ∧ 0 < 1 + g := by
  omega

theorem divisive_shunt_attenuates (h g : Int) (hh : 0 ≤ h) (hg : 0 ≤ g) :
    h / (1 + g) ≤ h ∧ 0 ≤ h / (1 + g) := by
  constructor
  · have hmul : h / (1 + g) * (1 + g) ≤ h := Int.ediv_mul_le h (by omega)
    have hge1 : 1 ≤ 1 + g := by omega
    have hq_nonneg : 0 ≤ h / (1 + g) := Int.ediv_nonneg hh (by omega)
    have hle : h / (1 + g) * 1 ≤ h / (1 + g) * (1 + g) := Int.mul_le_mul_of_nonneg_left hge1 hq_nonneg
    omega
  · exact Int.ediv_nonneg hh (by omega)

-- ============================================================================
-- PILLAR 3: COMPLEX PHASOR OSCILLON (C^d Exact Isometry, Binding & pi-Negation)
-- ============================================================================

structure C where
  re : Q
  im : Q

namespace C

def zero : C := ⟨Q.zero, Q.zero⟩
def one  : C := ⟨Q.one, Q.zero⟩
def negOne : C := ⟨Q.negOne, Q.zero⟩
def imagI  : C := ⟨Q.zero, Q.one⟩

def eqv (a b : C) : Prop := (a.re ≈ b.re) ∧ (a.im ≈ b.im)
infix:50 " ≈c " => eqv

def bind (u v : C) : C :=
  ⟨(u.re *q v.re) -q (u.im *q v.im), (u.re *q v.im) +q (u.im *q v.re)⟩

def conj (u : C) : C := ⟨u.re, Q.neg u.im⟩
def unbind (m u : C) : C := bind m (conj u)
def normSq (z : C) : Q := (z.re *q z.re) +q (z.im *q z.im)
def isUnit (u : C) : Prop := normSq u ≈ Q.one

theorem normSq_bind (u v : C) :
    normSq (bind u v) ≈ (normSq u *q normSq v) := by
  unfold normSq bind Q.eqv Q.sub Q.add Q.neg Q.mul
  simp only [Int.natCast_mul]
  let ar := u.re.num
  let adr := (u.re.den : Int)
  let ai := u.im.num
  let adi := (u.im.den : Int)
  let br := v.re.num
  let bdr := (v.re.den : Int)
  let bi := v.im.num
  let bdi := (v.im.den : Int)
  change ((ar * br * (adi * bdi) + -(ai * bi) * (adr * bdr)) * (ar * br * (adi * bdi) + -(ai * bi) * (adr * bdr)) * (adr * bdi * (adi * bdr) * (adr * bdi * (adi * bdr)))
        + (ar * bi * (adi * bdr) + ai * br * (adr * bdi)) * (ar * bi * (adi * bdr) + ai * br * (adr * bdi)) * (adr * bdr * (adi * bdi) * (adr * bdr * (adi * bdi))))
        * (adr * adr * (adi * adi) * (bdr * bdr * (bdi * bdi)))
       = (ar * ar * (adi * adi) + ai * ai * (adr * adr)) * (br * br * (bdi * bdi) + bi * bi * (bdr * bdr))
        * (adr * bdr * (adi * bdi) * (adr * bdr * (adi * bdi)) * (adr * bdi * (adi * bdr) * (adr * bdi * (adi * bdr))))
  have hfactor : ∀ (X Y Z W : Int),
      (X * Z - Y * W) * (X * Z - Y * W) + (X * W + Y * Z) * (X * W + Y * Z)
      = (X * X + Y * Y) * (Z * Z + W * W) := by
    intro X Y Z W
    simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg]
    have h1 : X * Z * (Y * W) = X * W * (Y * Z) := by simp only [Int.mul_left_comm, Int.mul_comm]
    have h2 : Y * W * (X * Z) = Y * Z * (X * W) := by simp only [Int.mul_left_comm, Int.mul_comm]
    have h3 : X * Z * (X * Z) = X * X * (Z * Z) := by simp only [Int.mul_left_comm, Int.mul_comm]
    have h4 : Y * W * (Y * W) = Y * Y * (W * W) := by simp only [Int.mul_left_comm, Int.mul_comm]
    have h5 : X * W * (X * W) = X * X * (W * W) := by simp only [Int.mul_left_comm, Int.mul_comm]
    have h6 : Y * Z * (Y * Z) = Y * Y * (Z * Z) := by simp only [Int.mul_left_comm, Int.mul_comm]
    rw [h1, h2, h3, h4, h5, h6]; omega
  have hD : adr * bdr * (adi * bdi) = adr * bdi * (adi * bdr) := by
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [← hD]
  have hD2 : adr * adr * (adi * adi) * (bdr * bdr * (bdi * bdi)) = (adr * bdr * (adi * bdi)) * (adr * bdr * (adi * bdi)) := by
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [hD2]
  have hX : ar * br * (adi * bdi) + -(ai * bi) * (adr * bdr)
          = (ar * adi) * (br * bdi) - (ai * adr) * (bi * bdr) := by
    rw [Int.sub_eq_add_neg, Int.neg_mul]; simp only [Int.mul_assoc, Int.mul_left_comm]
  have hY : ar * bi * (adi * bdr) + ai * br * (adr * bdi)
          = (ar * adi) * (bi * bdr) + (ai * adr) * (br * bdi) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]
  have hL : (ar * ar * (adi * adi) + ai * ai * (adr * adr))
          = (ar * adi) * (ar * adi) + (ai * adr) * (ai * adr) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]
  have hR : (br * br * (bdi * bdi) + bi * bi * (bdr * bdr))
          = (br * bdi) * (br * bdi) + (bi * bdr) * (bi * bdr) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]
  rw [hX, hY, hL, hR]
  have hf := hfactor (ar * adi) (ai * adr) (br * bdi) (bi * bdr)
  generalize (ar * adi) = X at hf ⊢
  generalize (ai * adr) = Y at hf ⊢
  generalize (br * bdi) = Z at hf ⊢
  generalize (bi * bdr) = W at hf ⊢
  generalize (adr * bdr * (adi * bdi)) = D
  calc ((X * Z - Y * W) * (X * Z - Y * W) * (D * D) + (X * W + Y * Z) * (X * W + Y * Z) * (D * D)) * (D * D)
      = ((X * Z - Y * W) * (X * Z - Y * W) + (X * W + Y * Z) * (X * W + Y * Z)) * (D * D) * (D * D) := by
          rw [← Int.add_mul]
    _ = ((X * X + Y * Y) * (Z * Z + W * W)) * (D * D) * (D * D) := by rw [hf]
    _ = ((X * X + Y * Y) * (Z * Z + W * W)) * (D * D * (D * D)) := by rw [Int.mul_assoc]

theorem oscillon_unit_isometry (u z : C) (hu : isUnit u) :
    normSq (bind u z) ≈ normSq z := by
  have h1 : normSq (bind u z) ≈ (normSq u *q normSq z) := normSq_bind u z
  have h2 : (normSq u *q normSq z) ≈ (Q.one *q normSq z) := Q.eqv_mul_compat hu (Q.eqv_refl _)
  have h3 : (Q.one *q normSq z) ≈ normSq z := Q.one_mul _
  exact Q.eqv_trans h1 (Q.eqv_trans h2 h3)

theorem pi_phasor_is_unit : isUnit negOne := by
  unfold isUnit normSq negOne Q.negOne Q.eqv Q.add Q.mul Q.one Q.zero Q.ofInt; decide

theorem pi_negation_flips_sign (z : C) :
    bind negOne z ≈c ⟨Q.neg z.re, Q.neg z.im⟩ := by
  constructor
  · unfold bind negOne Q.negOne Q.eqv Q.sub Q.add Q.neg Q.mul Q.zero Q.ofInt
    simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul,
               Int.one_mul, Int.add_zero, Int.neg_zero, Int.neg_mul]
    simp only [Int.mul_left_comm, Int.mul_comm]
  · unfold bind negOne Q.negOne Q.eqv Q.sub Q.add Q.neg Q.mul Q.zero Q.ofInt
    simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul,
               Int.one_mul, Int.add_zero, Int.neg_mul]
    simp only [Int.mul_assoc, Int.mul_comm]

theorem pi_negation_involution (z : C) :
    bind negOne (bind negOne z) ≈c z := by
  constructor
  · unfold bind negOne Q.negOne Q.eqv Q.sub Q.add Q.neg Q.mul Q.zero Q.ofInt
    simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul, Int.one_mul,
               Int.add_zero, Int.neg_zero, Int.neg_mul, Int.neg_neg]
    simp only [Int.mul_left_comm, Int.mul_comm]
  · unfold bind negOne Q.negOne Q.eqv Q.sub Q.add Q.neg Q.mul Q.zero Q.ofInt
    simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul, Int.one_mul,
               Int.add_zero, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

theorem quarter_turn_is_unit : isUnit imagI := by
  unfold isUnit normSq imagI Q.eqv Q.add Q.mul Q.one Q.zero Q.ofInt; decide

theorem quarter_turn_order_4 (z : C) :
    bind imagI (bind imagI (bind imagI (bind imagI z))) ≈c z := by
  constructor
  · unfold bind imagI Q.eqv Q.sub Q.add Q.neg Q.mul Q.one Q.zero Q.ofInt
    simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul, Int.one_mul,
               Int.zero_add, Int.neg_mul, Int.neg_neg]
    simp only [Int.mul_left_comm, Int.mul_comm]
  · unfold bind imagI Q.eqv Q.sub Q.add Q.neg Q.mul Q.one Q.zero Q.ofInt
    simp only [Int.natCast_mul, Int.natCast_one, Int.zero_mul, Int.one_mul,
               Int.zero_add, Int.neg_mul, Int.neg_neg]
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

theorem oscillon_exact_bind_unbind (u v : C) (hu : isUnit u) :
    unbind (bind u v) u ≈c v := by
  unfold isUnit normSq Q.eqv Q.add Q.mul Q.one Q.ofInt at hu
  simp only [Int.natCast_mul, Int.natCast_one, Int.mul_one, Int.one_mul] at hu
  let ar := u.re.num
  let adr := (u.re.den : Int)
  let ai := u.im.num
  let adi := (u.im.den : Int)
  let br := v.re.num
  let bdr := (v.re.den : Int)
  let bi := v.im.num
  let bdi := (v.im.den : Int)
  constructor
  · unfold unbind bind conj Q.eqv Q.sub Q.add Q.neg Q.mul
    simp only [Int.natCast_mul]
    change ((ar * br * (adi * bdi) + -(ai * bi) * (adr * bdr)) * ar * (adr * bdi * (adi * bdr) * adi)
          + -((ar * bi * (adi * bdr) + ai * br * (adr * bdi)) * -ai) * (adr * bdr * (adi * bdi) * adr)) * bdr
         = br * (adr * bdr * (adi * bdi) * adr * (adr * bdi * (adi * bdr) * adi))
    have hD : adr * bdr * (adi * bdi) = adr * bdi * (adi * bdr) := by
      simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    rw [← hD]
    have h1 : (ar * br * (adi * bdi) + -(ai * bi) * (adr * bdr)) * ar * (adr * bdr * (adi * bdi) * adi)
            + -((ar * bi * (adi * bdr) + ai * br * (adr * bdi)) * -ai) * (adr * bdr * (adi * bdi) * adr)
            = br * (adr * bdr * (adi * bdi)) * (ar * ar * (adi * adi) + ai * ai * (adr * adr)) * bdi := by
      simp only [Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      have heq : ai * bi * (adr * bdr) * ar * (adr * bdr * (adi * bdi) * adi)
               = ar * bi * (adi * bdr) * ai * (adr * bdr * (adi * bdi) * adr) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      have ht1 : ar * br * (adi * bdi) * ar * (adr * bdr * (adi * bdi) * adi)
               = br * (adr * bdr * (adi * bdi)) * (ar * ar * (adi * adi)) * bdi := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      have ht2 : ai * br * (adr * bdi) * ai * (adr * bdr * (adi * bdi) * adr)
               = br * (adr * bdr * (adi * bdi)) * (ai * ai * (adr * adr)) * bdi := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rw [heq, ht1, ht2]; omega
    rw [h1, hu]
    dsimp only [adr, adi]
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  · unfold unbind bind conj Q.eqv Q.sub Q.add Q.neg Q.mul
    simp only [Int.natCast_mul]
    change ((ar * br * (adi * bdi) + -(ai * bi) * (adr * bdr)) * -ai * (adr * bdi * (adi * bdr) * adr)
          + (ar * bi * (adi * bdr) + ai * br * (adr * bdi)) * ar * (adr * bdr * (adi * bdi) * adi)) * bdi
         = bi * (adr * bdr * (adi * bdi) * adi * (adr * bdi * (adi * bdr) * adr))
    have hD : adr * bdr * (adi * bdi) = adr * bdi * (adi * bdr) := by
      simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    rw [← hD]
    have h1 : (ar * br * (adi * bdi) + -(ai * bi) * (adr * bdr)) * -ai * (adr * bdr * (adi * bdi) * adr)
            + (ar * bi * (adi * bdr) + ai * br * (adr * bdi)) * ar * (adr * bdr * (adi * bdi) * adi)
            = bi * (adr * bdr * (adi * bdi)) * (ar * ar * (adi * adi) + ai * ai * (adr * adr)) * bdr := by
      simp only [Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg]
      have heq : ar * br * (adi * bdi) * ai * (adr * bdr * (adi * bdi) * adr)
               = ai * br * (adr * bdi) * ar * (adr * bdr * (adi * bdi) * adi) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      have ht1 : ai * bi * (adr * bdr) * ai * (adr * bdr * (adi * bdi) * adr)
               = bi * (adr * bdr * (adi * bdi)) * (ai * ai * (adr * adr)) * bdr := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      have ht2 : ar * bi * (adi * bdr) * ar * (adr * bdr * (adi * bdi) * adi)
               = bi * (adr * bdr * (adi * bdi)) * (ar * ar * (adi * adi)) * bdr := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rw [heq, ht1, ht2]; omega
    rw [h1, hu]
    dsimp only [adr, adi]
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

end C

-- ============================================================================
-- PILLAR 4: TRIPARTITE ASTROCYTE (Base Immutability & Zero-Forgetting Consolidation)
-- ============================================================================

structure AstrocyteSystem where
  wBase : Nat → Int
  slots : Nat → (Nat → Int)

def consolidateSlot (sys : AstrocyteSystem) (newTask : Nat) (deltaW : Nat → Int) : AstrocyteSystem :=
  { wBase := sys.wBase
    slots := fun k => if k == newTask then deltaW else sys.slots k }

def astroForward (sys : AstrocyteSystem) (taskId : Nat) (x : Nat → Int) (n : Nat) : Int :=
  match n with
  | 0 => 0
  | i + 1 => astroForward sys taskId x i + (sys.wBase i + sys.slots taskId i) * x i

theorem astrocyte_base_immutable (sys : AstrocyteSystem) (newTask : Nat) (dW : Nat → Int) :
    (consolidateSlot sys newTask dW).wBase = sys.wBase := rfl

theorem astrocyte_zero_forgetting
    (sys : AstrocyteSystem) (oldTask newTask : Nat) (hne : oldTask ≠ newTask)
    (dW x : Nat → Int) (n : Nat) :
    astroForward (consolidateSlot sys newTask dW) oldTask x n
      = astroForward sys oldTask x n := by
  induction n with
  | zero => rfl
  | succ i ih =>
    unfold astroForward
    have hslot : (consolidateSlot sys newTask dW).slots oldTask = sys.slots oldTask := by
      unfold consolidateSlot
      have hbeq : (oldTask == newTask) = false := beq_false_of_ne hne
      simp [hbeq]
    have hbase : (consolidateSlot sys newTask dW).wBase = sys.wBase := rfl
    rw [ih, hslot, hbase]

-- ============================================================================
-- PILLAR 5: EPISTEMIC CALIBRON (Branch Variance >= 0 & Finite System-2 Halting)
-- ============================================================================

def branchDispersion2 (a b : Int) : Int := (a - b) * (a - b)

def branchDispersion4 (a b c d : Int) : Int :=
  (4*a - (a + b + c + d)) * (4*a - (a + b + c + d)) +
  (4*b - (a + b + c + d)) * (4*b - (a + b + c + d)) +
  (4*c - (a + b + c + d)) * (4*c - (a + b + c + d)) +
  (4*d - (a + b + c + d)) * (4*d - (a + b + c + d))

theorem calibron_uncertainty_nonneg_2 (a b : Int) : 0 ≤ branchDispersion2 a b :=
  int_sq_nonneg (a - b)

theorem calibron_uncertainty_nonneg_4 (a b c d : Int) : 0 ≤ branchDispersion4 a b c d := by
  unfold branchDispersion4
  have h1 := int_sq_nonneg (4*a - (a + b + c + d))
  have h2 := int_sq_nonneg (4*b - (a + b + c + d))
  have h3 := int_sq_nonneg (4*c - (a + b + c + d))
  have h4 := int_sq_nonneg (4*d - (a + b + c + d))
  omega

theorem calibron_consensus_zero_4 (m : Int) : branchDispersion4 m m m m = 0 := by
  unfold branchDispersion4
  have h : 4 * m - (m + m + m + m) = 0 := by omega
  rw [h]; decide

theorem calibron_precision_convex_bound
    (w1 w2 x1 x2 lo hi : Int)
    (hw1 : 0 ≤ w1) (hw2 : 0 ≤ w2)
    (hx1 : lo ≤ x1 ∧ x1 ≤ hi) (hx2 : lo ≤ x2 ∧ x2 ≤ hi) :
    lo * (w1 + w2) ≤ w1 * x1 + w2 * x2 ∧ w1 * x1 + w2 * x2 ≤ hi * (w1 + w2) := by
  have hl1 : lo * w1 ≤ w1 * x1 := by
    rw [Int.mul_comm lo w1]; exact Int.mul_le_mul_of_nonneg_left hx1.1 hw1
  have hl2 : lo * w2 ≤ w2 * x2 := by
    rw [Int.mul_comm lo w2]; exact Int.mul_le_mul_of_nonneg_left hx2.1 hw2
  have hu1 : w1 * x1 ≤ hi * w1 := by
    rw [Int.mul_comm hi w1]; exact Int.mul_le_mul_of_nonneg_left hx1.2 hw1
  have hu2 : w2 * x2 ≤ hi * w2 := by
    rw [Int.mul_comm hi w2]; exact Int.mul_le_mul_of_nonneg_left hx2.2 hw2
  rw [Int.mul_add, Int.mul_add]
  omega

def adaptiveSteps (uEpi tau sMax : Nat) : Nat :=
  if uEpi ≤ tau then 1 else Nat.min sMax (1 + (uEpi - tau))

theorem system1_easy_halts_in_one (uEpi tau sMax : Nat) (heasy : uEpi ≤ tau) :
    adaptiveSteps uEpi tau sMax = 1 := by
  unfold adaptiveSteps; simp [heasy]

theorem system2_hard_bounded (uEpi tau sMax : Nat) (hs : 1 ≤ sMax) :
    1 ≤ adaptiveSteps uEpi tau sMax ∧ adaptiveSteps uEpi tau sMax ≤ sMax := by
  unfold adaptiveSteps
  split
  · omega
  · constructor
    · rw [Nat.le_min]; omega
    · exact Nat.min_le_left _ _

-- ============================================================================
-- PILLAR 6: SPARSEMAX POINTER & NEURAL ALU (Exact Zero Support & Log-Arith)
-- ============================================================================

def sparsemaxCoord (z tau : Int) : Int :=
  if z ≤ tau then 0 else z - tau

theorem sparsemax_nonneg (z tau : Int) : 0 ≤ sparsemaxCoord z tau := by
  unfold sparsemaxCoord; split <;> omega

theorem sparsemax_exact_zero_distractor (z tau : Int) (hdom : z ≤ tau) :
    sparsemaxCoord z tau = 0 := by
  unfold sparsemaxCoord; simp [hdom]

theorem sparsemax_positive_needle (z tau : Int) (hgt : tau < z) :
    0 < sparsemaxCoord z tau := by
  unfold sparsemaxCoord
  have hnle : ¬ (z ≤ tau) := by omega
  simp [hnle]; omega

theorem alu_log_mul_identity (b m n : Nat) :
    b ^ (m + n) = b ^ m * b ^ n :=
  Nat.pow_add b m n

theorem alu_sign_product_rule (s1 s2 : Int) (h1 : s1 = 1 ∨ s1 = -1) (h2 : s2 = 1 ∨ s2 = -1) :
    s1 * s2 = 1 ∨ s1 * s2 = -1 := by
  rcases h1 with rfl | rfl <;> rcases h2 with rfl | rfl <;> decide

/-- Exact multilinear NMU (Neural Multiplication Unit): prod_j (w_j * x_j + (1 - w_j)). -/
def nmuFactor (w x : Int) : Int := w * x + (1 - w)

def nmuProd2 (w1 w2 x1 x2 : Int) : Int := nmuFactor w1 x1 * nmuFactor w2 x2

theorem nmu_exact_mul_two (x1 x2 : Int) : nmuProd2 1 1 x1 x2 = x1 * x2 := by
  unfold nmuProd2 nmuFactor; simp

theorem nmu_exact_select_first (x1 x2 : Int) : nmuProd2 1 0 x1 x2 = x1 := by
  unfold nmuProd2 nmuFactor; simp

theorem nmu_exact_zero_factor (x2 : Int) : nmuProd2 1 1 0 x2 = 0 := by
  unfold nmuProd2 nmuFactor; simp

-- ============================================================================
-- PILLAR 7: UNIFIED CYTOCORTEX COMPOSITIONAL SOUNDNESS
-- ============================================================================

theorem cytocortex_unified_soundness
    (S lam beta ksq v k : Q)
    (u z : C) (hu : C.isUnit u)
    (sys : AstrocyteSystem) (tOld tNew : Nat) (hne : tOld ≠ tNew) (dW x : Nat → Int) (n : Nat)
    (a b c d : Int)
    (zDist tau : Int) (hdom : zDist ≤ tau) :
    (shuntDeltaUpdate S lam beta Q.zero ksq v k ≈ S) ∧
    (C.normSq (C.bind u z) ≈ C.normSq z) ∧
    (C.unbind (C.bind u z) u ≈c z) ∧
    (astroForward (consolidateSlot sys tNew dW) tOld x n = astroForward sys tOld x n) ∧
    (0 ≤ branchDispersion4 a b c d) ∧
    (sparsemaxCoord zDist tau = 0) :=
  ⟨shunt_filler_state_invariant S lam beta ksq v k,
   C.oscillon_unit_isometry u z hu,
   C.oscillon_exact_bind_unbind u z hu,
   astrocyte_zero_forgetting sys tOld tNew hne dW x n,
   calibron_uncertainty_nonneg_4 a b c d,
   sparsemax_exact_zero_distractor zDist tau hdom⟩

-- ============================================================================
-- PILLAR 8 (v1.1): TRIANGULAR-SOLVE EQUIVALENCE, METAPLASTIC SHUNT-GATE &
--                  PER-QUERY EPISODIC DOMAIN BANK SOUNDNESS
-- ============================================================================

/-- 2-step recurrent Gated DeltaNet state (scalar-projected algebraic form over Int). -/
def deltaRecStep2 (lam1 b0 b1 k0 k1 v0 v1 : Int) : Int :=
  let s0 := b0 * v0 * k0
  lam1 * s0 + b1 * (v1 - lam1 * s0 * k1) * k1

/-- 2-step triangular-solve innovation form: (I + M) U = diag(b) V, S_1 = lam1 * u0 * k0 + u1 * k1. -/
def deltaTriStep2 (lam1 b0 b1 k0 k1 v0 v1 : Int) : Int :=
  let u0 := b0 * v0
  let u1 := b1 * v1 - b1 * lam1 * (k1 * k0) * u0
  lam1 * u0 * k0 + u1 * k1

theorem delta_triangular_two_step_equiv (lam1 b0 b1 k0 k1 v0 v1 : Int) :
    deltaTriStep2 lam1 b0 b1 k0 k1 v0 v1 = deltaRecStep2 lam1 b0 b1 k0 k1 v0 v1 := by
  unfold deltaTriStep2 deltaRecStep2
  simp only [Int.sub_eq_add_neg, Int.mul_add, Int.add_mul, Int.mul_neg, Int.neg_mul]
  have h : b1 * lam1 * (k1 * k0) * (b0 * v0) * k1 = b1 * (lam1 * (b0 * v0 * k0) * k1) * k1 := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  rw [h, Int.mul_assoc]

/-- Exact O(1) metaplastic key-occupancy quadratic form: sum_{j < t} m_j * (k_t . k_j)^2. -/
def metaplasticOcc (m dot : Nat → Int) : Nat → Int
  | 0 => 0
  | t + 1 => metaplasticOcc m dot t + m t * (dot t * dot t)

theorem metaplastic_occ_nonneg (m dot : Nat → Int) (hm : ∀ j, 0 ≤ m j) (t : Nat) :
    0 ≤ metaplasticOcc m dot t := by
  induction t with
  | zero => exact Int.le_refl 0
  | succ j ih =>
    unfold metaplasticOcc
    have hsq : 0 ≤ dot j * dot j := int_sq_nonneg (dot j)
    have hterm : 0 ≤ m j * (dot j * dot j) := Int.mul_nonneg (hm j) hsq
    omega

def clampGate (lo hi x : Int) : Int :=
  if x ≤ lo then lo else if hi ≤ x then hi else x

theorem metaplastic_brake_suppresses_write
    (raw gammaOcc occ hi : Int) (hg : 0 ≤ gammaOcc) (ho : 0 ≤ occ) (hhi : 0 ≤ hi) :
    clampGate 0 hi (raw - gammaOcc * occ) ≤ clampGate 0 hi raw := by
  have hpen : 0 ≤ gammaOcc * occ := Int.mul_nonneg hg ho
  unfold clampGate
  split
  · split
    · omega
    · split <;> omega
  · split
    · split
      · omega
      · split <;> omega
    · split
      · omega
      · split <;> omega

theorem metaplastic_occupied_key_exact_veto
    (raw gammaOcc occ hi : Int) (hdom : raw ≤ gammaOcc * occ) :
    clampGate 0 hi (raw - gammaOcc * occ) = 0 := by
  unfold clampGate
  have hle : raw - gammaOcc * occ ≤ 0 := by omega
  simp [hle]

/-- Pure base linear readout without astrocyte slots. -/
def baseForward (wBase x : Nat → Int) : Nat → Int
  | 0 => 0
  | i + 1 => baseForward wBase x i + wBase i * x i

/-- Per-query EpisodicDomainBank readout with reversible `enabled` switch and per-query slot router. -/
def episodicQueryForward (sys : AstrocyteSystem) (enabled : Bool) (slotIdx : Nat) (x : Nat → Int) (n : Nat) : Int :=
  if enabled then astroForward sys slotIdx x n else baseForward sys.wBase x n

theorem episodic_bank_disabled_restores_base
    (sys : AstrocyteSystem) (slotIdx : Nat) (x : Nat → Int) (n : Nat) :
    episodicQueryForward sys false slotIdx x n = baseForward sys.wBase x n := rfl

theorem episodic_bank_per_query_zero_forgetting
    (sys : AstrocyteSystem) (enabled : Bool) (oldSlot newSlot : Nat) (hne : oldSlot ≠ newSlot)
    (dW x : Nat → Int) (n : Nat) :
    episodicQueryForward (consolidateSlot sys newSlot dW) enabled oldSlot x n =
      episodicQueryForward sys enabled oldSlot x n := by
  cases enabled with
  | false => rfl
  | true =>
    unfold episodicQueryForward
    exact astrocyte_zero_forgetting sys oldSlot newSlot hne dW x n

theorem cytocortex_v11_unified_soundness
    (lam1 b0 b1 k0 k1 v0 v1 : Int)
    (m dot : Nat → Int) (hm : ∀ j, 0 ≤ m j) (t : Nat)
    (raw gammaOcc hi : Int) (hg : 0 ≤ gammaOcc) (hhi : 0 ≤ hi)
    (sys : AstrocyteSystem) (oldSlot newSlot : Nat) (hne : oldSlot ≠ newSlot) (dW x : Nat → Int) (n : Nat) :
    (deltaTriStep2 lam1 b0 b1 k0 k1 v0 v1 = deltaRecStep2 lam1 b0 b1 k0 k1 v0 v1) ∧
    (0 ≤ metaplasticOcc m dot t) ∧
    (clampGate 0 hi (raw - gammaOcc * metaplasticOcc m dot t) ≤ clampGate 0 hi raw) ∧
    (episodicQueryForward sys false oldSlot x n = baseForward sys.wBase x n) ∧
    (episodicQueryForward (consolidateSlot sys newSlot dW) true oldSlot x n =
      episodicQueryForward sys true oldSlot x n) :=
  ⟨delta_triangular_two_step_equiv lam1 b0 b1 k0 k1 v0 v1,
   metaplastic_occ_nonneg m dot hm t,
   metaplastic_brake_suppresses_write raw gammaOcc (metaplasticOcc m dot t) hi hg (metaplastic_occ_nonneg m dot hm t) hhi,
   episodic_bank_disabled_restores_base sys oldSlot x n,
   episodic_bank_per_query_zero_forgetting sys true oldSlot newSlot hne dW x n⟩

-- ============================================================================
-- PILLAR 9 (v2.0): METABOLIC SHUNT-GUIDED CONDITIONAL COMPUTATION
--                  (STRICT CAUSALITY, EXACT COMPACTION & ATP FLOP SAVINGS)
-- ============================================================================

/-- Strictly causal metabolic FFN gate: activates iff causal surprise exceeds threshold tau. -/
def metabolicActive (score tau : Int) : Bool := decide (tau < score)

/-- Masked dense FFN evaluation (evaluates ffn on every token then multiplies by 0/1 gate). -/
def denseMaskedFFN (score tau x astro ffnVal : Int) : Int :=
  x + astro + (if metabolicActive score tau then ffnVal else 0)

/-- Physically compacted sparse FFN evaluation (only invokes ffnVal when active). -/
def compactedSparseFFN (score tau x astro : Int) (ffnFn : Int → Int) : Int :=
  if metabolicActive score tau then x + astro + ffnFn x else x + astro

/-- Per-token FLOP accounting: skipped tokens incur strictly 0 dense SwiGLU FLOPs. -/
def metabolicTokenFlops (score tau : Int) (denseFlops astroFlops : Nat) : Nat :=
  if metabolicActive score tau then denseFlops + astroFlops else astroFlops

/-- Prefix-causal surprise accumulator depending ONLY on indices j <= t. -/
def causalPrefixScore (feat : Nat → Int) : Nat → Int
  | 0 => feat 0
  | t + 1 => causalPrefixScore feat t + feat (t + 1)

theorem causal_prefix_score_invariant
    (fA fB : Nat → Int) (t : Nat) (hpref : ∀ j, j ≤ t → fA j = fB j) :
    causalPrefixScore fA t = causalPrefixScore fB t := by
  induction t with
  | zero =>
    unfold causalPrefixScore
    exact hpref 0 (Nat.le_refl 0)
  | succ k ih =>
    unfold causalPrefixScore
    have hk : causalPrefixScore fA k = causalPrefixScore fB k :=
      ih (fun j hj => hpref j (Nat.le_trans hj (Nat.le_succ k)))
    have hlast : fA (k + 1) = fB (k + 1) := hpref (k + 1) (Nat.le_refl (k + 1))
    rw [hk, hlast]

theorem metabolic_shunt_strict_causality
    (fA fB : Nat → Int) (t : Nat) (tau x astro : Int) (ffnFn : Int → Int)
    (hpref : ∀ j, j ≤ t → fA j = fB j) :
    compactedSparseFFN (causalPrefixScore fA t) tau x astro ffnFn =
      compactedSparseFFN (causalPrefixScore fB t) tau x astro ffnFn := by
  rw [causal_prefix_score_invariant fA fB t hpref]

theorem metabolic_skipped_token_zero_ffn_flops
    (score tau : Int) (denseFlops astroFlops : Nat) (hskip : score ≤ tau) :
    metabolicTokenFlops score tau denseFlops astroFlops = astroFlops := by
  unfold metabolicTokenFlops metabolicActive
  have hnot : ¬ (tau < score) := by omega
  simp [hnot]

theorem metabolic_skipped_token_preserves_astro_residual
    (score tau x astro : Int) (ffnFn : Int → Int) (hskip : score ≤ tau) :
    compactedSparseFFN score tau x astro ffnFn = x + astro := by
  unfold compactedSparseFFN metabolicActive
  have hnot : ¬ (tau < score) := by omega
  simp [hnot]

theorem metabolic_compaction_exact_equiv
    (score tau x astro : Int) (ffnFn : Int → Int) :
    compactedSparseFFN score tau x astro ffnFn = denseMaskedFFN score tau x astro (ffnFn x) := by
  unfold compactedSparseFFN denseMaskedFFN
  cases metabolicActive score tau <;> simp

/-- Exact total FLOPs over a sequence of length T with k active tokens (k <= T). -/
def seqActiveCount (scores : Nat → Int) (tau : Int) : Nat → Nat
  | 0 => 0
  | n + 1 => seqActiveCount scores tau n + (if metabolicActive (scores n) tau then 1 else 0)

def seqMetabolicFlops (scores : Nat → Int) (tau : Int) (denseFlops astroFlops : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => seqMetabolicFlops scores tau denseFlops astroFlops n +
               metabolicTokenFlops (scores n) tau denseFlops astroFlops

theorem metabolic_seq_flops_exact_formula
    (scores : Nat → Int) (tau : Int) (denseFlops astroFlops T : Nat) :
    seqMetabolicFlops scores tau denseFlops astroFlops T =
      seqActiveCount scores tau T * denseFlops + T * astroFlops := by
  induction T with
  | zero => simp [seqMetabolicFlops, seqActiveCount]
  | succ n ih =>
    unfold seqMetabolicFlops seqActiveCount metabolicTokenFlops
    rw [ih]
    cases metabolicActive (scores n) tau
    · simp [Nat.add_mul, Nat.add_assoc, Nat.add_comm]
    · simp [Nat.add_mul, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem metabolic_strict_flop_speedup
    (k T denseFlops astroFlops : Nat) (hlt : k < T) (hd : 0 < denseFlops) :
    k * denseFlops + T * astroFlops < T * (denseFlops + astroFlops) := by
  rw [Nat.mul_add]
  have hmul : k * denseFlops < T * denseFlops := Nat.mul_lt_mul_of_pos_right hlt hd
  omega

theorem cytocortex_v2_metabolic_soundness
    (S lam beta ksq v k_vec : Q)
    (fA fB : Nat → Int) (t : Nat) (hpref : ∀ j, j ≤ t → fA j = fB j)
    (raw gammaOcc occ hi score tau x astro : Int)
    (hdom : raw ≤ gammaOcc * occ) (hskip : score ≤ tau)
    (ffnFn : Int → Int) (denseFlops astroFlops activeK seqT : Nat)
    (hlt : activeK < seqT) (hd : 0 < denseFlops) :
    (shuntDeltaUpdate S lam beta Q.zero ksq v k_vec ≈ S) ∧
    (clampGate 0 hi (raw - gammaOcc * occ) = 0) ∧
    (compactedSparseFFN (causalPrefixScore fA t) tau x astro ffnFn =
      compactedSparseFFN (causalPrefixScore fB t) tau x astro ffnFn) ∧
    (compactedSparseFFN score tau x astro ffnFn = denseMaskedFFN score tau x astro (ffnFn x)) ∧
    (metabolicTokenFlops score tau denseFlops astroFlops = astroFlops) ∧
    (activeK * denseFlops + seqT * astroFlops < seqT * (denseFlops + astroFlops)) :=
  ⟨shunt_filler_state_invariant S lam beta ksq v k_vec,
   metaplastic_occupied_key_exact_veto raw gammaOcc occ hi hdom,
   metabolic_shunt_strict_causality fA fB t tau x astro ffnFn hpref,
   metabolic_compaction_exact_equiv score tau x astro ffnFn,
   metabolic_skipped_token_zero_ffn_flops score tau denseFlops astroFlops hskip,
   metabolic_strict_flop_speedup activeK seqT denseFlops astroFlops hlt hd⟩

end CytoCortex

#print axioms CytoCortex.int_sq_nonneg
#print axioms CytoCortex.dendron_nonmonotonic_witness
#print axioms CytoCortex.dendron_solves_xor_single_unit
#print axioms CytoCortex.monotone_unit_cannot_separate_xor
#print axioms CytoCortex.shunt_veto_zero_write
#print axioms CytoCortex.shunt_veto_unit_retention
#print axioms CytoCortex.shunt_filler_state_invariant
#print axioms CytoCortex.shunt_multi_step_filler_invariance
#print axioms CytoCortex.divisive_shunt_attenuates
#print axioms CytoCortex.C.normSq_bind
#print axioms CytoCortex.C.oscillon_unit_isometry
#print axioms CytoCortex.C.pi_negation_flips_sign
#print axioms CytoCortex.C.pi_negation_involution
#print axioms CytoCortex.C.quarter_turn_order_4
#print axioms CytoCortex.C.oscillon_exact_bind_unbind
#print axioms CytoCortex.astrocyte_base_immutable
#print axioms CytoCortex.astrocyte_zero_forgetting
#print axioms CytoCortex.calibron_uncertainty_nonneg_4
#print axioms CytoCortex.calibron_consensus_zero_4
#print axioms CytoCortex.calibron_precision_convex_bound
#print axioms CytoCortex.system1_easy_halts_in_one
#print axioms CytoCortex.system2_hard_bounded
#print axioms CytoCortex.sparsemax_nonneg
#print axioms CytoCortex.sparsemax_exact_zero_distractor
#print axioms CytoCortex.sparsemax_positive_needle
#print axioms CytoCortex.alu_log_mul_identity
#print axioms CytoCortex.nmu_exact_mul_two
#print axioms CytoCortex.cytocortex_unified_soundness
#print axioms CytoCortex.delta_triangular_two_step_equiv
#print axioms CytoCortex.metaplastic_occ_nonneg
#print axioms CytoCortex.metaplastic_brake_suppresses_write
#print axioms CytoCortex.metaplastic_occupied_key_exact_veto
#print axioms CytoCortex.episodic_bank_disabled_restores_base
#print axioms CytoCortex.episodic_bank_per_query_zero_forgetting
#print axioms CytoCortex.cytocortex_v11_unified_soundness
#print axioms CytoCortex.causal_prefix_score_invariant
#print axioms CytoCortex.metabolic_shunt_strict_causality
#print axioms CytoCortex.metabolic_skipped_token_zero_ffn_flops
#print axioms CytoCortex.metabolic_skipped_token_preserves_astro_residual
#print axioms CytoCortex.metabolic_compaction_exact_equiv
#print axioms CytoCortex.metabolic_seq_flops_exact_formula
#print axioms CytoCortex.metabolic_strict_flop_speedup
#print axioms CytoCortex.cytocortex_v2_metabolic_soundness
