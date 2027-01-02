/-
  Negative Control 7 (v2.0): Non-Causal Sequence-Wide Top-K Routing (like standard MoD)
  violates strict causality because token 0's activation depends on future token 1!
  Lean 4 MUST reject this falsified claim (exit != 0).
-/

namespace NegControl7

def nonCausalTop1At0 (x0 x1 : Int) : Bool := decide (x1 ≤ x0)

-- FALSIFIED CLAIM: sequence-wide Top-1 at position 0 is independent of future token x1.
-- Counterexample: x0 = 5, x1 = 3 (true) vs x1' = 10 (false).
theorem false_noncausal_topk_is_causal :
    ∀ x0 x1 x1' : Int, nonCausalTop1At0 x0 x1 = nonCausalTop1At0 x0 x1' := by
  intro x0 x1 x1'
  rfl

end NegControl7
