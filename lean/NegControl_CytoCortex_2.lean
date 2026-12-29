-- Negative Control 2 (MUST BE REJECTED): Falsely claims unshunted state (m=1, beta=1) stays invariant under overwrite.
theorem neg_unshunted_state_invariant :
    ∀ (S v : Int), S * (1 - 1) + v = S := by
  intro S v; omega
