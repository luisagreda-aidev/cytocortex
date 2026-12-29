-- Negative Control 5 (MUST BE REJECTED): Falsely claims epistemic branch dispersion is 0 even when branches disagree.
theorem neg_disagreeing_branches_zero_uncertainty :
    ∀ (a b : Int), (a - b) * (a - b) = 0 := by
  intro a b; omega
