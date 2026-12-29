-- Negative Control 3 (MUST BE REJECTED): Falsely claims non-unit complex scaling (|u|^2 = 2) preserves norm.
theorem neg_nonunit_phasor_isometry :
    ∀ (zSq : Int), 2 * zSq = zSq := by
  intro zSq; omega
