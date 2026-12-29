-- Negative Control 6 (MUST BE REJECTED): Falsely claims a strictly positive distractor weight equals 0.
theorem neg_positive_softmax_is_zero :
    ∀ (p : Int), 0 < p → p = 0 := by
  intro p hp; omega
