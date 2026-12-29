-- Negative Control 4 (MUST BE REJECTED): Falsely claims overwriting a shared slot preserves prior task output.
theorem neg_shared_slot_zero_forgetting :
    ∀ (wOld wNew x : Int), wNew * x = wOld * x := by
  intro wOld wNew x; omega
