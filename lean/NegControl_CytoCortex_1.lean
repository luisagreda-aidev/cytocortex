-- Negative Control 1 (MUST BE REJECTED): Falsely claims a monotone activation can separate XOR.
theorem neg_monotone_separates_xor :
    ∃ (f : Int → Int), (∀ x y : Int, x ≤ y → f x ≤ f y) ∧ f 0 < f 1 ∧ f 2 < f 1 := by
  exact ⟨fun x => x, fun _ _ h => h, by omega, by omega⟩
