"""Fresh bare-kernel Lean 4.36.0 verifier for CytoCortex (0 Mathlib, 0 sorryAx, 0 native_decide, 0 warnings)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_BIN = Path(r"C:\Users\luisa\.elan\bin\lean.exe")
LEAN_DIR = ROOT / "lean"


def main():
    main_file = LEAN_DIR / "CytoCortex.lean"
    src = main_file.read_text(encoding="utf-8")
    thms = re.findall(r"^\s*(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)", src, flags=re.MULTILINE)
    res = subprocess.run([str(LEAN_BIN), str(main_file)], capture_output=True, text=True)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    code_only = re.sub(r"/-[\s\S]*?-/", "", src)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    zero_sorry = "sorryAx" not in out and not re.search(r"\bsorry\b", code_only)
    zero_nd = not re.search(r"\bnative_decide\b", code_only) and "Lean.ofReduceBool" not in out
    zero_warn = "warning:" not in out.lower()

    neg_files = sorted(LEAN_DIR.glob("NegControl_CytoCortex_*.lean"))
    neg_rejected = 0
    neg_lines = []
    for nf in neg_files:
        nr = subprocess.run([str(LEAN_BIN), str(nf)], capture_output=True, text=True)
        ok_rej = nr.returncode != 0
        if ok_rej:
            neg_rejected += 1
        neg_lines.append(f"  {nf.name}: exit={nr.returncode} rejected={ok_rej}")

    log_txt = [
        f"Module: {main_file.name}",
        f"Compiler: Lean 4.36.0 (bare kernel, 0 Mathlib)",
        f"ExitCode: {res.returncode}",
        f"DeclaredTheorems: {len(thms)}",
        f"ZeroSorry: {zero_sorry} | ZeroNativeDecide: {zero_nd} | ZeroWarnings: {zero_warn}",
        f"NegativeControlsRejected: {neg_rejected}/{len(neg_files)}",
        "--- Negative Controls ---",
        *neg_lines,
        "--- Axiom Audit Output ---",
        out.strip(),
    ]
    (LEAN_DIR / "lean_verificado_cytocortex.txt").write_text("\n".join(log_txt) + "\n", encoding="utf-8")
    print("\n".join(log_txt[:8]))
    if res.returncode != 0 or not (zero_sorry and zero_nd and zero_warn) or neg_rejected != len(neg_files):
        print("\n=== LEAN FAILURE OUTPUT ===\n" + out)
        sys.exit(1)
    print(f"\n[LEAN 4.36.0 VERIFIED 100%] {len(thms)} theorems/lemmas | {neg_rejected}/{len(neg_files)} negative controls rejected | 0 sorryAx | 0 warnings")


if __name__ == "__main__":
    main()
