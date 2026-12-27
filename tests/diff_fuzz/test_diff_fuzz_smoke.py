"""Regression & smoke tests for Milestone 2 Pre-RL Verification Gate."""

from pathlib import Path
import subprocess
import tracett_core


def test_smt_regression_snd_let_and_pi_let_premise():
    """Regressions uncovered by Milestone 2 diff_fuzz."""
    s = tracett_core.Session()
    assert s.step_str("GOAL ?0 : Top") == "OK"

    # Regression 1: `snd` / `fst` applied to a core `let` returning a `sig`
    r1 = s.step_str(
        "CALL _ := O_SMT (Eq _ (bv N1 N1) (snd (let (sig Nat (BV N1)) (pair N1 (bv N1 N1)) ^0)))"
    )
    assert r1 == "OK"

    # Regression 2: `pi` whose body is a `let` appearing in `->` premise position
    r2 = s.step_str(
        "CALL _ := O_SMT (-> (pi (BV N2) (let (BV N2) ^0 (Eq _ ^0 ^0))) Top)"
    )
    assert r2 == "OK"


def test_diff_fuzz_binary_smoke():
    """Run a fast 200-ground + 100-quantified slice if release diff_fuzz binary exists."""
    repo_root = Path(__file__).resolve().parents[2]
    binary = repo_root / "target" / "release" / "diff_fuzz"
    if not binary.exists():
        return
    proc = subprocess.run(
        [str(binary), "--ground", "200", "--quant", "100"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"diff_fuzz failed:\n{proc.stdout}\n{proc.stderr}"
    assert "failures=0" in proc.stdout
