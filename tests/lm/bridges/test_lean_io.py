"""CPU unit tests for `python/tracett_lm/bridges/lean_io.py` & zero-axiom Track-B O_SMT (Phase 7.4)."""

from __future__ import annotations

import tracett_core

from tracett_lm.bridges.lean_io import (
    LIVE_LEAN_ROUNDTRIP_SUITE,
    export_and_verify_lean_proof,
    lean_to_tracett,
    solve_lean_theorems_with_fallback,
)
from tracett_lm.data.lemma_bank import VerifiedLemmaBank


def test_lean_to_tracett_elaborates_all_16_live_files() -> None:
    assert len(LIVE_LEAN_ROUNDTRIP_SUITE) == 16
    for item in LIVE_LEAN_ROUNDTRIP_SUITE:
        parsed = lean_to_tracett(item["lean_source"])
        sess = tracett_core.Session(backend="lean", max_turns=32)
        for cmd in parsed.setup_cmds:
            rep = sess.step_str(cmd)
            assert not rep.startswith("FAIL"), f"{item['id']} failed setup {cmd!r}: {rep}"


def test_zero_axiom_lean_cli_roundtrip_pure_and_osmt() -> None:
    # 1. Pure Nat induction (`n + 0 = n`)
    p_nat = lean_to_tracett("theorem nat_add_zero_t (n : Nat) : n + 0 = n := by sorry\n")
    res_nat = export_and_verify_lean_proof(
        p_nat.setup_cmds,
        ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "TRY ?4 := refl", "QED"],
        theorem_name=p_nat.name,
    )
    assert res_nat["replayed_qed"] is True
    assert res_nat["tracked_axiom_count"] == 0
    assert res_nat["cli_verified"] is True, f"Nat CLI verify failed: {res_nat}"
    assert res_nat["zero_untrusted_axioms"] is True

    # 2. Track-B O_SMT StateSpace.Inv -> certified via Lean 4 `omega` with 0 trusted axioms!
    p_inv = lean_to_tracett(
        "def inc_step : StepRel Int := fun (a : Int) (b : Int) => b = a + 1\n"
        "theorem inc_nonneg_t : Inv inc_step (0 : Int) (fun (s : Int) => (0 : Int) ≤ s) := by sorry\n"
    )
    res_inv = export_and_verify_lean_proof(
        p_inv.setup_cmds,
        [
            "INTRO",
            "INTRO",
            "TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
        theorem_name=p_inv.name,
    )
    assert res_inv["replayed_qed"] is True
    assert res_inv["tracked_axiom_count"] == 0
    assert res_inv["cli_verified"] is True, f"Inv CLI verify failed: {res_inv}"
    assert res_inv["zero_untrusted_axioms"] is True

    # 3. Track-B O_SMT nonlinear Algebra (`2xy <= x^2 + y^2`) -> certified with 0 trusted axioms!
    p_alg = lean_to_tracett("theorem am_gm_t (x y : Int) : 2 * (x * y) ≤ x * x + y * y := by sorry\n")
    res_alg = export_and_verify_lean_proof(
        p_alg.setup_cmds,
        ["CALL ?0 := O_SMT", "QED"],
        theorem_name=p_alg.name,
    )
    assert res_alg["replayed_qed"] is True
    assert res_alg["tracked_axiom_count"] == 0
    assert res_alg["cli_verified"] is True, f"Alg CLI verify failed: {res_alg}"
    assert res_alg["zero_untrusted_axioms"] is True


def test_fallback_gated_lemma_bank_never_injects_on_stage1() -> None:
    bank = VerifiedLemmaBank.load("data/lemma_bank_v3.jsonl")
    seen_calls: list[list[dict]] = []

    def fake_solver(probs: list[dict]) -> list[dict]:
        seen_calls.append(probs)
        outs = []
        for p in probs:
            has_injected_lemmas = any(c.startswith("LEARN ") for c in p["setup_cmds"])
            if p["id"] == "p_easy":
                # Stage 1 MUST have clean Zone-1 (zero injected lemmas)
                assert not has_injected_lemmas
                outs.append({
                    "id": p["id"],
                    "passed": True,
                    "winning_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "TRY ?4 := refl", "QED"],
                    "tracked_axiom_count": 0,
                })
            elif p["id"] == "p_needs_bank" and has_injected_lemmas:
                outs.append({
                    "id": p["id"],
                    "passed": True,
                    "winning_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $3", "TRY ?4 := refl", "QED"],
                    "tracked_axiom_count": 0,
                })
            else:
                outs.append({"id": p["id"], "passed": False, "winning_cmds": [], "tracked_axiom_count": 0})
        return outs

    items = [
        {"id": "p_easy", "family": "Init.Data.Nat", "lean_source": "theorem easy_t (n : Nat) : n + 0 = n := by sorry\n"},
        {"id": "p_needs_bank", "family": "Init.Data.List", "lean_source": "theorem bank_t (xs : List Nat) : xs ++ [] = xs := by sorry\n"},
    ]
    report = solve_lean_theorems_with_fallback(items, fake_solver, lemma_bank=bank, verify_cli=True)
    assert len(seen_calls) == 2  # Stage 1 (2 clean) + Stage 2 (1 fallback only!)
    assert len(seen_calls[0]) == 2
    assert len(seen_calls[1]) == 1 and seen_calls[1][0]["id"] == "p_needs_bank"
    assert report["stage1_clean_solved"] == 1
    assert report["stage2_fallback_gain"] == 1
    assert report["cli_verified_solved"] == 2
    assert report["zero_untrusted_axiom_solved"] == 2
