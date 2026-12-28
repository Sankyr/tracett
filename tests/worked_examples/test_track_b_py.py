"""Milestone 5 Phase 5.2 end-to-end Python tests for Track B (`backend='lean'`) and `wit_policy`.

Verifies ALL 5 Track-B Spec Worked Examples (6.2, 6.3 + buggy-invariant WIT, 6.6, 6.7, 6.9)
through `tracett_core.Session(backend='lean')` with 100% `logit_mask` legality on every gold
token + trailing newline, negative soundness checks, and Recency-Bounded `wit_policy`.
"""

from __future__ import annotations

import pytest
import tracett_core

NEWLINE_ID = tracett_core.py_tokenize("\n")[0]


def _step_masked(sess: tracett_core.Session, cmd: str, expected_reply: str) -> None:
    toks = tracett_core.py_tokenize(cmd)
    for i, tok_id in enumerate(toks):
        mask = sess.logit_mask(toks[:i])
        assert mask[tok_id], (
            f"logit_mask rejected gold token {tracett_core.py_detokenize([tok_id])!r} "
            f"(id={tok_id}) at pos {i} in {cmd!r}"
        )
    mask_nl = sess.logit_mask(toks)
    assert mask_nl[NEWLINE_ID], f"logit_mask rejected trailing newline after {cmd!r}"
    rep_toks, rep_text = sess.step_tokens(toks)
    assert rep_text == expected_reply, f"cmd={cmd!r}: expected {expected_reply!r}, got {rep_text!r}"
    assert tracett_core.py_detokenize(rep_toks) == expected_reply


def test_session_invalid_backend_and_wit_policy_raise() -> None:
    with pytest.raises(ValueError, match="unknown backend"):
        tracett_core.Session(backend="does_not_exist")
    with pytest.raises(ValueError, match="wit_policy"):
        tracett_core.Session(wit_policy="bad_policy")


def test_example_6_2_or_commutativity_py() -> None:
    sess = tracett_core.Session(backend="lean")
    assert sess.backend == "lean"
    _step_masked(sess, "GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))", "OK")
    _step_masked(sess, "INTRO", "OK [ [ $0 : Prop ; ] ?1 : (pi Prop (-> (Or $0 ^0) (Or ^0 $0))) ; ]")
    _step_masked(sess, "INTRO", "OK [ [ $1 : Prop ; ] ?2 : (-> (Or $0 $1) (Or $1 $0)) ; ]")
    _step_masked(sess, "INTRO", "OK [ [ $2 : (Or $0 $1) ; ] ?3 : (Or $1 $0) ; ]")
    _step_masked(sess, "IND $2", "OK [ [ $3 : $0 ; ] ?4 : (Or $1 $0) ; [ $3 : $1 ; ] ?5 : (Or $1 $0) ; ]")
    _step_masked(
        sess,
        "TRY ?4 := (inr $3)",
        "OK [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; $3 : $1 ; ] ?5 : (Or $1 $0) ; ]",
    )
    _step_masked(sess, "TRY ?5 := (inl $3)", "OK")
    _step_masked(sess, "QED", "OK")
    assert sess.succeeded is True
    assert sess.tracked_axiom_count == 0


def test_example_6_3_int_inv_reach_and_buggy_invariant_wit_py() -> None:
    sess = tracett_core.Session(backend="lean")
    _step_masked(
        sess,
        "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (add ^1 (int N1)))))",
        "OK",
    )
    _step_masked(sess, "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))", "OK")
    _step_masked(
        sess,
        "INTRO",
        "OK [ [ $0 : Int ; ] ?1 : (-> (Reach _ L0 (int N0) $0) (Le (int N0) $0)) ; ]",
    )
    _step_masked(
        sess,
        "INTRO",
        "OK [ [ $1 : (Reach _ L0 (int N0) $0) ; ] ?2 : (Le (int N0) $0) ; ]",
    )
    # Buggy invariant check emits FAIL E_TEST WIT [...] under unencoded `$1 : Reach ...`
    bad_rep = sess.step_str(
        "CALL _ := O_SMT (pi Int (pi Int (-> (Eq _ ^1 (int N0)) (-> (L0 ^1 ^0) (Eq _ ^0 (int N0))))))"
    )
    assert bad_rep.startswith("FAIL E_TEST WIT [")
    assert "^1 := (int N0)" in bad_rep and "^0 := (int N1)" in bad_rep

    _step_masked(
        sess,
        "TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)",
        "OK [ [ ] ?3 : (Le (int N0) (int N0)) ; [ ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]",
    )
    _step_masked(
        sess,
        "TRY ?3 := decide",
        "OK [ [ $0 : Int ; $1 : (Reach _ L0 (int N0) $0) ; ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]",
    )
    _step_masked(sess, "CALL ?4 := O_SMT", "OK")
    _step_masked(sess, "QED", "OK")
    assert sess.succeeded is True
    assert sess.tracked_axiom_count == 1


def test_example_6_6_lean_backend_roundtrip_and_mask() -> None:
    sess = tracett_core.Session(backend="lean")
    assert sess.backend == "lean"

    _step_masked(sess, "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))", "OK")
    _step_masked(sess, "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))", "OK")
    _step_masked(sess, "INTRO", "OK [ [ $0 : Nat ; ] ?1 : (Eq _ (L0 $0) $0) ; ]")
    _step_masked(
        sess,
        "IND $0",
        "OK [ [ ] ?2 : (Eq _ (L0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    )
    _step_masked(
        sess,
        "TRY ?2 := refl",
        "OK [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    )
    _step_masked(sess, "RW $2", "FAIL E_UNIF")
    _step_masked(sess, "BACK ?1", "BAN ?1 := IND $0 FAIL E_UNIF")

    mid_snap = sess.snapshot_text()
    assert "BAN ?1 := IND $0 FAIL E_UNIF" in mid_snap
    assert "TRY ?2 := refl" not in mid_snap
    assert sess.focus == 1

    _step_masked(sess, "UNFOLD L0", "OK [ [ ] ?2 : (Eq _ (add $0 N0) $0) ; ]")
    _step_masked(
        sess,
        "IND $0",
        "OK [ [ ] ?3 : (Eq _ (add N0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]",
    )
    _step_masked(
        sess,
        "TRY ?3 := refl",
        "OK [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]",
    )
    _step_masked(sess, "RW $2", "OK [ [ ] ?5 : (Eq _ (succ $1) (succ $1)) ; ]")
    _step_masked(sess, "TRY ?5 := refl", "OK")
    _step_masked(sess, "QED", "OK")

    assert sess.succeeded is True
    assert sess.terminated is True
    assert sess.tracked_axiom_count == 0
    assert sess.focus is None
    assert "<EOS>" in sess.snapshot_text()


def test_example_6_7_hypothesis_unfolding_py() -> None:
    sess = tracett_core.Session(backend="lean")
    _step_masked(sess, "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))", "OK")
    _step_masked(sess, "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))", "OK")
    _step_masked(sess, "INTRO", "OK [ [ $0 : Nat ; ] ?1 : (Eq _ (L0 $0) $0) ; ]")
    _step_masked(
        sess,
        "IND $0",
        "OK [ [ ] ?2 : (Eq _ (L0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    )
    _step_masked(
        sess,
        "TRY ?2 := refl",
        "OK [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    )
    _step_masked(sess, "UNFOLD L0", "OK [ [ ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]")
    _step_masked(
        sess,
        "UNFOLD L0 $2",
        "OK [ [ $3 : (Eq _ (add $1 N0) $1) ; ] ?5 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]",
    )
    _step_masked(sess, "RW $3", "OK [ [ ] ?6 : (Eq _ (succ $1) (succ $1)) ; ]")
    _step_masked(sess, "TRY ?6 := refl", "OK")
    _step_masked(sess, "QED", "OK")
    assert sess.succeeded is True
    assert sess.tracked_axiom_count == 0


def test_example_6_9_list_conditional_induction_and_eq_discrim_py() -> None:
    sess = tracett_core.Session(backend="lean")
    _step_masked(
        sess,
        "GOAL ?0 : (pi (List Nat) (pi (List Nat) (-> (Eq _ (concat ^1 ^0) (nil Nat)) (Eq _ ^1 (nil Nat)))))",
        "OK",
    )
    _step_masked(
        sess,
        "INTRO",
        "OK [ [ $0 : (List Nat) ; ] ?1 : (pi (List Nat) (-> (Eq _ (concat $0 ^0) (nil Nat)) (Eq _ $0 (nil Nat)))) ; ]",
    )
    _step_masked(
        sess,
        "INTRO",
        "OK [ [ $1 : (List Nat) ; ] ?2 : (-> (Eq _ (concat $0 $1) (nil Nat)) (Eq _ $0 (nil Nat))) ; ]",
    )
    _step_masked(
        sess,
        "INTRO",
        "OK [ [ $2 : (Eq _ (concat $0 $1) (nil Nat)) ; ] ?3 : (Eq _ $0 (nil Nat)) ; ]",
    )
    _step_masked(
        sess,
        "IND $0",
        "OK [ [ $3 : (Eq _ (concat (nil Nat) $1) (nil Nat)) ; ] ?4 : (Eq _ (nil Nat) (nil Nat)) ; [ $3 : Nat ; $4 : (List Nat) ; $5 : (-> (Eq _ (concat $4 $1) (nil Nat)) (Eq _ $4 (nil Nat))) ; $6 : (Eq _ (concat (cons $3 $4) $1) (nil Nat)) ; ] ?5 : (Eq _ (cons $3 $4) (nil Nat)) ; ]",
    )
    _step_masked(
        sess,
        "TRY ?4 := refl",
        "OK [ [ $0 : (List Nat) ; $1 : (List Nat) ; $2 : (Eq _ (concat $0 $1) (nil Nat)) ; $3 : Nat ; $4 : (List Nat) ; $5 : (-> (Eq _ (concat $4 $1) (nil Nat)) (Eq _ $4 (nil Nat))) ; $6 : (Eq _ (concat (cons $3 $4) $1) (nil Nat)) ; ] ?5 : (Eq _ (cons $3 $4) (nil Nat)) ; ]",
    )
    _step_masked(sess, "IND $6", "OK")
    _step_masked(sess, "QED", "OK")
    assert sess.succeeded is True
    assert sess.tracked_axiom_count == 0


def test_wit_policy_recency_bounded_py() -> None:
    def run_two_fails(policy: str) -> str:
        s = tracett_core.Session(backend="track_a", wit_policy=policy)
        assert s.wit_policy == policy
        s.step_str("LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))")
        s.step_str("GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))")
        s.step_str("STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))")
        s.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))")
        s.step_str("CALL _ := O_FUZZ ?1")
        s.step_str("BACK @0")
        s.step_str("STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1E>)))))")
        s.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))")
        s.step_str("CALL _ := O_FUZZ ?1")
        s.step_str("BACK @0")
        return s.snapshot_text()

    assert run_two_fails("all").count("WIT [") == 2
    snap_l1 = run_two_fails("latest_1")
    assert snap_l1.count("WIT [") == 1
    assert "<1E>))))) FAIL E_TEST WIT [" in snap_l1
    assert "<1F>))))) FAIL E_TEST\n" in snap_l1
    assert run_two_fails("none").count("WIT [") == 0
