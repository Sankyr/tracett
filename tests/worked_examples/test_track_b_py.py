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
    # Phase 7.4: Track-B O_SMT discharges Example 6.3 via Lean 4 `omega` with 0 trusted axioms!
    assert sess.tracked_axiom_count == 0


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


def test_ind_eq_ground_eqtype_literal_discrimination_py() -> None:
    """Spec Section 4.3 Priority 2: unequal ground EqType literals close in 1 step (0 subgoals)."""
    ground_goals = [
        # Nat literal != literal (must close in 1 step, NOT peel succ 5 times!)
        "GOAL ?0 : (-> (Eq _ N5 N7) Bot)",
        # Int literal != literal (same sign, must close in 1 step, NOT peel ineg!)
        "GOAL ?0 : (-> (Eq _ (int <-2>) (int <-5>)) Bot)",
        # List Nat ground unequal literals (same outer cons, must close in 1 step!)
        "GOAL ?0 : (-> (Eq _ (cons N1 (nil Nat)) (cons N2 (nil Nat))) Bot)",
        # Non-dependent sig ground unequal pair literals
        "GOAL ?0 : (-> (Eq (sig Nat Bool) (pair N1 true) (pair N1 false)) Bot)",
    ]
    for goal in ground_goals:
        sess = tracett_core.Session(backend="lean")
        _step_masked(sess, goal, "OK")
        assert sess.step_str("INTRO").startswith("OK")
        # Must close immediately with plain "OK" (0 subgoals spawned)!
        _step_masked(sess, "IND $0", "OK")
        _step_masked(sess, "QED", "OK")
        assert sess.succeeded is True
        assert sess.tracked_axiom_count == 0


def test_ind_eq_sig_pair_injectivity_nondep_and_dep_py() -> None:
    """Spec Section 4.3 Item 4: `sig` `pair` injectivity (non-dep -> 2 eqs; dep -> fst eq iff a1 != a2)."""
    # 1. Non-dependent `sig Nat Bool`: spawns both fst & snd equalities
    sess = tracett_core.Session(backend="lean")
    _step_masked(
        sess,
        "GOAL ?0 : (pi Nat (pi Bool (pi Nat (pi Bool (-> (Eq (sig Nat Bool) (pair ^3 ^2) (pair ^1 ^0)) (And (Eq _ ^3 ^1) (Eq _ ^2 ^0)))))))",
        "OK",
    )
    for _ in range(5):
        assert sess.step_str("INTRO").startswith("OK")
    rep = sess.step_str("IND $4")
    assert rep.startswith("OK [ [ $5 : (Eq _ $0 $2) ; $6 : (Eq _ $1 $3) ; ] ?6 :"), rep
    _step_masked(sess, "TRY ?6 := (pair $5 $6)", "OK")
    _step_masked(sess, "QED", "OK")
    assert sess.succeeded is True
    assert sess.tracked_axiom_count == 0

    # 2. Dependent `sig Nat (Eq _ ^0 N0)`: a1 != a2 spawns 1 fst equality
    sess_dep = tracett_core.Session(backend="lean")
    _step_masked(
        sess_dep,
        "GOAL ?0 : (pi Nat (pi Nat (pi (Eq _ ^1 N0) (pi (Eq _ ^1 N0) (-> (Eq (sig Nat (Eq _ ^0 N0)) (pair ^3 ^1) (pair ^2 ^0)) (Eq _ ^3 ^2))))))",
        "OK",
    )
    for _ in range(5):
        assert sess_dep.step_str("INTRO").startswith("OK")
    rep_dep = sess_dep.step_str("IND $4")
    assert rep_dep.startswith("OK [ [ $5 : (Eq _ $0 $1) ; ] ?6 :"), rep_dep
    _step_masked(sess_dep, "TRY ?6 := $5", "OK")
    _step_masked(sess_dep, "QED", "OK")
    assert sess_dep.succeeded is True
    assert sess_dep.tracked_axiom_count == 0

    # 3. Dependent `sig` with a1 === a2 must return FAIL E_UNSUP (preventing vacuous refl)
    sess_dep_vac = tracett_core.Session(backend="lean")
    _step_masked(
        sess_dep_vac,
        "GOAL ?0 : (pi Nat (pi (-> (Eq _ ^0 N0) Nat) (pi (-> (Eq _ ^1 N0) Nat) (-> (Eq (sig Nat (-> (Eq _ ^0 N0) Nat)) (pair ^2 ^1) (pair ^2 ^0)) (Eq _ ^2 ^2)))))",
        "OK",
    )
    for _ in range(4):
        assert sess_dep_vac.step_str("INTRO").startswith("OK")
    assert sess_dep_vac.step_str("IND $3") == "FAIL E_UNSUP"


def test_mid_branch_learn_nat_comm_and_list_reverse_py() -> None:
    """Phase 6.3: Mid-branch LEARN L1/L2 in Zone 2, BACK persistence, map/fold/Iff, 0 axioms."""
    # 1. List.reverse_reverse via fold-based revAux (L0) + mid-branch LEARN L1 after BACK
    rev_aux_ty = "(-> (List Nat) (-> (List Nat) (List Nat)))"
    rev_aux_def = "(lam (List Nat) (lam (List Nat) (fold (lam (List Nat) (lam Nat (cons ^0 ^1))) ^0 ^1)))"
    rev_rev_aux_ty = "(pi (List Nat) (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1))))"
    rev_rev_aux_pf = (
        "(lam (List Nat) (elim (lam (List Nat) (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1)))) "
        "^0 (lam (List Nat) refl) (lam Nat (lam (List Nat) (lam (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1))) "
        "(lam (List Nat) (^1 (cons ^3 ^0))))))))"
    )
    sess = tracett_core.Session(backend="lean", wit_policy="latest_1")
    _step_masked(sess, f"LEARN L0 : {rev_aux_ty} := {rev_aux_def}", "OK")
    _step_masked(sess, "GOAL ?0 : (pi (List Nat) (Eq _ (L0 (L0 ^0 (nil Nat)) (nil Nat)) ^0))", "OK")
    assert sess.step_str("INTRO").startswith("OK")
    assert sess.step_str("IND $0").startswith("OK")
    assert sess.step_str("TRY ?2 := refl").startswith("OK")
    assert sess.step_str("TRY ?3 := refl") == "FAIL E_UNIF"
    _step_masked(sess, "BACK ?1", "BAN ?1 := IND $0 FAIL E_UNIF")
    _step_masked(sess, f"LEARN L1 : {rev_rev_aux_ty} := {rev_rev_aux_pf}", "OK")
    _step_masked(sess, "TRY ?1 := (L1 $0 (nil Nat))", "OK")
    _step_masked(sess, "QED", "OK")
    assert sess.succeeded is True
    assert sess.tracked_axiom_count == 0
    snap = sess.snapshot_text()
    assert "<Z2>" in snap and "LEARN L1 :" in snap

    # 2. List.map_concat & transparent Iff.comm
    s2 = tracett_core.Session(backend="lean")
    _step_masked(
        s2,
        "GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (pi (List Nat) (Eq _ (map ^2 (concat ^1 ^0)) (concat (map ^2 ^1) (map ^2 ^0))))))",
        "OK",
    )
    for _ in range(3):
        assert s2.step_str("INTRO").startswith("OK")
    assert s2.step_str("IND $1").startswith("OK")
    assert s2.step_str("TRY ?4 := refl").startswith("OK")
    assert s2.step_str("RW $5").startswith("OK")
    _step_masked(s2, "TRY ?6 := refl", "OK")
    _step_masked(s2, "QED", "OK")
    assert s2.succeeded is True and s2.tracked_axiom_count == 0

    s3 = tracett_core.Session(backend="lean")
    _step_masked(s3, "GOAL ?0 : (pi Prop (pi Prop (-> (Iff ^1 ^0) (Iff ^0 ^1))))", "OK")
    for _ in range(3):
        assert s3.step_str("INTRO").startswith("OK")
    _step_masked(s3, "TRY ?3 := (pair (snd $2) (fst $2))", "OK")
    _step_masked(s3, "QED", "OK")
    assert s3.succeeded is True and s3.tracked_axiom_count == 0


def test_lean_mask_hardening_no_code_bleed_and_active_back_py() -> None:
    """Verify Track-A Code/STEP tokens are gated off on Lean and BACK only allows active marks."""
    sess = tracett_core.Session(backend="lean")
    _step_masked(sess, "GOAL ?0 : (pi Nat (Eq _ ^0 ^0))", "OK")

    back_id = tracett_core.py_tokenize("BACK")[0]
    step_id = tracett_core.py_tokenize("STEP")[0]
    hole0_id = tracett_core.py_tokenize("?0")[0]
    hole1_id = tracett_core.py_tokenize("?1")[0]
    slot0_id = tracett_core.py_tokenize("@0")[0]

    m0 = sess.logit_mask([])
    assert m0[step_id] is False
    assert m0[back_id] is False

    assert sess.step_str("INTRO").startswith("OK")
    assert sess.logit_mask([])[back_id] is True
    m_back = sess.logit_mask([back_id])
    assert m_back[hole0_id] is True
    assert m_back[hole1_id] is False
    assert m_back[slot0_id] is False

    # Track-A Code tokens must be blocked after `TRY ?1 := (`
    pref = list(tracett_core.py_tokenize("TRY ?1 := ("))
    m_term = sess.logit_mask(pref)
    for tok_str in ("c_var", "c_const", "c_let", "c_op", "c_app", "Code", "run", "cost"):
        tid = tracett_core.py_tokenize(tok_str)[0]
        assert m_term[tid] is False, f"{tok_str} must be blocked on Lean backend"
    # EVAL must be blocked at pos 0 on Lean backend
    eval_id = tracett_core.py_tokenize("EVAL")[0]
    assert m0[eval_id] is False
    assert sess.logit_mask([])[eval_id] is False


def test_lean_try_inl_inr_pair_e_type_and_ban_trie_py() -> None:
    """Verify ill-typed inl/inr/pair fail immediately with FAIL E_TYPE and BAN trie blocks dup proposals."""
    s = tracett_core.Session(backend="lean")
    _step_masked(s, "GOAL ?0 : (pi Prop (pi Prop (-> ^1 (Or ^1 ^0))))", "OK")
    for _ in range(3):
        assert s.step_str("INTRO").startswith("OK")
    assert s.step_str("TRY ?3 := (inr $2)") == "FAIL E_TYPE"
    assert s.focus == 3
    _step_masked(s, "TRY ?3 := (inl $2)", "OK")
    _step_masked(s, "QED", "OK")
    assert s.succeeded is True

    # Track-A exact-BAN prefix-trie blocking via Python bindings
    ta = tracett_core.Session(backend="track_a", wit_policy="latest_1")
    ta.step_str("LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N1)))")
    ta.step_str("GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))")
    ta.step_str("STEP @0 : (Code BV32 BV32) := (c_var N0)")
    ta.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))")
    ta.step_str("CALL ?1 := O_SMT")
    assert ta.step_str("BACK @0").startswith("BAN @0 : (Code BV32 BV32) := (c_var N0)")
    pref = list(tracett_core.py_tokenize("STEP @0 : (Code BV32 BV32) := ("))
    m_lp = ta.logit_mask(pref)
    cvar_id = tracett_core.py_tokenize("c_var")[0]
    cop_id = tracett_core.py_tokenize("c_op")[0]
    assert m_lp[cvar_id] is False
    assert m_lp[cop_id] is True



