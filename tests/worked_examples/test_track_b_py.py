"""Milestone 5 Phase 5.1 end-to-end Python test for Track B (`backend='lean'`).

Verifies Spec Example 6.6 round-tripping through `tracett_core.Session(backend='lean')`
with 100% `logit_mask` legality on every gold token + trailing newline, exact canonical
replies, 3-zone `BAN ?1 := IND $0 FAIL E_UNIF` snapshot, and zero tracked axioms.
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


def test_session_invalid_backend_raises() -> None:
    with pytest.raises(ValueError, match="unknown backend"):
        tracett_core.Session(backend="does_not_exist")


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
