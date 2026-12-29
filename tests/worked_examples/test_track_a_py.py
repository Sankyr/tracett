"""Python-side PyO3 integration tests for tracett_core (Spec Examples 6.1, 6.4, 6.5, 6.8)."""

import pytest
import tracett_core


def replay(turns):
    sess = tracett_core.Session()
    for cmd, expected in turns:
        toks = tracett_core.py_tokenize(cmd)
        # Verify logit mask allows every gold token + newline (14)
        for i in range(len(toks)):
            mask = sess.logit_mask(toks[:i])
            assert len(mask) == 256
            assert mask[toks[i]], f"mask blocked token {toks[i]} at pos {i} in {cmd}"
        assert sess.logit_mask(toks)[14], f"mask blocked newline in {cmd}"

        rep_toks, rep_str = sess.step_tokens(toks)
        assert rep_str == expected, f"cmd={cmd}\n  got: {rep_str}\n  exp: {expected}"
        assert tracett_core.py_detokenize(rep_toks) == expected
    assert sess.succeeded
    assert sess.terminated
    return sess


def test_vocab_constants():
    assert tracett_core.VOCAB_SIZE == 256
    assert tracett_core.USED_VOCAB_SIZE == 252


def test_example_6_1_py():
    sess = replay([
        (
            "LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))",
            "OK",
        ),
        (
            "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))",
            "OK",
        ),
        (
            "STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))",
            "OK",
        ),
        (
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "OK [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]",
        ),
        (
            "CALL _ := O_FUZZ ?1",
            "FAIL E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]",
        ),
        (
            "BACK @0",
            "BAN @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>))))) FAIL E_TEST WIT [ ^0 := (bv BV32 <80000000>) ; ]",
        ),
        (
            "STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))))",
            "OK",
        ),
        (
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "OK [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N4) ; ]",
        ),
        (
            "CALL ?1 := O_SMT",
            "OK [ [ ] ?2 : (Lt (cost @0) N4) ; ]",
        ),
        ("TRY ?2 := decide", "OK"),
        ("QED", "OK"),
    ])
    assert sess.tracked_axiom_count == 1
    snap = sess.snapshot_tokens()
    assert snap[0] == 1   # <BOS>
    assert snap[-1] == 2  # <EOS>
    assert 3 in snap and 4 in snap  # <Z2>, <Z3>


def test_example_6_4_6_5_6_8_py():
    # 6.4
    replay([
        (
            "LEARN L0 : (-> (sig BV32 BV32) BV32) := (lam (sig BV32 BV32) (mul (add (fst ^0) (snd ^0)) (add (fst ^0) (snd ^0))))",
            "OK",
        ),
        (
            "GOAL ?0 : (sig (Code (sig BV32 BV32) BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
            "OK",
        ),
        (
            "STEP @0 : (Code (sig BV32 BV32) BV32) := (c_let (c_op add (c_op fst (c_var N0)) (c_op snd (c_var N0))) (c_op mul (c_var N1) (c_var N1)))",
            "OK",
        ),
        (
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "OK [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N3) ; ]",
        ),
        ("CALL ?1 := O_SMT", "OK [ [ ] ?2 : (Lt (cost @0) N3) ; ]"),
        ("TRY ?2 := decide", "OK"),
        ("QED", "OK"),
    ])
    # 6.5
    replay([
        ("LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N2)) (bv BV32 N1)))", "OK"),
        ("GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))", "OK"),
        ("STEP @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := ?1", "OK [ [ ] ?1 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) ; ]"),
        ("CALL _ := O_FUZZ ?1", "FAIL E_TEST WIT [ ^0 := (bv BV32 N0) ; ]"),
        ("BACK ?1", "BAN @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := _ FAIL E_TEST WIT [ ^0 := (bv BV32 N0) ; ]"),
        ("STEP @0 : (Code BV32 BV32) := ?1", "OK [ [ ] ?1 : (Code BV32 BV32) ; ]"),
        ("TRY ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv BV32 N1)))", "OK [ [ ] ?2 : (Code BV32 BV32) ; ]"),
        ("TRY ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N1)))", "OK [ [ ] ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3))) ; ]"),
        ("TRY ?0 := (pair @0 (pair ?3 ?4))", "OK [ [ ] ?3 : (Eqv _ _ (run @0) L0) ; [ ] ?4 : (Lt (cost @0) N3) ; ]"),
        ("CALL ?3 := O_SMT", "OK [ [ ] ?4 : (Lt (cost @0) N3) ; ]"),
        ("TRY ?4 := decide", "OK"),
        ("QED", "OK"),
    ])
    # 6.8
    replay([
        ("LEARN L0 : (-> BV16 BV32) := (lam BV16 (zext BV32 (concat (extract N7 N0 ^0) (extract N15 N8 ^0))))", "OK"),
        ("GOAL ?0 : (sig (Code BV16 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N5)))", "OK"),
        ("STEP @0 : (Code BV16 BV32) := (c_op zext BV32 (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0))))", "OK"),
        ("TRY ?0 := (pair @0 (pair ?1 ?2))", "OK [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N5) ; ]"),
        ("CALL ?1 := O_SMT", "OK [ [ ] ?2 : (Lt (cost @0) N5) ; ]"),
        ("TRY ?2 := decide", "OK"),
        ("QED", "OK"),
    ])


def test_mask_hardening_active_back_and_bv_hex_cap_py():
    sess = tracett_core.Session(backend="track_a")
    assert sess.step_str("LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N1)))") == "OK"
    assert sess.step_str("GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))") == "OK"

    back_id = tracett_core.py_tokenize("BACK")[0]
    step_id = tracett_core.py_tokenize("STEP")[0]
    slot0_id = tracett_core.py_tokenize("@0")[0]
    slot1_id = tracett_core.py_tokenize("@1")[0]
    hole0_id = tracett_core.py_tokenize("?0")[0]
    hole1_id = tracett_core.py_tokenize("?1")[0]
    rangle_id = tracett_core.py_tokenize(">")[0]

    # Empty Zone 3 and EVAL-only Zone 3: BACK must be blocked
    assert sess.logit_mask([])[step_id] is True
    assert sess.logit_mask([])[back_id] is False
    assert sess.step_str("EVAL (L0 (bv BV8 N0))").startswith("RES ")
    assert sess.logit_mask([])[back_id] is False

    # After STEP @0, BACK is allowed with ONLY @0 and ?0
    assert sess.step_str("STEP @0 : (Code BV8 BV8) := (c_var N0)") == "OK"
    assert sess.logit_mask([])[back_id] is True
    m_back = sess.logit_mask([back_id])
    assert m_back[slot0_id] is True and m_back[hole0_id] is True
    assert m_back[slot1_id] is False and m_back[hole1_id] is False

    # BV8 hex literal caps strictly at 2 hex digits (forcing `>`)
    bv8_at_cap = list(tracett_core.py_tokenize("STEP @1 : (Code BV8 BV8) := (c_const (bv BV8 <22>))"))[:-3]
    m_bv8 = sess.logit_mask(bv8_at_cap)
    assert m_bv8[rangle_id] is True
    hex0_id = tracett_core.py_tokenize("<10>")[2]  # '0'
    for d in range(16):
        assert m_bv8[hex0_id + d] is False

    # BV16 hex literal caps strictly at 4 hex digits
    bv16_at_cap = list(tracett_core.py_tokenize("EVAL (bv BV16 <FFFF>)"))[:-2]
    m_bv16 = sess.logit_mask(bv16_at_cap)
    assert m_bv16[rangle_id] is True
    for d in range(16):
        assert m_bv16[hex0_id + d] is False
