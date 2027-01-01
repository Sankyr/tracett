//! Milestone 1 (v1.0-alpha Rust Track-A) End-to-End & Invariant Verification Suite.
//! Replays Spec Examples 6.1, 6.4, 6.5, and 6.8 with exact reply verification,
//! verifies the LL(2) + scope/arity logit mask on every gold token, and tests
//! canonical grammar rules, arithmetic parity, O_FUZZ, O_SMT, 3-zone BACK/BAN/WIT,
//! and anti-DoS caps.

use tracett_core::ast::*;
use tracett_core::machine::{MachineConfig, SearchMachine};
use tracett_core::mask::compute_logit_mask;
use tracett_core::parser::{parse_cmd_str, parse_reply_tokens};
use tracett_core::printer::{cap_term, reply_to_string, term_tokens};
use tracett_core::vocab::{detokenize, tokenize, Token, TOKEN_STRS, USED_VOCAB_SIZE};

fn replay_and_verify(turns: &[(&str, &str)]) -> SearchMachine {
    let mut m = SearchMachine::new(MachineConfig::default());
    for (idx, &(cmd_str, expected_reply)) in turns.iter().enumerate() {
        let cmd_toks = tokenize(cmd_str).unwrap_or_else(|e| panic!("turn {} tokenize failed: {}", idx, e));
        // Verify logit mask allows EVERY gold token of the command + terminating newline!
        for pos in 0..cmd_toks.len() {
            let mask = compute_logit_mask(&m, &cmd_toks[..pos]);
            let next_tok = cmd_toks[pos];
            assert!(
                mask[next_tok as usize],
                "logit mask blocked gold token {:?} at pos {} in turn {} (`{}`)",
                next_tok, pos, idx, cmd_str
            );
        }
        let end_mask = compute_logit_mask(&m, &cmd_toks);
        assert!(
            end_mask[Token::Newline as usize],
            "logit mask blocked trailing Newline in turn {} (`{}`)",
            idx, cmd_str
        );

        let reply = m.step_tokens(&cmd_toks);
        let actual = reply_to_string(&reply);
        assert_eq!(
            actual, expected_reply,
            "turn {} (`{}`) reply mismatch!\n  actual:   {}\n  expected: {}",
            idx, cmd_str, actual, expected_reply
        );
    }
    assert!(m.succeeded, "trace did not succeed with QED");
    assert!(m.terminated, "trace should be terminated after QED");
    m
}

#[test]
fn test_vocab_exact_252_bijection() {
    assert_eq!(USED_VOCAB_SIZE, 252);
    assert_eq!(TOKEN_STRS.len(), 252);
    for id in 0..252u8 {
        let tok = Token::from_u8(id).expect("valid token id");
        assert_eq!(tok.as_u8(), id);
        let s = tok.as_str();
        assert_eq!(Token::from_str(s), Some(tok), "roundtrip failed for {:?}", s);
    }
    for id in 252..=255u8 {
        assert!(Token::from_u8(id).is_none());
    }
}

#[test]
fn test_spec_example_6_1_relu_bv32() {
    let turns = [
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
    ];
    let m = replay_and_verify(&turns);
    // Root-emptying BACK @0 MUST place the BAN permanently in Zone 2!
    assert_eq!(m.zone1.len(), 2); // LEARN L0 + GOAL ?0
    assert_eq!(m.zone2.len(), 1); // root BAN @0
    assert_eq!(m.state.tracked_axioms.len(), 1); // 1 tracked O_SMT axiom
    let snap = m.snapshot_tokens();
    assert_eq!(snap.first(), Some(&Token::Bos));
    assert_eq!(snap.last(), Some(&Token::Eos));
}

#[test]
fn test_spec_example_6_4_multi_arg_c_let_dag() {
    let turns = [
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
        (
            "CALL ?1 := O_SMT",
            "OK [ [ ] ?2 : (Lt (cost @0) N3) ; ]",
        ),
        ("TRY ?2 := decide", "OK"),
        ("QED", "OK"),
    ];
    let m = replay_and_verify(&turns);
    assert_eq!(m.zone2.len(), 0);
}

#[test]
fn test_spec_example_6_5_local_cut_and_c_app() {
    let turns = [
        (
            "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N2)) (bv BV32 N1)))",
            "OK",
        ),
        (
            "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
            "OK",
        ),
        (
            "STEP @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := ?1",
            "OK [ [ ] ?1 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) ; ]",
        ),
        (
            "CALL _ := O_FUZZ ?1",
            "FAIL E_TEST WIT [ ^0 := (bv BV32 N0) ; ]",
        ),
        (
            "BACK ?1",
            "BAN @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := _ FAIL E_TEST WIT [ ^0 := (bv BV32 N0) ; ]",
        ),
        (
            "STEP @0 : (Code BV32 BV32) := ?1",
            "OK [ [ ] ?1 : (Code BV32 BV32) ; ]",
        ),
        (
            "TRY ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv BV32 N1)))",
            "OK [ [ ] ?2 : (Code BV32 BV32) ; ]",
        ),
        (
            "TRY ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N1)))",
            "OK [ [ ] ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3))) ; ]",
        ),
        (
            "TRY ?0 := (pair @0 (pair ?3 ?4))",
            "OK [ [ ] ?3 : (Eqv _ _ (run @0) L0) ; [ ] ?4 : (Lt (cost @0) N3) ; ]",
        ),
        (
            "CALL ?3 := O_SMT",
            "OK [ [ ] ?4 : (Lt (cost @0) N3) ; ]",
        ),
        ("TRY ?4 := decide", "OK"),
        ("QED", "OK"),
    ];
    let m = replay_and_verify(&turns);
    assert_eq!(m.zone2.len(), 1); // root cut-abort BAN moved permanently to Zone 2
}

#[test]
fn test_spec_example_6_8_cross_width_bv16_bv32() {
    let turns = [
        (
            "LEARN L0 : (-> BV16 BV32) := (lam BV16 (zext BV32 (concat (extract N7 N0 ^0) (extract N15 N8 ^0))))",
            "OK",
        ),
        (
            "GOAL ?0 : (sig (Code BV16 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N5)))",
            "OK",
        ),
        (
            "STEP @0 : (Code BV16 BV32) := (c_op zext BV32 (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0))))",
            "OK",
        ),
        (
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "OK [ [ ] ?1 : (Eqv _ _ (run @0) L0) ; [ ] ?2 : (Lt (cost @0) N5) ; ]",
        ),
        (
            "CALL ?1 := O_SMT",
            "OK [ [ ] ?2 : (Lt (cost @0) N5) ; ]",
        ),
        ("TRY ?2 := decide", "OK"),
        ("QED", "OK"),
    ];
    replay_and_verify(&turns);
}

#[test]
fn test_canonical_parser_rejections_and_caps() {
    // Non-canonical literals & widths -> E_TERM
    for bad in [
        "GOAL ?0 : (Eq Nat <1> N1)",
        "GOAL ?0 : (Eq Nat <0F> N15)",
        "GOAL ?0 : (BV N8)",
        "GOAL ?0 : (BV <10>)",
        "GOAL ?0 : (BV <20>)",
        "GOAL ?0 : (BV <40>)",
        "GOAL ?0 : (Eq BV8 (bv N8 N0) (bv BV8 N0))",
        "EVAL (bv BV8 N0) N0", // EVAL fuel requires PosLit >= 1
        "TRY ?0 := (lam Nat ^+<7>)",
        "GOAL ?0 : (Type <10>)",
    ] {
        let err = parse_cmd_str(bad).expect_err(&format!("should reject `{}`", bad));
        assert_eq!(err.err, ErrCode::Term, "wrong ErrCode for `{}`", bad);
    }

    // Structural cap BV > 4096 -> E_UNSUP
    let err = parse_cmd_str("GOAL ?0 : (BV <1001>)").unwrap_err();
    assert_eq!(err.err, ErrCode::Unsup);

    // Type N15 sort overflow -> E_UNSUP
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : (Type N15)"), Reply::Fail { err: ErrCode::Unsup, wit: vec![] });
}

#[test]
fn test_eval_vs_smt_arithmetic_edge_cases() {
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));

    // 1. BV div x 0 = 0, mod x 0 = x (both decide and O_SMT!)
    let checks = [
        "(Eq BV8 (div (bv BV8 <FF>) (bv BV8 N0)) (bv BV8 N0))",
        "(Eq BV8 (mod (bv BV8 <AB>) (bv BV8 N0)) (bv BV8 <AB>))",
        // 2. BV shifts with k >= w
        "(Eq BV8 (shl (bv BV8 <FF>) (bv BV8 N8)) (bv BV8 N0))",
        "(Eq BV8 (lshr (bv BV8 <FF>) (bv BV8 N9)) (bv BV8 N0))",
        "(Eq BV8 (ashr (bv BV8 <80>) (bv BV8 N8)) (bv BV8 <FF>))",
        "(Eq BV8 (ashr (bv BV8 <7F>) (bv BV8 N8)) (bv BV8 N0))",
        // 3. w = 1 signed comparison: 1 is -1 <s 0
        "(sLt (bv N1 N1) (bv N1 N0))",
        "(Lt (bv N1 N0) (bv N1 N1))",
        // 4. Int Euclidean div/mod with negative operands
        "(Eq Int (div (int <-7>) (int N3)) (int <-3>))",
        "(Eq Int (mod (int <-7>) (int N3)) (int N2))",
        "(Eq Int (div (int <-7>) (int <-3>)) (int N3))",
        "(Eq Int (mod (int <-7>) (int <-3>)) (int N2))",
        "(Eq Int (div (int N7) (int <-3>)) (int <-2>))",
        "(Eq Int (mod (int N7) (int <-3>)) (int N1))",
        "(Eq Int (div (int <-7>) (int N0)) (int N0))",
        "(Eq Int (mod (int <-7>) (int N0)) (int <-7>))",
        // 5. Quantified BV div/mod by 0 identity in O_SMT
        "(pi BV8 (And (Eq _ (div ^0 (bv BV8 N0)) (bv BV8 N0)) (Eq _ (mod ^0 (bv BV8 N0)) ^0)))",
    ];

    for prop in checks {
        let smt_cmd = format!("CALL _ := O_SMT {}", prop);
        assert_eq!(m.step_str(&smt_cmd), Reply::Ok(vec![]), "O_SMT failed on {}", prop);
        // Reset non-mutating counter via dummy STEP/BACK? Just create fresh session per check!
        m = SearchMachine::default();
        assert_eq!(m.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));
    }

    // Verify EVAL matches directly on BV div/mod/shift & Euclidean Int
    assert_eq!(
        reply_to_string(&m.step_str("EVAL (div (bv BV8 <FF>) (bv BV8 N0))")),
        "RES (bv BV8 N0)"
    );
    assert_eq!(
        reply_to_string(&m.step_str("EVAL (mod (int <-7>) (int <-3>))")),
        "RES (int N2)"
    );
}

#[test]
fn test_smt_e_conf_vs_e_test_and_fuzz_equality_elim() {
    // 1. O_SMT refutation with zero unencoded ctx -> FAIL E_CONF WIT [ ^0 := ... ; ]
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : (pi BV8 (Eq _ ^0 (bv BV8 N0)))"), Reply::Ok(vec![]));
    let r = m.step_str("CALL ?0 := O_SMT");
    match r {
        Reply::Fail { err: ErrCode::Conf, wit } => {
            assert_eq!(wit.len(), 1);
            assert_eq!(wit[0].var, WitVar::Loc(0));
        }
        other => panic!("expected FAIL E_CONF with WIT, got {:?}", other),
    }

    // 2. O_FUZZ with flattened-sig equality elimination passes (not vacuous E_FUEL!)
    let mut m2 = SearchMachine::default();
    assert_eq!(
        m2.step_str("GOAL ?0 : (pi (sig BV8 BV8) (-> (Eq _ (fst ^0) (snd ^0)) (Eq _ (bxor (fst ^0) (snd ^0)) (bv BV8 N0))))"),
        Reply::Ok(vec![])
    );
    assert_eq!(m2.step_str("CALL _ := O_FUZZ ?0"), Reply::Ok(vec![]));

    // 3. Vacuous O_FUZZ precondition (False) -> FAIL E_FUEL
    let mut m3 = SearchMachine::default();
    assert_eq!(
        m3.step_str("GOAL ?0 : (pi BV8 (-> Bot (Eq _ ^0 (bv BV8 N0))))"),
        Reply::Ok(vec![])
    );
    assert_eq!(
        m3.step_str("CALL _ := O_FUZZ ?0"),
        Reply::Fail { err: ErrCode::Fuel, wit: vec![] }
    );
}

#[test]
fn test_cap_oversized_leaf_and_ban_ll2_parseable() {
    // Build a huge 80-hex-digit NatLit (> 64 tokens!) inside a term
    let big_hex: String = "F".repeat(80);
    let huge_val = num_bigint::BigUint::parse_bytes(big_hex.as_bytes(), 16).unwrap();
    let t = SurfaceTerm::App(
        Box::new(SurfaceTerm::Std(StdSym::Add)),
        vec![SurfaceTerm::NatLit(huge_val), SurfaceTerm::NatLit(num_bigint::BigUint::from(1u32))],
    );
    let capped = cap_term(&t, BAN_TOKEN_BUDGET);
    let toks = term_tokens(&capped);
    assert!(toks.len() <= BAN_TOKEN_BUDGET, "capped len {} > 64", toks.len());
    // Must re-parse cleanly inside a BAN reply!
    let ban = Reply::Ban {
        body: BanBody::Hole { hole: 0, rhs: BanRhs::Term(capped) },
        err: Some(ErrCode::Type),
        wit: vec![],
    };
    let ban_str = reply_to_string(&ban);
    let reparsed = parse_reply_tokens(&tokenize(&ban_str).unwrap()).unwrap();
    assert_eq!(reparsed, ban);
    let _ = detokenize(&toks);
}

#[test]
fn test_solved_cut_back_emits_def_and_focus_guard() {
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : (And (Eq BV8 (bv BV8 N1) (bv BV8 N1)) (Eq BV8 (bv BV8 N2) (bv BV8 N2)))"), Reply::Ok(vec![]));
    // Local cut solved before rollback -> BACK @0 emits def, not _
    assert_eq!(m.step_str("STEP @0 : BV8 := ?1"), Reply::Ok(vec![GoalItem { ctx_delta: vec![], hole: 1, goal: SurfaceTerm::BvType(8) }]));
    assert_eq!(
        reply_to_string(&m.step_str("TRY ?1 := (bv BV8 N5)")),
        "OK [ [ ] ?0 : (And (Eq _ (bv BV8 N1) (bv BV8 N1)) (Eq _ (bv BV8 N2) (bv BV8 N2))) ; ]"
    );
    assert_eq!(
        reply_to_string(&m.step_str("BACK @0")),
        "BAN @0 : BV8 := (bv BV8 N5)"
    );

    // FOCUS sibling guard: untouched sibling allowed, bare-hole TRY forbidden
    assert_eq!(m.step_str("TRY ?0 := ?1"), Reply::Fail { err: ErrCode::Term, wit: vec![] });
    assert_eq!(
        reply_to_string(&m.step_str("TRY ?0 := (pair ?1 ?2)")),
        "OK [ [ ] ?1 : (Eq _ (bv BV8 N1) (bv BV8 N1)) ; [ ] ?2 : (Eq _ (bv BV8 N2) (bv BV8 N2)) ; ]"
    );
    assert_eq!(
        reply_to_string(&m.step_str("FOCUS ?2")),
        "OK [ [ ] ?2 : (Eq _ (bv BV8 N2) (bv BV8 N2)) ; ]"
    );
    assert_eq!(m.step_str("TRY ?2 := decide"), Reply::Ok(vec![GoalItem {
        ctx_delta: vec![],
        hole: 1,
        goal: SurfaceTerm::Eq(
            Box::new(SurfaceTerm::Wildcard),
            Box::new(SurfaceTerm::BvLit(8, num_bigint::BigUint::from(1u32))),
            Box::new(SurfaceTerm::BvLit(8, num_bigint::BigUint::from(1u32))),
        ),
    }]));
    assert_eq!(m.step_str("TRY ?1 := decide"), Reply::Ok(vec![]));
    assert_eq!(m.step_str("QED"), Reply::Ok(vec![]));
}

#[test]
fn test_mask_active_back_gating_and_width_bounded_bv_hex() {
    let mut m = SearchMachine::default();
    assert_eq!(
        m.step_str("LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N1)))"),
        Reply::Ok(vec![])
    );
    assert_eq!(
        m.step_str("GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))"),
        Reply::Ok(vec![])
    );

    // 1. Empty Zone 3: BACK must be masked OFF at position 0.
    let m0 = compute_logit_mask(&m, &[]);
    assert!(!m0[Token::Back as usize], "BACK must be disabled when Zone 3 is empty");

    // 2. Non-committing turns (EVAL / FAIL) in Zone 3: BACK must STILL be disabled!
    assert!(reply_to_string(&m.step_str("EVAL (L0 (bv BV8 N0))")).starts_with("RES "));
    assert_eq!(m.step_str("TRY ?0 := decide"), Reply::Fail { err: ErrCode::Type, wit: vec![] });
    let m_after_eval = compute_logit_mask(&m, &[]);
    assert!(
        !m_after_eval[Token::Back as usize],
        "BACK must stay disabled when Zone 3 only contains EVAL/FAIL turns"
    );

    // 3. After STEP @0, BACK is enabled and ONLY @0 / ?0 are allowed after BACK.
    assert_eq!(m.step_str("STEP @0 : (Code BV8 BV8) := (c_var N0)"), Reply::Ok(vec![]));
    let m_after_step = compute_logit_mask(&m, &[]);
    assert!(m_after_step[Token::Back as usize], "BACK must be enabled after STEP @0");
    let m_back_arg = compute_logit_mask(&m, &[Token::Back]);
    assert!(m_back_arg[Token::Slot0 as usize]);
    assert!(m_back_arg[Token::Hole0 as usize]);
    for id in 1..16 {
        assert!(!m_back_arg[Token::Slot0 as usize + id], "@{} should not be legal", id);
        assert!(!m_back_arg[Token::Hole0 as usize + id], "?{} should not be legal", id);
    }
    assert!(!m_back_arg[Token::SlotPlus as usize]);
    assert!(!m_back_arg[Token::HolePlus as usize]);

    // 4. Root BACK @0 empties Zone 3 -> BACK disabled again.
    assert!(reply_to_string(&m.step_str("BACK @0")).starts_with("BAN @0"));
    assert!(!compute_logit_mask(&m, &[])[Token::Back as usize]);

    // 5. Width-bounded BV hex literals: BV8 <= 2, BV16 <= 4, BV32 <= 8, BV64 <= 16, nonstd <14> (20b) <= 5.
    let cases: &[(&str, &str)] = &[
        ("STEP @0 : (Code BV8 BV8) := (c_const (bv BV8 <2", "2"),
        ("STEP @0 : (Code BV16 BV16) := (c_const (bv BV16 <FFF", "F"),
        ("STEP @0 : (Code BV32 BV32) := (c_const (bv BV32 <8000000", "0"),
        ("STEP @0 : (Code BV64 BV64) := (c_const (bv BV64 <123456789ABCDEF", "0"),
        ("EVAL (bv <14> <1234", "5"),
    ];
    for &(before_cap, last_digit) in cases {
        let mut toks = tokenize(&format!("{}>", before_cap)).unwrap();
        toks.pop(); // drop trailing `>` to inspect open angle right before cap
        let m_under = compute_logit_mask(&m, &toks);
        assert!(
            (0..16).all(|d| m_under[Token::Hex0 as usize + d]),
            "hex digits should be allowed before cap for {}",
            before_cap
        );
        // Append the final allowed digit -> now at cap: ALL hex digits must be blocked, `>` MUST be allowed!
        let mut toks_at_cap = tokenize(&format!("{}{}>", before_cap, last_digit)).unwrap();
        toks_at_cap.pop();
        let m_cap = compute_logit_mask(&m, &toks_at_cap);
        for d in 0..16 {
            assert!(
                !m_cap[Token::Hex0 as usize + d],
                "hex digit {:X} must be blocked at width cap for {}{}",
                d,
                before_cap,
                last_digit
            );
        }
        assert!(m_cap[Token::RAngle as usize], "`>` must be legal at width cap");
    }

    // 6. Unbounded Nat / Int hex literals still allow > 16 hex digits.
    let mut nat_toks = tokenize("EVAL <123456789ABCDEF01>").unwrap();
    nat_toks.pop();
    assert!(compute_logit_mask(&m, &nat_toks)[Token::Hex0 as usize]);
    let mut int_toks = tokenize("EVAL (int <-123456789ABCDEF01>)").unwrap();
    int_toks.truncate(int_toks.len() - 2); // drop `>` and `)`
    assert!(compute_logit_mask(&m, &int_toks)[Token::Hex0 as usize]);
}

#[test]
fn test_mask_exact_ban_prefix_trie_blocks_duplicate_slot_step() {
    let mut m = SearchMachine::new(MachineConfig::default());
    assert_eq!(
        reply_to_string(&m.step_str("LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N1)))")),
        "OK"
    );
    assert_eq!(
        reply_to_string(&m.step_str("GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))")),
        "OK"
    );
    // Propose wrong `(c_var N0)`, fail O_SMT, BACK @0 -> BAN @0 : (Code BV32 BV32) := (c_var N0) FAIL E_CONF ...
    assert_eq!(reply_to_string(&m.step_str("STEP @0 : (Code BV32 BV32) := (c_var N0)")), "OK");
    assert!(reply_to_string(&m.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("CALL ?1 := O_SMT")).starts_with("FAIL E_CONF"));
    let ban_rep = reply_to_string(&m.step_str("BACK @0"));
    assert!(ban_rep.starts_with("BAN @0 : (Code BV32 BV32) := (c_var N0)"));

    // At `STEP @0 : (Code BV32 BV32) := (`, `c_var` uniquely forces `(c_var N0)` (since code_let_depth == 0),
    // so `c_var` MUST be blocked while `c_op` and `c_const` remain legal!
    let pref_lparen = tokenize("STEP @0 : (Code BV32 BV32) := (").unwrap();
    let m_lp = compute_logit_mask(&m, &pref_lparen);
    assert!(!m_lp[Token::CVar as usize], "c_var must be blocked when (c_var N0) is banned");
    assert!(m_lp[Token::COp as usize], "c_op must remain legal");
    assert!(m_lp[Token::CConst as usize], "c_const must remain legal");

    // And the correct candidate `(c_op add (c_var N0) (c_const (bv BV32 N1)))` must be 100% mask-legal!
    let good_cmd = "STEP @0 : (Code BV32 BV32) := (c_op add (c_var N0) (c_const (bv BV32 N1)))";
    let good_toks = tokenize(good_cmd).unwrap();
    for pos in 0..good_toks.len() {
        assert!(compute_logit_mask(&m, &good_toks[..pos])[good_toks[pos] as usize]);
    }
    assert!(compute_logit_mask(&m, &good_toks)[Token::Newline as usize]);
    assert_eq!(reply_to_string(&m.step_tokens(&good_toks)), "OK");
    assert!(reply_to_string(&m.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("CALL ?1 := O_SMT")).starts_with("OK"));
    assert_eq!(reply_to_string(&m.step_str("TRY ?2 := decide")), "OK");
    assert_eq!(reply_to_string(&m.step_str("QED")), "OK");
    assert!(m.succeeded);
}

#[test]
fn test_mask_ban_blocking_toggle_allows_duplicate_when_disabled() {
    let mut m = SearchMachine::new(MachineConfig {
        ban_blocking: false,
        ..Default::default()
    });
    assert_eq!(
        reply_to_string(&m.step_str("LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N1)))")),
        "OK"
    );
    assert_eq!(
        reply_to_string(&m.step_str("GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))")),
        "OK"
    );
    assert_eq!(reply_to_string(&m.step_str("STEP @0 : (Code BV32 BV32) := (c_var N0)")), "OK");
    assert!(reply_to_string(&m.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("CALL ?1 := O_SMT")).starts_with("FAIL E_CONF"));
    let ban_rep = reply_to_string(&m.step_str("BACK @0"));
    assert!(ban_rep.starts_with("BAN @0 : (Code BV32 BV32) := (c_var N0)"));

    // With ban_blocking=false, the exact previously banned command stays legal in the mask.
    let banned_cmd = tokenize("STEP @0 : (Code BV32 BV32) := (c_var N0)").unwrap();
    for pos in 0..banned_cmd.len() {
        assert!(
            compute_logit_mask(&m, &banned_cmd[..pos])[banned_cmd[pos] as usize],
            "ban_blocking=false must keep token {:?} at pos {} legal",
            banned_cmd[pos],
            pos
        );
    }
    assert!(compute_logit_mask(&m, &banned_cmd)[Token::Newline as usize]);
}
