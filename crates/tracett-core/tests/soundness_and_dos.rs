//! Milestone 2 Tier-3: Negative Soundness, Isolation, & Anti-DoS Gate (Spec Section 7).

use num_bigint::BigUint;
use tracett_core::ast::*;
use tracett_core::machine::{MachineConfig, SearchMachine};
use tracett_core::parser::{parse_cmd_str, parse_reply_tokens};
use tracett_core::printer::{cap_term, reply_to_string, term_tokens};
use tracett_core::vocab::tokenize;

#[test]
fn test_ex_fst_snd_forbidden() {
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : (-> (ex BV8 (Eq _ ^0 (bv BV8 N0))) BV8)"), Reply::Ok(vec![]));
    assert!(matches!(m.step_str("INTRO"), Reply::Ok(_)));
    assert_eq!(m.step_str("TRY ?1 := (fst $0)"), Reply::Fail { err: ErrCode::Type, wit: vec![] });
    assert_eq!(m.step_str("TRY ?1 := (snd $0)"), Reply::Fail { err: ErrCode::Type, wit: vec![] });
}

#[test]
fn test_eq_k_reduction_neutral_under_false_hypothesis() {
    // Under h : Eq Nat N0 N1 (bound via `pi` so ^0 refers to h), subst must NOT reduce or panic because N0 != N1!
    let mut m = SearchMachine::default();
    assert_eq!(
        m.step_str("GOAL ?0 : (pi (Eq Nat N0 N1) (Eq Nat (subst (lam Nat Nat) ^0 N5) N5))"),
        Reply::Ok(vec![])
    );
    assert!(matches!(m.step_str("INTRO"), Reply::Ok(_)));
    // N0 != N1 definitionally, so K-reduction must stay neutral and `refl` fails E_UNIF!
    assert_eq!(m.step_str("TRY ?1 := refl"), Reply::Fail { err: ErrCode::Unif, wit: vec![] });

    // Whereas on N0 = N0, K-reduction reduces `(subst (lam Nat Nat) @0 N5)` -> `N5`!
    let mut m3 = SearchMachine::default();
    assert_eq!(m3.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));
    assert_eq!(m3.step_str("STEP @0 : (Eq Nat N0 N0) := refl"), Reply::Ok(vec![]));
    assert_eq!(
        reply_to_string(&m3.step_str("EVAL (subst (lam Nat Nat) @0 N5)")),
        "RES N5"
    );
}

#[test]
fn test_dos_repeated_squaring_8192_bit_cap() {
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));
    // Repeated squaring via core let: 2^1 -> 2^2 -> 2^4 -> ... -> 2^16384 (> 8192 bits!)
    let mut expr = "(mul ^0 ^0)".to_string();
    for _ in 0..14 {
        expr = format!("(let Nat {} {})", "(mul ^0 ^0)", expr);
    }
    let full = format!("EVAL (let Nat N2 {})", expr);
    assert_eq!(m.step_str(&full), Reply::Fail { err: ErrCode::Fuel, wit: vec![] });
}

#[test]
fn test_dos_eval_fuel_cap_and_res_2048_token_cap() {
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));

    // Tight explicit fuel=1 fails E_FUEL on a multi-step evaluation
    assert_eq!(
        m.step_str("EVAL (add (add (add N1 N2) N3) N4) N1"),
        Reply::Fail { err: ErrCode::Fuel, wit: vec![] }
    );

    // Oversized RES > 2,048 tokens: build a huge nested pair via `let` doubling (2^10 = 1024 leaves -> > 3000 tokens!)
    // Use `sig` nested 10 times is > 64 arity for Code, but pure object-layer `pair` in `EVAL` is unrestricted by Code arity!
    let mut body = "^0".to_string();
    let mut ty = "Bool".to_string();
    for _ in 0..10 {
        let next_ty = format!("(sig {} {})", ty, ty);
        body = format!("(let {} (pair ^0 ^0) {})", next_ty, body);
        ty = next_ty;
    }
    // Easier: let-chain of `pair ^0 ^0` with explicit type? Even simpler: 10 nested `let`s on Bool->Bool?
    // Wait: `pair` is checking-only so it needs the expected `sig` type in `let`.
    // Build bottom-up: `let T1 (pair true true) (let T2 (pair ^0 ^0) ...)`
    let mut tys = vec!["Bool".to_string()];
    for _ in 0..10 {
        let prev = tys.last().unwrap();
        tys.push(format!("(sig {} {})", prev, prev));
    }
    let mut term = "^0".to_string();
    for k in (1..=10).rev() {
        term = format!("(let {} (pair ^0 ^0) {})", tys[k], term);
    }
    let eval_cmd = format!("EVAL (let Bool true {})", term);
    let rep = m.step_str(&eval_cmd);
    assert_eq!(rep, Reply::Fail { err: ErrCode::Fuel, wit: vec![] });
}

#[test]
fn test_dos_structural_caps_bv_arity_hex_smt_nodes() {
    // 1. BV > 4096 rejected E_UNSUP
    assert_eq!(parse_cmd_str("GOAL ?0 : (BV <1001>)").unwrap_err().err, ErrCode::Unsup);

    // 2. BV concat exceeding 4096 rejected E_UNSUP
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));
    assert_eq!(
        m.step_str("EVAL (concat (bv <1000> N0) (bv N1 N0))"),
        Reply::Fail { err: ErrCode::Unsup, wit: vec![] }
    );

    // 3. Flattened FType arity > 64 rejected E_UNSUP inside Code
    // Build a 65-leaf sig type: sig64 + Bool
    let mut s = "Bool".to_string();
    for _ in 0..6 {
        s = format!("(sig {} {})", s, s); // 2^6 = 64 leaves
    }
    let s65 = format!("(sig {} Bool)", s);
    let mut m2 = SearchMachine::default();
    assert_eq!(
        m2.step_str(&format!("GOAL ?0 : (Code {} Bool)", s65)),
        Reply::Fail { err: ErrCode::Unsup, wit: vec![] }
    );
    // 64 leaves IS allowed!
    let mut m2b = SearchMachine::default();
    assert_eq!(
        m2b.step_str(&format!("GOAL ?0 : (Code {} Bool)", s)),
        Reply::Ok(vec![])
    );

    // 4. Hex literal > 1024 hex digits rejected E_UNSUP
    let huge_hex = format!("GOAL ?0 : (Eq Nat <{}> N0)", "F".repeat(1025));
    assert_eq!(parse_cmd_str(&huge_hex).unwrap_err().err, ErrCode::Unsup);

    // 5. O_SMT > 50,000 AST nodes -> FAIL E_FUEL (binary tree of depth 16 = 65536 nodes via non-let unrolling or nested add)
    // Build via transparent LEARN doubling: L0(x) = x + x, L1(x) = L0(L0(x)), ..., L16(x) = L15(L15(x))!
    // Wait: L0..L15 is 16 lemmas; L15(x) expands to 2^16 = 65536 nodes in SMT (since L* are unfolded without SMT let)!
    let mut m3 = SearchMachine::default();
    assert_eq!(
        m3.step_str("LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 ^0))"),
        Reply::Ok(vec![])
    );
    for i in 1..=15 {
        let cmd = format!(
            "LEARN L{} : (-> BV8 BV8) := (lam BV8 (add (L{} ^0) (L{} ^0)))",
            i,
            i - 1,
            i - 1
        );
        assert_eq!(m3.step_str(&cmd), Reply::Ok(vec![]));
    }
    assert_eq!(m3.step_str("GOAL ?0 : (pi BV8 (Eq BV8 (L15 ^0) (bv BV8 N0)))"), Reply::Ok(vec![]));
    assert_eq!(m3.step_str("CALL ?0 := O_SMT"), Reply::Fail { err: ErrCode::Fuel, wit: vec![] });
}

#[test]
fn test_smt_rejects_prop_eq_and_pi_prop() {
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));

    // Eq on Prop rejected E_UNSUP
    assert_eq!(
        m.step_str("CALL _ := O_SMT (Eq Prop Top Top)"),
        Reply::Fail { err: ErrCode::Unsup, wit: vec![] }
    );
    // pi Prop ... rejected E_UNSUP
    assert_eq!(
        m.step_str("CALL _ := O_SMT (pi Prop (-> ^0 ^0))"),
        Reply::Fail { err: ErrCode::Unsup, wit: vec![] }
    );
    // Eq on Code rejected E_UNSUP
    assert_eq!(
        m.step_str("CALL _ := O_SMT (pi (Code BV8 BV8) (Eq (Code BV8 BV8) ^0 ^0))"),
        Reply::Fail { err: ErrCode::Unsup, wit: vec![] }
    );
}

#[test]
fn test_smt_unencoded_ctx_never_e_conf_and_benign_ctx_allows_e_conf() {
    // 1. Contradictory unencoded Prop hypothesis `$0 : (Eq Prop Top Bot)` -> O_SMT `sat` MUST return E_TEST (with WIT), NEVER E_CONF!
    let mut m = SearchMachine::default();
    assert_eq!(
        m.step_str("GOAL ?0 : (-> (Eq Prop Top Bot) (pi BV8 (Eq _ ^0 (bv BV8 N0))))"),
        Reply::Ok(vec![])
    );
    assert!(matches!(m.step_str("INTRO"), Reply::Ok(_)));
    match m.step_str("CALL ?1 := O_SMT") {
        Reply::Fail { err: ErrCode::Test, wit } => {
            assert_eq!(wit.len(), 1);
            assert_eq!(wit[0].var, WitVar::Loc(0));
        }
        other => panic!("expected FAIL E_TEST with WIT under unencoded ctx, got {:?}", other),
    }

    // 2. Unencoded ctx with empty WIT (no variables) -> FAIL E_UNSUP, NEVER E_CONF!
    let mut m2 = SearchMachine::default();
    assert_eq!(
        m2.step_str("GOAL ?0 : (-> (Eq Prop Top Bot) Bot)"),
        Reply::Ok(vec![])
    );
    assert!(matches!(m2.step_str("INTRO"), Reply::Ok(_)));
    assert_eq!(m2.step_str("CALL ?1 := O_SMT"), Reply::Fail { err: ErrCode::Unsup, wit: vec![] });

    // 3. Benign unreferenced context variable `$0 : Top` and `$1 : (sig Bool BV8)` do NOT block E_CONF!
    let mut m3 = SearchMachine::default();
    assert_eq!(
        m3.step_str("GOAL ?0 : (-> Top (-> (sig Bool BV8) (pi BV8 (Eq _ ^0 (bv BV8 N0)))))"),
        Reply::Ok(vec![])
    );
    assert!(matches!(m3.step_str("INTRO"), Reply::Ok(_)));
    assert!(matches!(m3.step_str("INTRO"), Reply::Ok(_)));
    match m3.step_str("CALL ?2 := O_SMT") {
        Reply::Fail { err: ErrCode::Conf, wit } => {
            assert_eq!(wit.len(), 1);
            assert_eq!(wit[0].var, WitVar::Loc(0));
        }
        other => panic!("benign unreferenced ctx should still allow E_CONF, got {:?}", other),
    }

    // 4. CALL Lk := O_SMT uses EMPTY context (cannot use $0 : Bot from active hole!)
    let mut m4 = SearchMachine::default();
    assert_eq!(m4.step_str("GOAL ?0 : (-> Bot Bot)"), Reply::Ok(vec![]));
    assert!(matches!(m4.step_str("INTRO"), Reply::Ok(_)));
    // Trying to prove Bot as closed lemma L0 while $0 : Bot is in active context MUST fail E_CONF (not OK!)
    assert_eq!(
        m4.step_str("CALL L0 := O_SMT Bot"),
        Reply::Fail { err: ErrCode::Conf, wit: vec![] }
    );
    // And referencing $0 in CALL L0 := O_SMT fails E_TERM (not closed)
    assert_eq!(
        m4.step_str("CALL L0 := O_SMT (Eq _ $0 $0)"),
        Reply::Fail { err: ErrCode::Term, wit: vec![] }
    );
}

#[test]
fn test_wit_scoping_no_mismatched_leak_and_curried_case_b() {
    // 1. Mismatched-domain WIT must NOT leak onto BACK @0!
    // @0 has type BV8 (not a Code or function over BV16), subgoal ?1 fails O_FUZZ with ^0 : BV16.
    let mut m = SearchMachine::default();
    assert_eq!(
        m.step_str("GOAL ?0 : (And (pi BV16 (Eq _ ^0 (bv BV16 N0))) Top)"),
        Reply::Ok(vec![])
    );
    assert_eq!(m.step_str("STEP @0 : BV8 := (bv BV8 N1)"), Reply::Ok(vec![]));
    assert!(matches!(m.step_str("TRY ?0 := (pair ?1 ?2)"), Reply::Ok(_)));
    assert!(matches!(m.step_str("CALL _ := O_FUZZ ?1"), Reply::Fail { err: ErrCode::Test, .. }));
    // BACK @0 should attach FAIL E_TEST, but NO WIT (since ^0 : BV16 is not owned by ?0 and doesn't match @0 : BV8!)
    assert_eq!(
        m.step_str("BACK @0"),
        Reply::Ban {
            body: BanBody::Slot {
                slot: 0,
                ty: SurfaceTerm::BvType(8),
                rhs: SurfaceTerm::BvLit(8, BigUint::from(1u32)),
            },
            err: Some(ErrCode::Test),
            wit: vec![],
        }
    );

    // 2. Curried function Case (b) blame: @0 : (-> BV8 (-> BV8 BV8)), fails on (pi BV8 (pi BV8 (Eq _ (@0 ^1 ^0) ...)))
    let mut m2 = SearchMachine::default();
    assert_eq!(
        m2.step_str("GOAL ?0 : (pi BV8 (pi BV8 (Eq BV8 (add ^1 ^0) (bxor ^1 ^0))))"),
        Reply::Ok(vec![])
    );
    assert_eq!(
        m2.step_str("STEP @0 : (-> BV8 (-> BV8 BV8)) := (lam BV8 (lam BV8 (bxor ^1 ^0)))"),
        Reply::Ok(vec![])
    );
    assert!(matches!(
        m2.step_str("CALL _ := O_FUZZ (pi BV8 (pi BV8 (Eq BV8 (@0 ^1 ^0) (add ^1 ^0))))"),
        Reply::Fail { err: ErrCode::Test, .. }
    ));
    match m2.step_str("BACK @0") {
        Reply::Ban { err: Some(ErrCode::Test), wit, .. } => {
            assert_eq!(wit.len(), 2, "expected both ^1 and ^0 attached via Case (b) curried blame");
            assert_eq!(wit[0].var, WitVar::Loc(1));
            assert_eq!(wit[1].var, WitVar::Loc(0));
        }
        other => panic!("expected BAN with curried Case (b) WIT, got {:?}", other),
    }
}

#[test]
fn test_protocol_guards_focus_learn_and_non_mutating_cap() {
    // 1. Non-closed LEARN rejected E_TERM
    let mut m = SearchMachine::default();
    assert_eq!(m.step_str("GOAL ?0 : (-> BV8 Top)"), Reply::Ok(vec![]));
    assert!(matches!(m.step_str("INTRO"), Reply::Ok(_)));
    assert_eq!(
        m.step_str("LEARN L0 : BV8 := $0"),
        Reply::Fail { err: ErrCode::Term, wit: vec![] }
    );
    assert_eq!(m.step_str("STEP @0 : BV8 := (bv BV8 N1)"), Reply::Ok(vec![]));
    assert_eq!(
        m.step_str("LEARN L0 : BV8 := @0"),
        Reply::Fail { err: ErrCode::Term, wit: vec![] }
    );

    // 2. Uncle-jumping FOCUS and cut-escaping FOCUS rejected E_TERM
    let mut m2 = SearchMachine::default();
    assert_eq!(m2.step_str("GOAL ?0 : (And (And Top Top) Top)"), Reply::Ok(vec![]));
    assert!(matches!(m2.step_str("TRY ?0 := (pair ?1 ?2)"), Reply::Ok(_)));
    // Refine ?1 -> (?3, ?4); now focus is ?3. Trying to FOCUS ?2 (uncle!) must fail E_TERM!
    assert!(matches!(m2.step_str("TRY ?1 := (pair ?3 ?4)"), Reply::Ok(_)));
    assert_eq!(m2.step_str("FOCUS ?2"), Reply::Fail { err: ErrCode::Term, wit: vec![] });
    // Self-focus must fail E_TERM
    assert_eq!(m2.step_str("FOCUS ?3"), Reply::Fail { err: ErrCode::Term, wit: vec![] });
    // Local cut on ?3: cannot FOCUS ?4 while inside cut ?5!
    assert!(matches!(m2.step_str("STEP @0 : Top := ?5"), Reply::Ok(_)));
    assert_eq!(m2.step_str("FOCUS ?4"), Reply::Fail { err: ErrCode::Term, wit: vec![] });
    // Back out of cut, touch ?3 with STEP, then FOCUS ?4 must fail (touched!)
    assert!(matches!(m2.step_str("BACK ?5"), Reply::Ban { .. }));
    assert_eq!(m2.step_str("STEP @0 : Top := unit"), Reply::Ok(vec![]));
    assert_eq!(m2.step_str("FOCUS ?4"), Reply::Fail { err: ErrCode::Term, wit: vec![] });

    // 3. Consecutive non-mutating turn cap (8) terminates episode
    let mut m3 = SearchMachine::new(MachineConfig { non_mutating_cap: 8, ..Default::default() });
    assert_eq!(m3.step_str("GOAL ?0 : Top"), Reply::Ok(vec![]));
    for i in 0..8 {
        assert!(!m3.terminated, "terminated early at step {}", i);
        assert_eq!(reply_to_string(&m3.step_str("EVAL N1")), "RES N1");
    }
    assert!(m3.terminated, "should terminate after 8 consecutive non-mutating turns");
    assert!(!m3.succeeded);
}

#[test]
fn test_cap_1024_hex_leaf_and_deep_code_expr() {
    // 1024-hex-digit literal inside (c_const (bv <1000> <...>)) pruned cleanly to <= 64 tokens
    let max_hex = "F".repeat(1024);
    let huge = BigUint::parse_bytes(max_hex.as_bytes(), 16).unwrap();
    let code = SurfaceTerm::Code(SurfaceCode::Op(CodeOpTail::Op(
        CodeOp::Add,
        vec![
            SurfaceCode::Var(BigUint::from(0u32)),
            SurfaceCode::Const(ScalarLit::Bv(4096, huge)),
        ],
    )));
    let capped = cap_term(&code, BAN_TOKEN_BUDGET);
    let toks = term_tokens(&capped);
    assert!(toks.len() <= BAN_TOKEN_BUDGET);
    let ban = Reply::Ban {
        body: BanBody::Slot {
            slot: 0,
            ty: SurfaceTerm::App(
                Box::new(SurfaceTerm::Std(StdSym::Code)),
                vec![SurfaceTerm::BvType(4096), SurfaceTerm::BvType(4096)],
            ),
            rhs: capped,
        },
        err: None,
        wit: vec![],
    };
    let s = reply_to_string(&ban);
    assert_eq!(parse_reply_tokens(&tokenize(&s).unwrap()).unwrap(), ban);
}
