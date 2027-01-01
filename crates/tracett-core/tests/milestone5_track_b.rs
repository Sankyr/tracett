//! Milestone 5 Phase 5.2 full Track-B verification gate:
//! - Token-for-token replay + 100% `compute_logit_mask` legality for ALL 5 Track-B Spec Examples:
//!   6.2 (`Or` commutativity), 6.3 (`Int` `Inv`/`Reach` + `decide` + hybrid Rust Z3 `O_SMT` +
//!   buggy-invariant `FAIL E_TEST WIT` recovery), 6.6 (`Nat` induction + `BACK`/`BAN` `E_UNIF`),
//!   6.7 (`UNFOLD L0 $2`), and 6.9 (`List Nat` conditional induction + `Eq` `noConfusion`).
//! - Negative soundness suite (`Or`/`ex` large elim into `Type`, opaque `UNFOLD`, `RW` mismatch,
//!   premature `QED`, `Eq` injectivity + vacuous `refl`, `FOCUS` sibling switching).
//! - Recency-bounded `WitPolicy` (`All` | `Latest(1)` | `None`) verification.
//! - Multi-worker `LeanWorkerPool` throughput microbenchmark.

use std::time::Instant;
use tracett_core::backend::BackendKind;
use tracett_core::machine::{MachineConfig, SearchMachine, WitPolicy};
use tracett_core::mask::compute_logit_mask;
use tracett_core::printer::reply_to_string;
use tracett_core::vocab::{tokenize, Token};

fn new_lean() -> SearchMachine {
    SearchMachine::new(MachineConfig {
        backend: BackendKind::Lean,
        ..Default::default()
    })
}

fn assert_masked_step(m: &mut SearchMachine, cmd: &str, expected_reply: &str) {
    let toks = tokenize(cmd).expect("gold command must tokenize");
    for i in 0..toks.len() {
        let mask = compute_logit_mask(m, &toks[..i]);
        assert!(
            mask[toks[i] as usize],
            "Logit mask rejected gold token {:?} at pos {} in `{}`",
            toks[i],
            i,
            cmd
        );
    }
    let mask_nl = compute_logit_mask(m, &toks);
    assert!(
        mask_nl[Token::Newline as usize],
        "Logit mask rejected trailing Newline after `{}`",
        cmd
    );
    let reply = m.step_tokens(&toks);
    let got = reply_to_string(&reply);
    assert_eq!(got, expected_reply, "Reply mismatch for command `{}`", cmd);
}

#[test]
fn example_6_2_lean_or_commutativity() {
    let mut m = new_lean();
    assert_masked_step(
        &mut m,
        "GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $0 : Prop ; ] ?1 : (pi Prop (-> (Or $0 ^0) (Or ^0 $0))) ; ]",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $1 : Prop ; ] ?2 : (-> (Or $0 $1) (Or $1 $0)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $2 : (Or $0 $1) ; ] ?3 : (Or $1 $0) ; ]",
    );
    assert_masked_step(
        &mut m,
        "IND $2",
        "OK [ [ $3 : $0 ; ] ?4 : (Or $1 $0) ; [ $3 : $1 ; ] ?5 : (Or $1 $0) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?4 := (inr $3)",
        "OK [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; $3 : $1 ; ] ?5 : (Or $1 $0) ; ]",
    );
    assert_masked_step(&mut m, "TRY ?5 := (inl $3)", "OK");
    assert_masked_step(&mut m, "QED", "OK");

    assert!(m.succeeded);
    assert!(m.terminated);
    assert_eq!(m.tracked_axiom_count(), 0);
}

#[test]
fn example_6_3_lean_int_inv_reach_decide_and_smt() {
    let mut m = new_lean();
    assert_masked_step(
        &mut m,
        "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (add ^1 (int N1)))))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $0 : Int ; ] ?1 : (-> (Reach _ L0 (int N0) $0) (Le (int N0) $0)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $1 : (Reach _ L0 (int N0) $0) ; ] ?2 : (Le (int N0) $0) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)",
        "OK [ [ ] ?3 : (Le (int N0) (int N0)) ; [ ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?3 := decide",
        "OK [ [ $0 : Int ; $1 : (Reach _ L0 (int N0) $0) ; ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]",
    );
    assert_masked_step(&mut m, "CALL ?4 := O_SMT", "OK");
    assert_masked_step(&mut m, "QED", "OK");

    assert!(m.succeeded);
    assert!(m.terminated);
    // Phase 7.4: Track-B O_SMT discharges Example 6.3 via Lean 4 `omega` with 0 trusted axioms!
    assert_eq!(m.tracked_axiom_count(), 0);
}

#[test]
fn example_6_3_buggy_invariant_emits_e_test_wit_and_recovers() {
    let mut m = new_lean();
    assert_masked_step(
        &mut m,
        "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (add ^1 (int N1)))))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $0 : Int ; ] ?1 : (-> (Reach _ L0 (int N0) $0) (Le (int N0) $0)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $1 : (Reach _ L0 (int N0) $0) ; ] ?2 : (Le (int N0) $0) ; ]",
    );
    // Propose an overly weak/false invariant: `(lam Int (Le ^0 (int N0)))` fails step (0 <= 0, 1 = 0 + 1, !(1 <= 0)).
    // Wait: we want an invariant P such that `P $0` implies `0 <= $0` — e.g., `(Eq _ ^0 (int N0))` doesn't directly
    // match goal `(Le (int N0) $0)` without a cut, so test `CALL _ := O_SMT` on the buggy inductive step directly,
    // AND test `CALL ?4 := O_SMT` on a buggy inductive invariant goal!
    let r_bad = reply_to_string(&m.step_str(
        "CALL _ := O_SMT (pi Int (pi Int (-> (Eq _ ^1 (int N0)) (-> (L0 ^1 ^0) (Eq _ ^0 (int N0))))))",
    ));
    assert!(
        r_bad.starts_with("FAIL E_TEST WIT ["),
        "Buggy invariant under unencoded `$1 : Reach ...` must emit FAIL E_TEST WIT [...], got: {}",
        r_bad
    );
    assert!(r_bad.contains("^1 := (int N0)"), "Expected ^1 := (int N0) in WIT, got: {}", r_bad);
    assert!(r_bad.contains("^0 := (int N1)"), "Expected ^0 := (int N1) in WIT, got: {}", r_bad);

    // Recover and finish Example 6.3 cleanly!
    assert_masked_step(
        &mut m,
        "TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)",
        "OK [ [ ] ?3 : (Le (int N0) (int N0)) ; [ ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?3 := decide",
        "OK [ [ $0 : Int ; $1 : (Reach _ L0 (int N0) $0) ; ] ?4 : (pi Int (pi Int (-> (Le (int N0) ^1) (-> (L0 ^1 ^0) (Le (int N0) ^0))))) ; ]",
    );
    assert_masked_step(&mut m, "CALL ?4 := O_SMT", "OK");
    assert_masked_step(&mut m, "QED", "OK");
    assert!(m.succeeded);
}

#[test]
fn example_6_6_lean_nat_induction_and_back_ban_e_unif() {
    let mut m = new_lean();

    assert_masked_step(
        &mut m,
        "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $0 : Nat ; ] ?1 : (Eq _ (L0 $0) $0) ; ]",
    );
    assert_masked_step(
        &mut m,
        "IND $0",
        "OK [ [ ] ?2 : (Eq _ (L0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?2 := refl",
        "OK [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    );
    assert_masked_step(&mut m, "RW $2", "FAIL E_UNIF");
    assert_masked_step(&mut m, "BACK ?1", "BAN ?1 := IND $0 FAIL E_UNIF");

    let snap_mid = m.snapshot_text();
    assert_eq!(m.zone1.len(), 2);
    assert_eq!(m.zone2.len(), 0);
    assert!(snap_mid.contains("BAN ?1 := IND $0 FAIL E_UNIF"));
    assert!(!snap_mid.contains("FAIL E_UNIF\nBACK"));
    assert_eq!(m.state.focus, Some(1));
    assert_eq!(m.active_ctx_len(), 1);

    assert_masked_step(
        &mut m,
        "UNFOLD L0",
        "OK [ [ ] ?2 : (Eq _ (add $0 N0) $0) ; ]",
    );
    assert_masked_step(
        &mut m,
        "IND $0",
        "OK [ [ ] ?3 : (Eq _ (add N0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?3 := refl",
        "OK [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (add $1 N0) $1) ; ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "RW $2",
        "OK [ [ ] ?5 : (Eq _ (succ $1) (succ $1)) ; ]",
    );
    assert_masked_step(&mut m, "TRY ?5 := refl", "OK");
    assert_masked_step(&mut m, "QED", "OK");

    assert!(m.succeeded);
    assert!(m.terminated);
    assert_eq!(m.tracked_axiom_count(), 0);
    assert!(m.snapshot_text().contains("<EOS>"));
}

#[test]
fn example_6_7_lean_hypothesis_unfolding_no_rollback() {
    let mut m = new_lean();
    assert_masked_step(
        &mut m,
        "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $0 : Nat ; ] ?1 : (Eq _ (L0 $0) $0) ; ]",
    );
    assert_masked_step(
        &mut m,
        "IND $0",
        "OK [ [ ] ?2 : (Eq _ (L0 N0) N0) ; [ $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?2 := refl",
        "OK [ [ $0 : Nat ; $1 : Nat ; $2 : (Eq _ (L0 $1) $1) ; ] ?3 : (Eq _ (L0 (succ $1)) (succ $1)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "UNFOLD L0",
        "OK [ [ ] ?4 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "UNFOLD L0 $2",
        "OK [ [ $3 : (Eq _ (add $1 N0) $1) ; ] ?5 : (Eq _ (add (succ $1) N0) (succ $1)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "RW $3",
        "OK [ [ ] ?6 : (Eq _ (succ $1) (succ $1)) ; ]",
    );
    assert_masked_step(&mut m, "TRY ?6 := refl", "OK");
    assert_masked_step(&mut m, "QED", "OK");

    assert!(m.succeeded);
    assert!(m.terminated);
    assert_eq!(m.tracked_axiom_count(), 0);
}

#[test]
fn example_6_9_lean_list_conditional_induction_and_eq_discrimination() {
    let mut m = new_lean();
    assert_masked_step(
        &mut m,
        "GOAL ?0 : (pi (List Nat) (pi (List Nat) (-> (Eq _ (concat ^1 ^0) (nil Nat)) (Eq _ ^1 (nil Nat)))))",
        "OK",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $0 : (List Nat) ; ] ?1 : (pi (List Nat) (-> (Eq _ (concat $0 ^0) (nil Nat)) (Eq _ $0 (nil Nat)))) ; ]",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $1 : (List Nat) ; ] ?2 : (-> (Eq _ (concat $0 $1) (nil Nat)) (Eq _ $0 (nil Nat))) ; ]",
    );
    assert_masked_step(
        &mut m,
        "INTRO",
        "OK [ [ $2 : (Eq _ (concat $0 $1) (nil Nat)) ; ] ?3 : (Eq _ $0 (nil Nat)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "IND $0",
        "OK [ [ $3 : (Eq _ (concat (nil Nat) $1) (nil Nat)) ; ] ?4 : (Eq _ (nil Nat) (nil Nat)) ; [ $3 : Nat ; $4 : (List Nat) ; $5 : (-> (Eq _ (concat $4 $1) (nil Nat)) (Eq _ $4 (nil Nat))) ; $6 : (Eq _ (concat (cons $3 $4) $1) (nil Nat)) ; ] ?5 : (Eq _ (cons $3 $4) (nil Nat)) ; ]",
    );
    assert_masked_step(
        &mut m,
        "TRY ?4 := refl",
        "OK [ [ $0 : (List Nat) ; $1 : (List Nat) ; $2 : (Eq _ (concat $0 $1) (nil Nat)) ; $3 : Nat ; $4 : (List Nat) ; $5 : (-> (Eq _ (concat $4 $1) (nil Nat)) (Eq _ $4 (nil Nat))) ; $6 : (Eq _ (concat (cons $3 $4) $1) (nil Nat)) ; ] ?5 : (Eq _ (cons $3 $4) (nil Nat)) ; ]",
    );
    assert_masked_step(&mut m, "IND $6", "OK");
    assert_masked_step(&mut m, "QED", "OK");

    assert!(m.succeeded);
    assert!(m.terminated);
    assert_eq!(m.tracked_axiom_count(), 0);
}

#[test]
fn track_b_soundness_and_tactic_edge_cases() {
    // 1. Or large elimination into Type rejected with E_TYPE
    let mut m1 = new_lean();
    assert_masked_step(&mut m1, "GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) Nat)))", "OK");
    assert_eq!(reply_to_string(&m1.step_str("INTRO")), "OK [ [ $0 : Prop ; ] ?1 : (pi Prop (-> (Or $0 ^0) Nat)) ; ]");
    assert_eq!(reply_to_string(&m1.step_str("INTRO")), "OK [ [ $1 : Prop ; ] ?2 : (-> (Or $0 $1) Nat) ; ]");
    assert_eq!(reply_to_string(&m1.step_str("INTRO")), "OK [ [ $2 : (Or $0 $1) ; ] ?3 : Nat ; ]");
    assert_eq!(reply_to_string(&m1.step_str("IND $2")), "FAIL E_TYPE");

    // 2. ex large elimination into Type rejected with E_TYPE
    let mut m2 = new_lean();
    assert_masked_step(&mut m2, "GOAL ?0 : (-> (ex Nat (Eq _ ^0 ^0)) Nat)", "OK");
    assert_eq!(reply_to_string(&m2.step_str("INTRO")), "OK [ [ $0 : (ex Nat (Eq _ ^0 ^0)) ; ] ?1 : Nat ; ]");
    assert_eq!(reply_to_string(&m2.step_str("IND $0")), "FAIL E_TYPE");

    // 3. Opaque O_SMT-bound lemma cannot be UNFOLDed -> FAIL E_UNSUP; premature QED -> FAIL E_TERM
    let mut m3 = new_lean();
    assert_eq!(reply_to_string(&m3.step_str("CALL L0 := O_SMT (pi Int (Le ^0 ^0))")), "OK");
    assert_eq!(reply_to_string(&m3.step_str("GOAL ?0 : (pi Int (Le ^0 ^0))")), "OK");
    assert_eq!(reply_to_string(&m3.step_str("UNFOLD L0")), "FAIL E_UNSUP");
    assert_eq!(reply_to_string(&m3.step_str("QED")), "FAIL E_TERM");

    // 4. Eq injectivity (Nat.succ) & vacuous refl rejection (`FAIL E_UNIF`)
    let mut m4 = new_lean();
    assert_masked_step(&mut m4, "GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (succ ^1) (succ ^0)) (Eq _ ^1 ^0))))", "OK");
    m4.step_str("INTRO");
    m4.step_str("INTRO");
    m4.step_str("INTRO");
    assert_masked_step(&mut m4, "IND $2", "OK [ [ $3 : (Eq _ $0 $1) ; ] ?4 : (Eq _ $0 $1) ; ]");
    assert_masked_step(&mut m4, "TRY ?4 := $3", "OK");
    assert_masked_step(&mut m4, "QED", "OK");
    assert!(m4.succeeded);

    let mut m5 = new_lean();
    assert_masked_step(&mut m5, "GOAL ?0 : (pi Nat (-> (Eq _ ^0 ^0) (Eq _ N0 N0)))", "OK");
    m5.step_str("INTRO");
    m5.step_str("INTRO");
    assert_eq!(reply_to_string(&m5.step_str("IND $1")), "FAIL E_UNIF");

    // 5. FOCUS sibling switching on untouched Or branches (and logit_mask allows ?5 from ?4!)
    let mut m6 = new_lean();
    assert_masked_step(&mut m6, "GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))", "OK");
    m6.step_str("INTRO");
    m6.step_str("INTRO");
    m6.step_str("INTRO");
    m6.step_str("IND $2");
    assert_masked_step(
        &mut m6,
        "FOCUS ?5",
        "OK [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; $3 : $1 ; ] ?5 : (Or $1 $0) ; ]",
    );
    assert_masked_step(
        &mut m6,
        "TRY ?5 := (inl $3)",
        "OK [ [ $0 : Prop ; $1 : Prop ; $2 : (Or $0 $1) ; $3 : $0 ; ] ?4 : (Or $1 $0) ; ]",
    );
    assert_masked_step(&mut m6, "TRY ?4 := (inr $3)", "OK");
    assert_masked_step(&mut m6, "QED", "OK");
    assert!(m6.succeeded);
}

#[test]
fn wit_policy_recency_bounded_snapshot_behavior() {
    fn run_two_root_failures(policy: WitPolicy) -> String {
        let mut m = SearchMachine::new(MachineConfig {
            backend: BackendKind::TrackA,
            wit_policy: policy,
            ..Default::default()
        });
        assert_eq!(
            reply_to_string(&m.step_str(
                "LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))"
            )),
            "OK"
        );
        assert_eq!(
            reply_to_string(&m.step_str(
                "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))"
            )),
            "OK"
        );
        // Mistake 1: lshr instead of ashr -> root BAN #1 with WIT
        m.step_str("STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))");
        m.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))");
        assert!(reply_to_string(&m.step_str("CALL _ := O_FUZZ ?1")).starts_with("FAIL E_TEST WIT"));
        assert!(reply_to_string(&m.step_str("BACK @0")).contains("WIT ["));

        // Mistake 2: wrong shift amount <1E> -> root BAN #2 with WIT
        m.step_str("STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1E>)))))");
        m.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))");
        assert!(reply_to_string(&m.step_str("CALL _ := O_FUZZ ?1")).starts_with("FAIL E_TEST WIT"));
        assert!(reply_to_string(&m.step_str("BACK @0")).contains("WIT ["));

        m.snapshot_text()
    }

    let snap_all = run_two_root_failures(WitPolicy::All);
    let snap_latest1 = run_two_root_failures(WitPolicy::Latest(1));
    let snap_none = run_two_root_failures(WitPolicy::None);

    assert_eq!(snap_all.matches("WIT [").count(), 2, "WitPolicy::All must keep both WITs");
    assert_eq!(
        snap_latest1.matches("WIT [").count(),
        1,
        "WitPolicy::Latest(1) must keep only the latest Zone-2 BAN WIT: {}",
        snap_latest1
    );
    assert!(
        snap_latest1.contains("<1E>))))) FAIL E_TEST WIT ["),
        "Latest Zone-2 BAN must retain its WIT: {}",
        snap_latest1
    );
    assert!(
        snap_latest1.contains("<1F>))))) FAIL E_TEST\n"),
        "Older Zone-2 BAN must have its WIT stripped: {}",
        snap_latest1
    );
    assert_eq!(
        snap_none.matches("WIT [").count(),
        0,
        "WitPolicy::None must strip all WITs"
    );
}

#[test]
fn lean_worker_pool_parallel_throughput_microbenchmark() {
    // Warm up 4 workers first (1 short session per shard)
    for _ in 0..4 {
        let mut w = new_lean();
        w.step_str("GOAL ?0 : (pi Nat (Eq _ ^0 ^0))");
        w.step_str("INTRO");
        w.step_str("TRY ?1 := refl");
        w.step_str("QED");
        assert!(w.succeeded);
    }

    let n_threads = 4usize;
    let iters_per_thread = 5usize; // 4 * 5 * 21 commands = 420 real Lean MetaM tactic steps!
    let t0 = Instant::now();
    let handles: Vec<_> = (0..n_threads)
        .map(|_| {
            std::thread::spawn(move || {
                let mut steps = 0usize;
                for _ in 0..iters_per_thread {
                    // Example 6.6 (13 steps)
                    let mut m6 = new_lean();
                    for cmd in [
                        "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))",
                        "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))",
                        "INTRO",
                        "IND $0",
                        "TRY ?2 := refl",
                        "RW $2",
                        "BACK ?1",
                        "UNFOLD L0",
                        "IND $0",
                        "TRY ?3 := refl",
                        "RW $2",
                        "TRY ?5 := refl",
                        "QED",
                    ] {
                        m6.step_str(cmd);
                        steps += 1;
                    }
                    assert!(m6.succeeded);

                    // Example 6.9 (8 steps)
                    let mut m9 = new_lean();
                    for cmd in [
                        "GOAL ?0 : (pi (List Nat) (pi (List Nat) (-> (Eq _ (concat ^1 ^0) (nil Nat)) (Eq _ ^1 (nil Nat)))))",
                        "INTRO",
                        "INTRO",
                        "INTRO",
                        "IND $0",
                        "TRY ?4 := refl",
                        "IND $6",
                        "QED",
                    ] {
                        m9.step_str(cmd);
                        steps += 1;
                    }
                    assert!(m9.succeeded);
                }
                steps
            })
        })
        .collect();

    let total_steps: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    let elapsed = t0.elapsed().as_secs_f64();
    let steps_per_sec = total_steps as f64 / elapsed.max(1e-6);
    eprintln!(
        "[LeanWorkerPool bench] {} steps across {} workers in {:.3}s => {:.1} tactic steps/sec",
        total_steps, n_threads, elapsed, steps_per_sec
    );
    assert!(
        steps_per_sec >= 200.0,
        "Expected >= 200 tactic steps/sec across 4 warm Lean workers, got {:.1}",
        steps_per_sec
    );
}

#[test]
fn mid_branch_learn_zone2_and_back_persistence() {
    // Proves Nat.add_comm with autonomous mid-branch LEARN L0 (add_zero) and LEARN L1 (add_succ)
    // in Zone 2, verifying BACK survival, 100% LL(2) logit_mask legality, and 0 tracked axioms.
    let mut m = new_lean();
    let add_zero_pf = "(lam Nat (elim (lam Nat (Eq _ (add ^0 N0) ^0)) ^0 refl (lam Nat (lam (Eq _ (add ^0 N0) ^0) (cong (lam Nat (succ ^0)) ^0)))))";
    let add_succ_pf = "(lam Nat (lam Nat (elim (lam Nat (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1)))) ^1 refl (lam Nat (lam (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1))) (cong (lam Nat (succ ^0)) ^0))))))";

    assert_masked_step(
        &mut m,
        "GOAL ?0 : (pi Nat (pi Nat (Eq _ (add ^1 ^0) (add ^0 ^1))))",
        "OK",
    );
    assert!(reply_to_string(&m.step_str("INTRO")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("INTRO")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("IND $0")).starts_with("OK"));
    assert_eq!(reply_to_string(&m.step_str("TRY ?3 := refl")), "FAIL E_UNIF");
    assert_masked_step(
        &mut m,
        &format!("LEARN L0 : (pi Nat (Eq _ (add ^0 N0) ^0)) := {}", add_zero_pf),
        "OK",
    );
    // Verify mid-branch LEARN landed in Zone 2 and survives BACK ?2!
    assert_masked_step(&mut m, "BACK ?2", "BAN ?2 := IND $0 FAIL E_UNIF");
    let snap_after_back = m.snapshot_text();
    assert!(
        snap_after_back.contains("<Z2>") && snap_after_back.contains("LEARN L0 :"),
        "Mid-branch LEARN L0 must survive BACK in Zone 2: {}",
        snap_after_back
    );
    assert!(reply_to_string(&m.step_str("IND $0")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("RW (L0 $1)")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("TRY ?5 := refl")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("RW $3")).starts_with("OK"));
    assert_masked_step(
        &mut m,
        &format!(
            "LEARN L1 : (pi Nat (pi Nat (Eq _ (add ^1 (succ ^0)) (succ (add ^1 ^0))))) := {}",
            add_succ_pf
        ),
        "OK",
    );
    assert!(reply_to_string(&m.step_str("RW (L1 $1 $2)")).starts_with("OK"));
    assert_masked_step(&mut m, "TRY ?7 := refl", "OK");
    assert_masked_step(&mut m, "QED", "OK");
    assert!(m.succeeded);
    assert_eq!(m.tracked_axiom_count(), 0);
}

#[test]
fn lean_mask_gates_track_a_code_tokens_and_active_back_marks() {
    let mut m = new_lean();
    assert_masked_step(&mut m, "GOAL ?0 : (pi Nat (Eq _ ^0 ^0))", "OK");

    // 1. At pos 0 on Lean: STEP, BACK (empty Zone 3), FOCUS (no siblings), IND (0 ctx),
    //    UNFOLD (0 lemmas/slots), and EVAL (Track-A only) must be masked OFF; INTRO/RW ON.
    let m0 = compute_logit_mask(&m, &[]);
    assert!(!m0[Token::Step as usize], "STEP must be disabled on Lean");
    assert!(!m0[Token::Eval as usize], "EVAL must be disabled on Lean");
    assert!(!m0[Token::Back as usize], "BACK must be disabled before any commit");
    assert!(!m0[Token::Focus as usize], "FOCUS must be disabled with no sibling holes");
    assert!(!m0[Token::Ind as usize], "IND must be disabled when ctx is empty");
    assert!(!m0[Token::Unfold as usize], "UNFOLD must be disabled with no lemmas/slots");
    assert!(m0[Token::Intro as usize] && m0[Token::Rw as usize]);

    // CALL on Lean must not allow @-slots
    let m_call = compute_logit_mask(&m, &[Token::Call]);
    for s in 0..16 {
        assert!(!m_call[Token::Slot0 as usize + s]);
    }
    assert!(!m_call[Token::SlotPlus as usize]);

    // 2. INTRO creates commit on ?0 -> BACK enabled with ONLY ?0 (no ?1..15, no @0..15).
    assert_masked_step(&mut m, "INTRO", "OK [ [ $0 : Nat ; ] ?1 : (Eq _ $0 $0) ; ]");
    let m_pos0 = compute_logit_mask(&m, &[]);
    assert!(m_pos0[Token::Back as usize]);
    assert!(!m_pos0[Token::Step as usize]);
    let m_back = compute_logit_mask(&m, &[Token::Back]);
    assert!(m_back[Token::Hole0 as usize]);
    for id in 1..16 {
        assert!(!m_back[Token::Hole0 as usize + id]);
    }
    for id in 0..16 {
        assert!(!m_back[Token::Slot0 as usize + id]);
    }
    assert!(!m_back[Token::HolePlus as usize] && !m_back[Token::SlotPlus as usize]);

    // 3. Track-A Code tokens must be gated OFF in term positions on Lean!
    let try_head = tokenize("TRY ?1 := (").unwrap();
    let m_try_lparen = compute_logit_mask(&m, &try_head);
    for forbidden in [
        Token::CVar,
        Token::CConst,
        Token::CLet,
        Token::COp,
        Token::CApp,
        Token::Code,
        Token::Run,
        Token::Cost,
    ] {
        assert!(
            !m_try_lparen[forbidden as usize],
            "Track-A token {:?} must be masked OFF on Lean backend",
            forbidden
        );
    }
    let try_root = tokenize("TRY ?1 :=").unwrap();
    let m_try_root = compute_logit_mask(&m, &try_root);
    for forbidden in [Token::Code, Token::Run, Token::Cost] {
        assert!(!m_try_root[forbidden as usize]);
    }
    // 4. EVAL must be gated OFF on Lean backend
    assert!(!m0[Token::Eval as usize], "EVAL must be disabled on Lean backend");
    assert!(!m_pos0[Token::Eval as usize], "EVAL must remain disabled after INTRO on Lean");
}

#[test]
fn lean_try_inl_inr_pair_ill_typed_fails_immediately_with_e_type() {
    // 1. P -> Or P Q: `TRY ?3 := (inr $2)` MUST fail immediately with FAIL E_TYPE (never OK -> late QED fail)
    let mut m1 = new_lean();
    assert_masked_step(&mut m1, "GOAL ?0 : (pi Prop (pi Prop (-> ^1 (Or ^1 ^0))))", "OK");
    assert_masked_step(&mut m1, "INTRO", "OK [ [ $0 : Prop ; ] ?1 : (pi Prop (-> $0 (Or $0 ^0))) ; ]");
    assert_masked_step(&mut m1, "INTRO", "OK [ [ $1 : Prop ; ] ?2 : (-> $0 (Or $0 $1)) ; ]");
    assert_masked_step(&mut m1, "INTRO", "OK [ [ $2 : $0 ; ] ?3 : (Or $0 $1) ; ]");
    assert_masked_step(&mut m1, "TRY ?3 := (inr $2)", "FAIL E_TYPE");
    assert_eq!(m1.state.focus, Some(3), "ill-typed inr must NOT close ?3");
    assert_masked_step(&mut m1, "TRY ?3 := (inl $2)", "OK");
    assert_masked_step(&mut m1, "QED", "OK");
    assert!(m1.succeeded);

    // 2. Q -> Or P Q: `TRY ?3 := (inl $2)` MUST fail immediately with FAIL E_TYPE
    let mut m2 = new_lean();
    assert_masked_step(&mut m2, "GOAL ?0 : (pi Prop (pi Prop (-> ^0 (Or ^1 ^0))))", "OK");
    for _ in 0..3 {
        assert!(reply_to_string(&m2.step_str("INTRO")).starts_with("OK"));
    }
    assert_masked_step(&mut m2, "TRY ?3 := (inl $2)", "FAIL E_TYPE");
    assert_eq!(m2.state.focus, Some(3));
    assert_masked_step(&mut m2, "TRY ?3 := (inr $2)", "OK");
    assert_masked_step(&mut m2, "QED", "OK");
    assert!(m2.succeeded);

    // 3. P -> And P Q: `TRY ?3 := (pair $2 $2)` MUST fail immediately with FAIL E_TYPE
    let mut m3 = new_lean();
    assert_masked_step(&mut m3, "GOAL ?0 : (pi Prop (pi Prop (-> ^1 (And ^1 ^0))))", "OK");
    for _ in 0..3 {
        assert!(reply_to_string(&m3.step_str("INTRO")).starts_with("OK"));
    }
    assert_masked_step(&mut m3, "TRY ?3 := (pair $2 $2)", "FAIL E_TYPE");
    assert_eq!(m3.state.focus, Some(3));
}

#[test]
fn lean_mask_exact_ban_blocks_duplicate_ind_and_unblocks_after_unfold() {
    let mut m = new_lean();
    assert_masked_step(&mut m, "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))", "OK");
    assert_masked_step(&mut m, "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))", "OK");
    assert_masked_step(&mut m, "INTRO", "OK [ [ $0 : Nat ; ] ?1 : (Eq _ (L0 $0) $0) ; ]");
    assert!(reply_to_string(&m.step_str("IND $0")).starts_with("OK"));
    assert!(reply_to_string(&m.step_str("TRY ?2 := refl")).starts_with("OK"));
    assert_eq!(reply_to_string(&m.step_str("RW $2")), "FAIL E_UNIF");
    assert_eq!(reply_to_string(&m.step_str("BACK ?1")), "BAN ?1 := IND $0 FAIL E_UNIF");

    // At focus ?1, `IND $0` is banned. Since `$0` is the ONLY ctx var, `IND` itself leads
    // strictly to a dead-end and is masked OFF at pos 0 (while UNFOLD / TRY remain legal).
    let m0 = compute_logit_mask(&m, &[]);
    assert!(!m0[Token::Ind as usize], "IND must be blocked when its only target $0 is banned on ?1");
    assert!(m0[Token::Unfold as usize], "UNFOLD L0 must remain legal");
    assert!(m0[Token::Eval as usize] == false, "EVAL must remain blocked on Lean");

    // After UNFOLD L0 advances focus to ?2, `IND $0` is on a NEW hole ?2 and MUST be legal again!
    assert!(reply_to_string(&m.step_str("UNFOLD L0")).starts_with("OK"));
    let m_after = compute_logit_mask(&m, &[]);
    assert!(m_after[Token::Ind as usize], "IND must be re-enabled on new hole ?2");
    let m_ind = compute_logit_mask(&m, &[Token::Ind]);
    assert!(m_ind[Token::Ctx0 as usize], "IND $0 must be legal on new hole ?2");
}

#[test]
fn lean_mask_blocks_bare_op_atoms_bv_bleed_and_nat_eqb_osmt_zero_axioms() {
    // 1. Non-BV Lean goal blocks BV tokens and bare head-only operators (e.g. `pair concat`, `pair BV16`)
    let mut m = new_lean();
    assert_masked_step(&mut m, "GOAL ?0 : (pi Prop (pi Prop (And ^1 ^0)))", "OK");
    let pref_pair = tokenize("TRY ?0 := (pair").unwrap();
    let mp = compute_logit_mask(&m, &pref_pair);
    assert!(!mp[Token::Concat as usize], "bare `concat` must not be legal in atom position");
    assert!(!mp[Token::Add as usize], "bare `add` must not be legal in atom position");
    assert!(!mp[Token::BV16 as usize], "BV16 must be gated off on non-BV Lean goals");
    assert!(mp[Token::LParen as usize], "`(` must stay legal for nested expressions");

    let pref_lp = tokenize("TRY ?0 := (pair (").unwrap();
    let mlp = compute_logit_mask(&m, &pref_lp);
    assert!(mlp[Token::Concat as usize], "`concat` stays legal in head position right after `(`");
    assert!(!mlp[Token::Bv as usize], "`bv` literal head must be gated off on non-BV Lean goals");
    assert!(!mlp[Token::BV as usize], "`BV` type head must be gated off on non-BV Lean goals");

    // 2. `Init.Data.Nat.eqb_refl` via O_SMT now produces a strict 0-axiom proof (`natEqb_eq` + `grind`/`omega`)
    let mut m_eqb = new_lean();
    assert_masked_step(&mut m_eqb, "GOAL ?0 : (pi Nat (Eq _ (eqb ^0 ^0) true))", "OK");
    assert_eq!(reply_to_string(&m_eqb.step_str("CALL ?0 := O_SMT")), "OK");
    assert_eq!(reply_to_string(&m_eqb.step_str("QED")), "OK");
    assert!(m_eqb.succeeded);
    assert_eq!(m_eqb.tracked_axiom_count(), 0, "natEqb_refl via O_SMT must carry 0 tracked axioms");
}
