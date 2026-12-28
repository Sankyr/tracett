//! Milestone 5 Phase 5.1 integration test: Spec Example 6.6 round-tripping
//! end-to-end through `SearchMachine` with `BackendKind::Lean` and 100%
//! `compute_logit_mask` legality on every gold token + trailing newline.

use tracett_core::backend::BackendKind;
use tracett_core::machine::{MachineConfig, SearchMachine};
use tracett_core::mask::compute_logit_mask;
use tracett_core::printer::reply_to_string;
use tracett_core::vocab::{tokenize, Token};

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
    assert_eq!(
        got, expected_reply,
        "Reply mismatch for command `{}`",
        cmd
    );
}

#[test]
fn example_6_6_lean_nat_induction_and_back_ban_e_unif() {
    let mut m = SearchMachine::new(MachineConfig {
        backend: BackendKind::Lean,
        ..Default::default()
    });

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

    // Verify 3-zone structure right after BACK ?1:
    // Zone 1 has LEARN + GOAL, Zone 2 is empty (INTRO is a prior commit in Zone 3),
    // and Zone 3 has INTRO + BAN ?1 := IND $0 FAIL E_UNIF.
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
