"""CPU unit tests for `tracett_lm.eval.audit` (Milestone 8 Standing Audit Gate)."""

from __future__ import annotations

import tracett_core

from tracett_lm.eval.audit import (
    FAILURE_CATEGORIES,
    audit_failing_traces,
    classify_trace_failure,
    format_failure_audit_markdown,
)
from tracett_lm.train.rollouts import ActionRole, EpisodeRollout, TurnRecord


def test_classify_trace_failure_covers_all_categories() -> None:
    # 1. cross_track_bleed on Lean
    c1 = classify_trace_failure(
        [("EVAL (add (bv BV64 N1) (bv BV64 N2))", "FAIL E_TERM")],
        backend="lean",
        terminated=True,
    )
    assert c1["primary_cause"] == "cross_track_bleed"
    assert "cross_track_bleed" in c1["tags"] and "e_term" in c1["tags"]

    # 2. dup_ban_loop via repeated BAN reply
    c2 = classify_trace_failure(
        [
            ("STEP @0 : (Code BV32 BV32) := (c_var N0)", "OK"),
            ("BACK @0", "BAN @0 : (Code BV32 BV32) := (c_var N0) FAIL E_CONF"),
            ("STEP @0 : (Code BV32 BV32) := (c_var N0)", "OK"),
            ("BACK @0", "BAN @0 : (Code BV32 BV32) := (c_var N0) FAIL E_CONF"),
        ],
        backend="track_a",
    )
    assert c2["primary_cause"] == "dup_ban_loop"
    assert c2["dup_ban_count"] == 1

    # 3. non_mutating_cap
    c3 = classify_trace_failure(
        [("EVAL (L0 (bv BV32 N0))", "RES (bv BV32 N0)")] * 8,
        backend="track_a",
        terminated=True,
        non_mutating_cap=8,
    )
    assert c3["primary_cause"] == "non_mutating_cap"

    # 4. elaborator_e_type, unif_fail, unsup_fail, oracle_fail_e_test, oracle_fail_e_conf
    assert classify_trace_failure([("TRY ?0 := (inr $0)", "FAIL E_TYPE")], backend="lean", terminated=True)["primary_cause"] == "elaborator_e_type"
    assert classify_trace_failure([("IND $0", "FAIL E_UNIF")], backend="lean", terminated=True)["primary_cause"] == "unif_fail"
    assert classify_trace_failure([("CALL ?0 := O_SMT", "FAIL E_UNSUP")], backend="lean", terminated=True)["primary_cause"] == "unsup_fail"
    assert classify_trace_failure([("CALL ?1 := O_FUZZ", "FAIL E_TEST WIT [ (bv BV32 N1) ]")], backend="track_a", terminated=True)["primary_cause"] == "oracle_fail_e_test"
    assert classify_trace_failure([("CALL ?1 := O_SMT", "FAIL E_CONF WIT [ (bv BV32 N0) ]")], backend="track_a", terminated=True)["primary_cause"] == "oracle_fail_e_conf"

    # 5. turn_budget_exhausted fallback
    c5 = classify_trace_failure([("INTRO", "OK [ ?1 : [ $0 : Nat ; ] |- Nat ]")], backend="lean", terminated=False)
    assert c5["primary_cause"] == "turn_budget_exhausted"

    # 6. Multi-attempt Track-A with DIFFERENT candidates failing `CALL ?1 := O_SMT` must NOT false-positive dup_ban_loop!
    c6 = classify_trace_failure(
        [
            ("STEP @0 : (Code BV32 BV32) := (c_var N0)", "OK"),
            ("TRY ?0 := (pair @0 (pair ?1 ?2))", "OK"),
            ("CALL ?1 := O_SMT", "FAIL E_CONF WIT [ ^0 := (bv BV32 N0) ; ]"),
            ("BACK @0", "BAN @0 : (Code BV32 BV32) := (c_var N0) FAIL E_CONF"),
            ("STEP @0 : (Code BV32 BV32) := (c_const (bv BV32 N1))", "OK"),
            ("TRY ?0 := (pair @0 (pair ?1 ?2))", "OK"),
            ("CALL ?1 := O_SMT", "FAIL E_CONF WIT [ ^0 := (bv BV32 N2) ; ]"),
            ("BACK @0", "BAN @0 : (Code BV32 BV32) := (c_const (bv BV32 N1)) FAIL E_CONF"),
        ],
        backend="track_a",
        terminated=False,
    )
    assert c6["dup_ban_count"] == 0
    assert "dup_ban_loop" not in c6["tags"]
    assert c6["primary_cause"] == "oracle_fail_e_conf"
    assert c6["first_fail_cause"] == "oracle_fail_e_conf"

    # 7. Late post-BACK cross_track_bleed does not mask an earlier E_TYPE root cause
    c7 = classify_trace_failure(
        [
            ("INTRO", "OK"),
            ("TRY ?1 := (pair $0 $0)", "FAIL E_TYPE"),
            ("BACK ?0", "BAN ?0 := INTRO FAIL E_TYPE"),
            ("TRY ?0 := (pair concat (bv BV16 N0))", "FAIL E_TYPE"),
        ],
        backend="lean",
        terminated=True,
    )
    assert c7["primary_cause"] == "elaborator_e_type"
    assert c7["first_fail_cause"] == "elaborator_e_type"
    assert c7["late_collapse_bleed"] is True
    assert "cross_track_bleed" in c7["tags"]

    # 8. Axiom violation vs clean greedy re-capture solve
    c8_ax = classify_trace_failure(
        [("CALL ?0 := O_SMT", "OK"), ("QED", "OK")],
        backend="lean",
        succeeded=True,
        terminated=True,
        tracked_axiom_count=1,
        strict_zero_axioms=True,
    )
    assert c8_ax["primary_cause"] == "axiom_violation"

    c8_ok = classify_trace_failure(
        [("TRY ?0 := refl", "OK"), ("QED", "OK")],
        backend="lean",
        succeeded=True,
        terminated=True,
        tracked_axiom_count=0,
        strict_zero_axioms=True,
    )
    assert c8_ok["primary_cause"] == "solved_on_recapture"


def test_audit_failing_traces_deterministic_sampling_replay_and_markdown() -> None:
    setup_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N1)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
    ]
    # Build 12 unsolved problems across 2 families (7 in fam_a, 5 in fam_b)
    unsolved = []
    for i in range(7):
        unsolved.append(
            {
                "id": f"a_{i:02d}",
                "family": "fam_a",
                "setup_cmds": setup_cmds,
                "cmds": [
                    "STEP @0 : (Code BV32 BV32) := (c_var N0)",
                    "TRY ?0 := (pair @0 (pair ?1 ?2))",
                    "CALL ?1 := O_SMT",
                ],
            }
        )
    for i in range(5):
        unsolved.append(
            {
                "id": f"b_{i:02d}",
                "family": "fam_b",
                "turns": [("STEP @0 : (Code BV32 BV32) := (c_var N0)", "FAIL E_TERM")],
                "terminated": True,
            }
        )

    audit1 = audit_failing_traces(
        unsolved_problems=unsolved,
        backend="track_a",
        per_family=4,
        seed=123,
    )
    audit2 = audit_failing_traces(
        unsolved_problems=list(reversed(unsolved)),
        backend="track_a",
        per_family=4,
        seed=123,
    )
    assert audit1["total_unsolved"] == 12
    assert audit1["sampled_count"] == 8  # 4 from fam_a + 4 from fam_b
    assert [t["id"] for t in audit1["traces"]] == [t["id"] for t in audit2["traces"]]
    assert audit1["overall_primary_counts"]["oracle_fail_e_conf"] == 4
    assert audit1["overall_primary_counts"]["e_term"] == 4
    assert set(audit1["overall_primary_counts"].keys()) == set(FAILURE_CATEGORIES)

    md = format_failure_audit_markdown(audit1, title="Unit Audit Gate")
    assert "### Unit Audit Gate" in md
    assert "`oracle_fail_e_conf`" in md
    assert "`e_term`" in md
    assert "`fam_a`" in md and "`fam_b`" in md


def test_audit_failing_traces_from_rollouts_and_search_report() -> None:
    cmd_toks = list(tracett_core.py_tokenize("CALL ?1 := O_SMT")) + [3]
    ep_fail = EpisodeRollout(
        problem_id="r1",
        family="unary",
        turns=[
            TurnRecord(
                prompt_tokens=[1],
                cmd_tokens=cmd_toks,
                old_logprobs=[0.0] * len(cmd_toks),
                packed_masks=[None] * len(cmd_toks),
                role=ActionRole.FAILING_TAIL,
                reply_tokens=[],
                reply_text="FAIL E_CONF WIT [ (bv BV32 N0) ]",
            )
        ],
        succeeded=False,
        terminated=False,
        had_fail=True,
        had_back=False,
        back_count=0,
        recovery_back_count=0,
        unforced_back_count=0,
        recovered_after_back=False,
        e_term_count=0,
        dup_ban_count=0,
        peak_prompt_tokens=64,
        tracked_axiom_count=0,
    )
    ep_ok = EpisodeRollout(
        problem_id="r2",
        family="unary",
        turns=[],
        succeeded=True,
        terminated=True,
        had_fail=False,
        had_back=False,
        back_count=0,
        recovery_back_count=0,
        unforced_back_count=0,
        recovered_after_back=False,
        e_term_count=0,
        dup_ban_count=0,
        peak_prompt_tokens=64,
        tracked_axiom_count=0,
    )
    aud_roll = audit_failing_traces(rollouts=[ep_fail, ep_ok], backend="track_a")
    assert aud_roll["total_unsolved"] == 1
    assert aud_roll["overall_primary_counts"]["oracle_fail_e_conf"] == 1

    # SearchReport input with replay_fn
    rep = {
        "problem_outcomes": [
            {"id": "s1", "family": "f1", "passed": True, "pure_tracked_axioms": 0},
            {"id": "s2", "family": "f1", "passed": False, "dup_ban_count": 2},
        ]
    }
    aud_rep = audit_failing_traces(
        search_report=rep,
        problems=[{"id": "s2", "family": "f1", "setup_cmds": []}],
        replay_fn=lambda row: {"turns": [("IND $0", "FAIL E_UNIF")], "terminated": False, "succeeded": False},
        backend="lean",
    )
    assert aud_rep["total_unsolved"] == 1
    assert aud_rep["overall_primary_counts"]["dup_ban_loop"] == 1
    assert "unif_fail" in aud_rep["traces"][0]["tags"]
