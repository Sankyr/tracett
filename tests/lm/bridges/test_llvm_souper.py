"""CPU unit tests for `python/tracett_lm/bridges/llvm_souper.py` (Phase 7.4)."""

from __future__ import annotations

import tracett_core

from tracett_lm.bridges.llvm_souper import (
    build_llvm_souper_520_benchmark,
    certify_lean_bv_certificate,
    extract_winning_code_from_cmds,
    parse_llvm_ir_snippet,
    parse_souper_opt,
    solve_souper_classical_fast,
    souper_to_tracett,
    tracett_code_to_llvm_ir,
    tracett_code_to_souper_cand,
    validate_solved_souper_target,
    verify_souper_rewrite_z3,
)
from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys


def test_souper_opt_and_llvm_ir_roundtrip_with_z3_and_lean_bv_decide() -> None:
    souper_relu = (
        "%0:i32 = var\n"
        "%1:i1 = slt %0, 0:i32\n"
        "%2:i32 = select %1, 0:i32, %0\n"
        "infer %2\n"
    )
    ir = parse_souper_opt(souper_relu)
    assert ir.vars == (("%0", 32),)
    assert ir.root_width == 32

    setup_cmds = souper_to_tracett(ir, cost_bound=5)
    gold_code = "(c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))))"
    sess = tracett_core.Session(backend="track_a", max_turns=32)
    cmds = setup_cmds + [
        f"STEP @0 : (Code BV32 BV32) := {gold_code}",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    for c in cmds:
        rep = sess.step_str(c)
        assert not rep.startswith("FAIL"), f"{c!r} -> {rep}"
    assert sess.succeeded

    # Reverse emission to Souper `cand` & LLVM IR + independent Z3 check
    cand = tracett_code_to_souper_cand(gold_code, [32], 32)
    llvm_ir = tracett_code_to_llvm_ir(gold_code, [32], 32, fn_name="relu_opt")
    assert "define i32 @relu_opt(i32 %0)" in llvm_ir
    z3_ok = verify_souper_rewrite_z3(souper_relu, cand)
    assert z3_ok["verified"] is True

    # Negative check: wrong rewrite must fail Z3
    bad_cand = "%0:i32 = var\ncand %0"
    z3_bad = verify_souper_rewrite_z3(souper_relu, bad_cand)
    assert z3_bad["verified"] is False

    # Re-parse emitted LLVM IR back into SouperIR
    ir2 = parse_llvm_ir_snippet(llvm_ir)
    assert ir2.vars == (("%0", 32),) and ir2.root_width == 32

    # Proof-carrying Track-A export -> Lean 4 `bv_decide` LRAT certification (0 untrusted axioms)
    certs = sess.export_lean_bv_certificates()
    assert len(certs) == 1
    cert_res = certify_lean_bv_certificate(certs[0])
    assert cert_res["certified"] is True, f"bv_decide cert failed: {cert_res}"
    assert cert_res["zero_untrusted_axioms"] is True


def test_c_let_dag_souper_bridge_and_extract_winning_code() -> None:
    souper_dag = (
        "%0:i32 = var\n"
        "%1:i32 = var\n"
        "%2:i32 = xor %0, %1\n"
        "%3:i32 = add %2, %2\n"
        "infer %3\n"
    )
    ir = parse_souper_opt(souper_dag)
    gold_code = (
        "(c_let (c_op bxor (c_op fst (c_var N0)) (c_op snd (c_var N0))) "
        "(c_op shl (c_var N1) (c_const (bv BV32 N1))))"
    )
    cand = tracett_code_to_souper_cand(gold_code, [32, 32], 32)
    assert verify_souper_rewrite_z3(souper_dag, cand)["verified"] is True

    cmds = [
        "STEP @0 : (Code (sig BV32 BV32) BV32) := (c_var N0)",
        "BACK @0",
        f"STEP @0 : (Code (sig BV32 BV32) BV32) := {gold_code}",
        "QED",
    ]
    assert extract_winning_code_from_cmds(cmds) == gold_code


def test_souper_520_benchmark_firewall_and_fast_classical_filter() -> None:
    items = build_llvm_souper_520_benchmark()
    assert len(items) == 520
    excl_base = load_all_eval_exclusion_keys(include_souper_520=False)
    excl_all = load_all_eval_exclusion_keys()
    for it in items:
        key = "\n".join(it["setup_cmds"])
        assert key not in excl_base
        assert key in excl_all

    # Spot-verify 1 item from each of the 5 tiers
    seen_tiers: set[str] = set()
    for it in items:
        if it["tier"] in seen_tiers:
            continue
        seen_tiers.add(it["tier"])
        val = validate_solved_souper_target(it, it["gold_code"])
        assert val["z3_verified"] is True, f"Tier {it['tier']} failed Z3: {val}"
    assert len(seen_tiers) == 5

    # Fast `<100ms` classical filter solves a shallow identity immediately
    shallow = next(it for it in items if it["tier"] == "shallow_identities_cost012" and it["gold_cost"] <= 1)
    res = solve_souper_classical_fast(shallow, time_limit_s=0.25)
    assert res["passed"] is True
    assert res["winning_code"] is not None
