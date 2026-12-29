"""Curated External LLVM InstCombine / Souper Bitvector Superoptimization Transfer Benchmark (`52` targets).

Translates 52 real-world LLVM InstCombine, Souper, and Hacker's Delight bitvector peephole
identities across `BV8`, `BV16`, `BV32`, and `BV64` into TraceTT v11 Track-A synthesis problems
with strict `(Lt (cost @0) Nk)` budgets. Strictly disjoint from `data/sft_v1/eval_problems.jsonl`,
`data/sft_v2/ood_eval_problems.jsonl`, and all 4 Track-A Spec Worked Examples.

Every target is verified end-to-end by `verify_souper_transfer_benchmark()` against
`tracett_core.Session(backend="track_a")` (`O_SMT` + `decide` + `QED`, 100% LL(2) mask-legal).
"""

from __future__ import annotations

from typing import Any
import tracett_core

from tracett_lm.session import make_session
from tracett_lm.tokens import NEWLINE_ID, fmt_nat_tok


def _unary_target(
    tid: str,
    family: str,
    w_in: str,
    w_out: str,
    spec_body: str,
    gold_code: str,
    cost_bound: int,
) -> dict[str, Any]:
    cb = fmt_nat_tok(cost_bound)
    return {
        "id": tid,
        "family": family,
        "setup_cmds": [
            f"LEARN L0 : (-> {w_in} {w_out}) := (lam {w_in} {spec_body})",
            f"GOAL ?0 : (sig (Code {w_in} {w_out}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {cb})))",
        ],
        "gold_cmds": [
            f"STEP @0 : (Code {w_in} {w_out}) := {gold_code}",
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "CALL ?1 := O_SMT",
            "TRY ?2 := decide",
            "QED",
        ],
    }


def _binary_target(
    tid: str,
    family: str,
    w: str,
    spec_body: str,
    gold_code: str,
    cost_bound: int,
) -> dict[str, Any]:
    """2-arg `(sig W W) -> W` target where `^0` is the pair (`fst ^0` = x, `snd ^0` = y)."""
    cb = fmt_nat_tok(cost_bound)
    pair_ty = f"(sig {w} {w})"
    return {
        "id": tid,
        "family": family,
        "setup_cmds": [
            f"LEARN L0 : (-> {pair_ty} {w}) := (lam {pair_ty} {spec_body})",
            f"GOAL ?0 : (sig (Code {pair_ty} {w}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {cb})))",
        ],
        "gold_cmds": [
            f"STEP @0 : (Code {pair_ty} {w}) := {gold_code}",
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "CALL ?1 := O_SMT",
            "TRY ?2 := decide",
            "QED",
        ],
    }


_X = "(fst ^0)"
_Y = "(snd ^0)"
_CX = "(c_op fst (c_var N0))"
_CY = "(c_op snd (c_var N0))"


SOUPER_TRANSFER_BENCHMARK: list[dict[str, Any]] = [
    # ------------------------------------------------------------------
    # 1. Algebraic & Cancellation Identities (12 targets, BV8/16/32/64)
    # ------------------------------------------------------------------
    _unary_target(
        "Souper.alg.add_zero_bv32", "souper_identity_algebra", "BV32", "BV32",
        "(add ^0 (bv BV32 N0))", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.alg.xor_self_bv32", "souper_identity_algebra", "BV32", "BV32",
        "(bxor ^0 ^0)", "(c_const (bv BV32 N0))", 1,
    ),
    _unary_target(
        "Souper.alg.and_not_self_bv16", "souper_identity_algebra", "BV16", "BV16",
        "(band ^0 (bnot ^0))", "(c_const (bv BV16 N0))", 1,
    ),
    _unary_target(
        "Souper.alg.or_not_self_bv8", "souper_identity_algebra", "BV8", "BV8",
        "(bor ^0 (bnot ^0))", "(c_const (bv BV8 <FF>))", 1,
    ),
    _unary_target(
        "Souper.alg.double_bnot_bv32", "souper_identity_algebra", "BV32", "BV32",
        "(bnot (bnot ^0))", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.alg.double_neg_bv32", "souper_identity_algebra", "BV32", "BV32",
        "(sub (bv BV32 N0) (sub (bv BV32 N0) ^0))", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.alg.bnot_add_one_neg_bv32", "souper_identity_algebra", "BV32", "BV32",
        "(add (bnot ^0) (bv BV32 N1))", "(c_op sub (c_const (bv BV32 N0)) (c_var N0))", 2,
    ),
    _unary_target(
        "Souper.alg.sub_self_bv64", "souper_identity_algebra", "BV64", "BV64",
        "(sub ^0 ^0)", "(c_const (bv BV64 N0))", 1,
    ),
    _unary_target(
        "Souper.alg.or_self_bv16", "souper_identity_algebra", "BV16", "BV16",
        "(bor ^0 ^0)", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.alg.and_self_bv8", "souper_identity_algebra", "BV8", "BV8",
        "(band ^0 ^0)", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.alg.xor_const_cancel_bv32", "souper_identity_algebra", "BV32", "BV32",
        "(bxor (bxor ^0 (bv BV32 <5A>)) (bv BV32 <5A>))", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.alg.add_sub_const_cancel_bv16", "souper_identity_algebra", "BV16", "BV16",
        "(sub (add ^0 (bv BV16 <2B>)) (bv BV16 <2B>))", "(c_var N0)", 1,
    ),
    # ------------------------------------------------------------------
    # 2. De Morgan & Bitwise Absorption (12 targets, 2-arg BV8/16/32)
    # ------------------------------------------------------------------
    _binary_target(
        "Souper.bit.demorgan_and_bv32", "souper_demorgan_bitwise", "BV32",
        f"(bnot (band (bnot {_X}) (bnot {_Y})))",
        f"(c_op bor {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.bit.demorgan_or_bv32", "souper_demorgan_bitwise", "BV32",
        f"(bnot (bor (bnot {_X}) (bnot {_Y})))",
        f"(c_op band {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.bit.consensus_or_bv16", "souper_demorgan_bitwise", "BV16",
        f"(bor (band {_X} {_Y}) (band {_X} (bnot {_Y})))",
        f"{_CX}", 1,
    ),
    _binary_target(
        "Souper.bit.consensus_and_bv16", "souper_demorgan_bitwise", "BV16",
        f"(band (bor {_X} {_Y}) (bor {_X} (bnot {_Y})))",
        f"{_CX}", 1,
    ),
    _binary_target(
        "Souper.bit.xor_cancel_right_bv32", "souper_demorgan_bitwise", "BV32",
        f"(bxor (bxor {_X} {_Y}) {_Y})",
        f"{_CX}", 1,
    ),
    _binary_target(
        "Souper.bit.and_xor_bic_bv32", "souper_demorgan_bitwise", "BV32",
        f"(bxor (band {_X} {_Y}) {_X})",
        f"(c_op band {_CX} (c_op bnot {_CY}))", 3,
    ),
    _binary_target(
        "Souper.bit.or_xor_bic_bv16", "souper_demorgan_bitwise", "BV16",
        f"(bxor (bor {_X} {_Y}) {_Y})",
        f"(c_op band {_CX} (c_op bnot {_CY}))", 3,
    ),
    _binary_target(
        "Souper.bit.bic_or_absorb_bv32", "souper_demorgan_bitwise", "BV32",
        f"(bor (band {_X} (bnot {_Y})) {_Y})",
        f"(c_op bor {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.bit.orn_and_absorb_bv32", "souper_demorgan_bitwise", "BV32",
        f"(band (bor {_X} (bnot {_Y})) {_Y})",
        f"(c_op band {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.bit.absorption_or_and_bv8", "souper_demorgan_bitwise", "BV8",
        f"(bor (band {_X} {_Y}) {_Y})",
        f"{_CY}", 1,
    ),
    _binary_target(
        "Souper.bit.absorption_and_or_bv8", "souper_demorgan_bitwise", "BV8",
        f"(band (bor {_X} {_Y}) {_X})",
        f"{_CX}", 1,
    ),
    _binary_target(
        "Souper.bit.xor_via_or_nand_bv32", "souper_demorgan_bitwise", "BV32",
        f"(band (bor {_X} {_Y}) (bnot (band {_X} {_Y})))",
        f"(c_op bxor {_CX} {_CY})", 2,
    ),
    # ------------------------------------------------------------------
    # 3. Hacker's Delight Arithmetic-Bitwise Identities (10 targets)
    # ------------------------------------------------------------------
    _binary_target(
        "Souper.hd.add_sub_cancel_bv32", "souper_arith_bithacks", "BV32",
        f"(sub (add {_X} {_Y}) {_Y})",
        f"{_CX}", 1,
    ),
    _binary_target(
        "Souper.hd.sub_add_cancel_bv32", "souper_arith_bithacks", "BV32",
        f"(add (sub {_X} {_Y}) {_Y})",
        f"{_CX}", 1,
    ),
    _binary_target(
        "Souper.hd.or_sub_and_eq_xor_bv32", "souper_arith_bithacks", "BV32",
        f"(sub (bor {_X} {_Y}) (band {_X} {_Y}))",
        f"(c_op bxor {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.hd.and_plus_or_eq_add_bv32", "souper_arith_bithacks", "BV32",
        f"(add (band {_X} {_Y}) (bor {_X} {_Y}))",
        f"(c_op add {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.hd.xor_plus_2and_eq_add_bv16", "souper_arith_bithacks", "BV16",
        f"(add (bxor {_X} {_Y}) (shl (band {_X} {_Y}) (bv BV16 N1)))",
        f"(c_op add {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.hd.add_bnot_plus1_eq_sub_bv32", "souper_arith_bithacks", "BV32",
        f"(add (add {_X} (bnot {_Y})) (bv BV32 N1))",
        f"(c_op sub {_CX} {_CY})", 2,
    ),
    _binary_target(
        "Souper.hd.bnot_sub_bnot_bv32", "souper_arith_bithacks", "BV32",
        f"(sub (bnot {_X}) (bnot {_Y}))",
        f"(c_op sub {_CY} {_CX})", 2,
    ),
    _unary_target(
        "Souper.hd.shl1_sub_self_bv32", "souper_arith_bithacks", "BV32", "BV32",
        "(sub (shl ^0 (bv BV32 N1)) ^0)", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.hd.isolate_lsb_bv32", "souper_arith_bithacks", "BV32", "BV32",
        "(band ^0 (add (bnot ^0) (bv BV32 N1)))",
        "(c_op band (c_var N0) (c_op sub (c_const (bv BV32 N0)) (c_var N0)))", 3,
    ),
    _binary_target(
        "Souper.hd.x_sub_x_and_y_bv32", "souper_arith_bithacks", "BV32",
        f"(sub {_X} (band {_X} {_Y}))",
        f"(c_op band {_CX} (c_op bnot {_CY}))", 3,
    ),
    # ------------------------------------------------------------------
    # 4. Shift, Mask, Division, & Modulo Strength Reduction (10 targets)
    # ------------------------------------------------------------------
    _unary_target(
        "Souper.shift.double_lshr_bv32", "souper_shift_mask_div", "BV32", "BV32",
        "(lshr (lshr ^0 (bv BV32 N2)) (bv BV32 N3))",
        "(c_op lshr (c_var N0) (c_const (bv BV32 N5)))", 2,
    ),
    _unary_target(
        "Souper.shift.double_shl_bv32", "souper_shift_mask_div", "BV32", "BV32",
        "(shl (shl ^0 (bv BV32 N2)) (bv BV32 N4))",
        "(c_op shl (c_var N0) (c_const (bv BV32 N6)))", 2,
    ),
    _unary_target(
        "Souper.shift.double_ashr_bv16", "souper_shift_mask_div", "BV16", "BV16",
        "(ashr (ashr ^0 (bv BV16 N3)) (bv BV16 N4))",
        "(c_op ashr (c_var N0) (c_const (bv BV16 N7)))", 2,
    ),
    _unary_target(
        "Souper.shift.shl_lshr_mask_bv8", "souper_shift_mask_div", "BV8", "BV8",
        "(lshr (shl ^0 (bv BV8 N3)) (bv BV8 N3))",
        "(c_op band (c_var N0) (c_const (bv BV8 <1F>)))", 2,
    ),
    _unary_target(
        "Souper.shift.and_mask_collapse_bv32", "souper_shift_mask_div", "BV32", "BV32",
        "(band (band ^0 (bv BV32 <FF>)) (bv BV32 N15))",
        "(c_op band (c_var N0) (c_const (bv BV32 N15)))", 2,
    ),
    _unary_target(
        "Souper.shift.or_mask_collapse_bv16", "souper_shift_mask_div", "BV16", "BV16",
        "(bor (bor ^0 (bv BV16 <F0>)) (bv BV16 N15))",
        "(c_op bor (c_var N0) (c_const (bv BV16 <FF>)))", 2,
    ),
    _unary_target(
        "Souper.shift.umod_pow2_bv32", "souper_shift_mask_div", "BV32", "BV32",
        "(mod ^0 (bv BV32 <10>))",
        "(c_op band (c_var N0) (c_const (bv BV32 N15)))", 2,
    ),
    _unary_target(
        "Souper.shift.udiv_pow2_bv64", "souper_shift_mask_div", "BV64", "BV64",
        "(div ^0 (bv BV64 N8))",
        "(c_op lshr (c_var N0) (c_const (bv BV64 N3)))", 2,
    ),
    _unary_target(
        "Souper.shift.mul_pow2_bv32", "souper_shift_mask_div", "BV32", "BV32",
        "(mul ^0 (bv BV32 N4))",
        "(c_op shl (c_var N0) (c_const (bv BV32 N2)))", 2,
    ),
    _unary_target(
        "Souper.shift.lsb_ite_elim_bv32", "souper_shift_mask_div", "BV32", "BV32",
        "(ite (eqb (band ^0 (bv BV32 N1)) (bv BV32 N0)) (bv BV32 N0) (bv BV32 N1))",
        "(c_op band (c_var N0) (c_const (bv BV32 N1)))", 2,
    ),
    # ------------------------------------------------------------------
    # 5. Cross-Width Casts & Branchless Sign/Abs Tricks (8 targets)
    # ------------------------------------------------------------------
    _unary_target(
        "Souper.cw.extract_zext_id_bv8", "souper_cross_width_clamp", "BV8", "BV8",
        "(extract N7 N0 (zext BV32 ^0))", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.cw.extract_sext_id_bv16", "souper_cross_width_clamp", "BV16", "BV16",
        "(extract N15 N0 (sext BV32 ^0))", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.cw.zext_extract_to_mask_bv32", "souper_cross_width_clamp", "BV32", "BV32",
        "(zext BV32 (extract N7 N0 ^0))",
        "(c_op band (c_var N0) (c_const (bv BV32 <FF>)))", 2,
    ),
    _unary_target(
        "Souper.cw.concat_hi_lo_id_bv16", "souper_cross_width_clamp", "BV16", "BV16",
        "(concat (extract N15 N8 ^0) (extract N7 N0 ^0))", "(c_var N0)", 1,
    ),
    _unary_target(
        "Souper.cw.zero_hi_byte_bv16", "souper_cross_width_clamp", "BV16", "BV16",
        "(concat (bv BV8 N0) (extract N7 N0 ^0))",
        "(c_op band (c_var N0) (c_const (bv BV16 <FF>)))", 2,
    ),
    _unary_target(
        "Souper.cw.sign_mask_branchless_bv32", "souper_cross_width_clamp", "BV32", "BV32",
        "(ite (sltb ^0 (bv BV32 N0)) (bv BV32 <FFFFFFFF>) (bv BV32 N0))",
        "(c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))", 2,
    ),
    _unary_target(
        "Souper.cw.sign_bit_branchless_bv32", "souper_cross_width_clamp", "BV32", "BV32",
        "(ite (sltb ^0 (bv BV32 N0)) (bv BV32 N1) (bv BV32 N0))",
        "(c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))", 2,
    ),
    _unary_target(
        "Souper.cw.branchless_abs_bv32", "souper_cross_width_clamp", "BV32", "BV32",
        "(ite (sltb ^0 (bv BV32 N0)) (sub (bv BV32 N0) ^0) ^0)",
        "(c_let (c_op ashr (c_var N0) (c_const (bv BV32 <1F>))) (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)))",
        4,
    ),
]


def verify_souper_transfer_benchmark() -> dict[str, int]:
    """Replay every target's gold proof in Track A, asserting unique IDs, unique setup keys,
    zero overlap with frozen Track-A eval/OOD/Spec sets, 100% LL(2) mask legality, and kernel QED.
    """
    import json
    from pathlib import Path
    from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES

    forbidden: set[str] = set()
    for ex in SPEC_WORKED_EXAMPLES:
        forbidden.add("\n".join(ex["setup_cmds"]))
    for p_str in ("data/sft_v1/eval_problems.jsonl", "data/sft_v2/ood_eval_problems.jsonl"):
        p = Path(p_str)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    forbidden.add("\n".join(json.loads(line)["setup_cmds"]))

    counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    seen_setups: set[str] = set()
    for item in SOUPER_TRANSFER_BENCHMARK:
        assert item["id"] not in seen_ids, f"Duplicate ID: {item['id']}"
        seen_ids.add(item["id"])
        key = "\n".join(item["setup_cmds"])
        assert key not in seen_setups, f"Duplicate setup_cmds: {item['id']}"
        assert key not in forbidden, f"Overlap with frozen Track-A benchmark: {item['id']}"
        seen_setups.add(key)

        sess = make_session(backend="track_a", max_turns=32)
        for cmd in item["setup_cmds"] + item["gold_cmds"]:
            toks = list(tracett_core.py_tokenize(cmd))
            prefix: list[int] = []
            for t in toks:
                m = sess.logit_mask(prefix)
                assert m[t], f"{item['id']}: mask blocked token {t} in {cmd!r}"
                prefix.append(t)
            assert sess.logit_mask(prefix)[NEWLINE_ID], f"{item['id']}: mask blocked NL in {cmd!r}"
            rep = sess.step_str(cmd)
            assert not rep.startswith("FAIL"), f"{item['id']}: {cmd!r} failed -> {rep!r}"
        assert sess.succeeded, f"{item['id']}: did not reach QED"
        counts[item["family"]] = counts.get(item["family"], 0) + 1
    return counts
