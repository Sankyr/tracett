"""Unit tests for shared `tokens.py` BV/S-expr primitives, shard writer, and eval helpers."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tracett_lm.data.segmenter import write_sft_segments_shard
from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys
from tracett_lm.eval.benchmarks.souper_520 import build_llvm_souper_520_benchmark
from tracett_lm.eval.metrics import compare_search_reports
from tracett_lm.eval.runner import load_eval_problems_stratified
from tracett_lm.model.decode import default_kv_cache_mode
from tracett_lm.session import make_session
from tracett_lm.tokens import (
    fmt_bv_lit,
    fmt_bv_type,
    fmt_bv_width_arg,
    parse_sexp,
    parse_sexp_tokens,
    to_signed,
)


def test_tokens_bv_formatters_and_signed_conversion() -> None:
    assert fmt_bv_type(8) == "BV8"
    assert fmt_bv_type(64) == "BV64"
    assert fmt_bv_type(12) == "(BV N12)"
    assert fmt_bv_type(1, bool_for_i1=True) == "Bool"
    assert fmt_bv_width_arg(32) == "BV32"
    assert fmt_bv_width_arg(24) == "<18>"

    assert fmt_bv_lit(8, 0) == "(bv BV8 N0)"
    assert fmt_bv_lit(8, 255) == "(bv BV8 <FF>)"
    assert fmt_bv_lit(8, -1) == "(bv BV8 <FF>)"
    assert fmt_bv_lit(1, 1, bool_for_i1=True) == "true"
    assert fmt_bv_lit(1, 0, bool_for_i1=True) == "false"

    assert to_signed(0xFF, 8) == -1
    assert to_signed(0x7F, 8) == 127
    assert to_signed(0x80, 8) == -128
    assert to_signed(0xFFFF_FFFF, 32) == -1


def test_tokens_sexp_parsers() -> None:
    assert parse_sexp_tokens("(c_op add (c_var N0) (c_const (bv BV32 <FF>)))") == [
        ["c_op", "add", ["c_var", "N0"], ["c_const", ["bv", "BV32", "<FF>"]]]
    ]
    assert parse_sexp("(Eq _ (add ^0 N0) ^0)") == ["Eq", "_", ["add", "^0", "N0"], "^0"]
    assert parse_sexp("") == ""
    assert parse_sexp_tokens("[ $0 : Nat ; ]", include_brackets=True) == ["[", "$0", ":", "Nat", ";", "]"]


def test_load_eval_problems_stratified(tmp_path: Path) -> None:
    p = tmp_path / "eval.jsonl"
    rows = [
        {"id": "b1", "family": "beta", "setup_cmds": []},
        {"id": "a1", "family": "alpha", "setup_cmds": []},
        {"id": "b2", "family": "beta", "setup_cmds": []},
        {"id": "a2", "family": "alpha", "setup_cmds": []},
        {"id": "a3", "family": "alpha", "setup_cmds": []},
        {"id": "b3", "family": "beta", "setup_cmds": []},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = load_eval_problems_stratified(p, per_family=2)
    assert [r["id"] for r in out] == ["a1", "a2", "b1", "b2"]


def test_compare_search_reports_wilson_mcnemar_and_strict_zero_axioms() -> None:
    rep_a = {
        "total_dup_ban_count": 2,
        "e_term_rate": 0.01,
        "elapsed_s": 10.0,
        "steps_per_sec": 5.0,
        "peak_vram_gb": 1.1,
        "problem_outcomes": [
            {"id": "p1", "family": "f", "passed": True, "steps_to_solve": 8, "tracked_axiom_count": 0},
            {"id": "p2", "family": "f", "passed": True, "steps_to_solve": 32, "tracked_axiom_count": 0},
            {"id": "p3", "family": "f", "passed": True, "steps_to_solve": 12, "tracked_axiom_count": 1},
            {"id": "p4", "family": "f", "passed": False, "steps_to_solve": None, "tracked_axiom_count": 0},
        ],
    }
    rep_b = {
        "total_dup_ban_count": 9,
        "e_term_rate": 0.04,
        "elapsed_s": 15.0,
        "steps_per_sec": 4.0,
        "peak_vram_gb": 0.5,
        "problem_outcomes": [
            {"id": "p1", "family": "f", "passed": True, "steps_to_solve": 10, "tracked_axiom_count": 0},
            {"id": "p2", "family": "f", "passed": False, "steps_to_solve": None, "tracked_axiom_count": 0},
            {"id": "p3", "family": "f", "passed": True, "steps_to_solve": 12, "tracked_axiom_count": 0},
            {"id": "p4", "family": "f", "passed": False, "steps_to_solve": None, "tracked_axiom_count": 0},
        ],
    }

    cmp_plain = compare_search_reports(rep_a, rep_b, (16, 64), strict_zero_axioms=False)
    assert cmp_plain["at_budget"]["16"]["a_solved"] == 2
    assert cmp_plain["at_budget"]["16"]["b_solved"] == 2
    assert cmp_plain["at_budget"]["64"]["a_solved"] == 3
    assert cmp_plain["at_budget"]["64"]["b_solved"] == 2
    assert cmp_plain["at_budget"]["64"]["mcnemar_b_gained"] == 1
    assert cmp_plain["at_budget"]["64"]["mcnemar_c_lost"] == 0
    assert cmp_plain["a_dup_ban"] == 2 and cmp_plain["b_dup_ban"] == 9
    assert cmp_plain["a_peak_vram_gb"] == 1.1 and cmp_plain["b_peak_vram_gb"] == 0.5

    # Strict 0-axiom mode disqualifies p3 in rep_a (tracked_axiom_count=1)
    cmp_strict = compare_search_reports(rep_a, rep_b, (16, 64), strict_zero_axioms=True)
    assert cmp_strict["at_budget"]["16"]["a_solved"] == 1
    assert cmp_strict["at_budget"]["16"]["mcnemar_c_lost"] == 1
    assert cmp_strict["at_budget"]["64"]["a_solved"] == 2
    assert cmp_strict["at_budget"]["64"]["mcnemar_b_gained"] == 1
    assert cmp_strict["at_budget"]["64"]["mcnemar_c_lost"] == 1


def test_write_sft_segments_shard_both_modes(tmp_path: Path) -> None:
    p1 = tmp_path / "from_segs.pt"
    m1 = write_sft_segments_shard(
        p1,
        segments=[([1, 15, 2], [0.0, 1.0, 1.0]), ([1, 16, 2], [0.0, 1.0, 0.0])],
        meta={"split": "unit"},
        extra_fields={"segment_backends": ["track_a", "lean"]},
    )
    d1 = torch.load(p1, weights_only=False)
    assert m1["num_segments"] == 2
    assert m1["num_tokens"] == 6
    assert m1["positive_weight_tokens"] == 3
    assert d1["tokens"].dtype == torch.uint8
    assert d1["weights"].dtype == torch.float32
    assert d1["segment_offsets"].tolist() == [0, 3, 6]
    assert d1["segment_backends"] == ["track_a", "lean"]

    p2 = tmp_path / "from_tensors.pt"
    m2 = write_sft_segments_shard(
        p2,
        tokens=d1["tokens"],
        weights=d1["weights"],
        segment_offsets=d1["segment_offsets"],
        meta={"split": "unit_t"},
    )
    assert m2["num_segments"] == 2 and m2["num_tokens"] == 6 and m2["positive_weight_tokens"] == 3


def test_firewall_includes_all_520_souper_keys_by_default() -> None:
    items = build_llvm_souper_520_benchmark()
    assert len(items) == 520
    all_keys = load_all_eval_exclusion_keys()
    base_keys = load_all_eval_exclusion_keys(include_souper_520=False)
    for it in items:
        key = "\n".join(it["setup_cmds"])
        assert key in all_keys
        assert key not in base_keys


def test_default_kv_cache_mode_matches_exp21c_policy() -> None:
    assert default_kv_cache_mode("track_a", is_looped=True) == "per_loop"
    assert default_kv_cache_mode("lean", is_looped=True) == "shared_last"
    assert default_kv_cache_mode("track_a", is_looped=False) is None
    assert default_kv_cache_mode("lean", is_looped=False) is None


def test_session_ban_blocking_toggle_python() -> None:
    import tracett_core

    setup = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N1)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
    ]
    bad_cmd = "STEP @0 : (Code BV32 BV32) := (c_var N0)"
    pref = list(tracett_core.py_tokenize("STEP @0 : (Code BV32 BV32) := ("))
    cvar_id = tracett_core.py_tokenize("c_var")[0]

    for ban_blocking in (True, False):
        sess = make_session(setup, backend="track_a", ban_blocking=ban_blocking)
        assert sess.step_str(bad_cmd) == "OK"
        assert sess.step_str("TRY ?0 := (pair @0 (pair ?1 ?2))").startswith("OK")
        assert sess.step_str("CALL ?1 := O_SMT").startswith("FAIL E_CONF")
        assert sess.step_str("BACK @0").startswith("BAN @0")
        mask = sess.logit_mask(pref)
        if ban_blocking:
            assert not mask[cvar_id], "ban_blocking=True must block c_var for banned (c_var N0)"
        else:
            assert mask[cvar_id], "ban_blocking=False must permit c_var for banned (c_var N0)"

