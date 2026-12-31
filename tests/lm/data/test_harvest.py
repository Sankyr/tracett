"""Unit tests for the pure from-scratch verified harvester (`data/harvest.py`)."""

from __future__ import annotations

from pathlib import Path
import random

from tracett_lm.data.harvest import (
    HarvestedTrace,
    load_harvested_jsonl,
    save_harvested_jsonl,
    verify_and_filter_traces,
    write_harvest_shard,
)
from tracett_lm.data.lemma_bank import VerifiedLemmaBank
from tracett_lm.data.track_a import build_trace, sample_problem
from tracett_lm.eval.benchmarks.lean_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
from tracett_lm.eval.benchmarks.souper import SOUPER_TRANSFER_BENCHMARK


def test_harvest_enforces_firewall_zero_axiom_and_from_scratch_provenance(tmp_path: Path) -> None:
    rng = random.Random(7310)
    sp = sample_problem("unary_bithack", rng)
    cmds = build_trace(sp, rng, with_mistake=True)

    # 1. Valid from-scratch Track-A trace
    tr_ok = HarvestedTrace(
        problem_id="hv_ta_1",
        family=sp.family,
        backend="track_a",
        source="arm_b",
        setup_cmds=list(sp.setup_cmds),
        solver_cmds=cmds[len(sp.setup_cmds) :],
    )
    # 2. Rejected external LLM source (zero_llm_distillation guardrail!)
    tr_llm = HarvestedTrace(
        problem_id="hv_llm_bad",
        family=sp.family,
        backend="track_a",
        source="qwen_distill",
        setup_cmds=list(sp.setup_cmds),
        solver_cmds=cmds[len(sp.setup_cmds) :],
    )
    # 3. Rejected eval-firewall trace (cloned from Souper 52!)
    souper0 = SOUPER_TRANSFER_BENCHMARK[0]
    tr_souper = HarvestedTrace(
        problem_id="hv_souper_leak",
        family=souper0["family"],
        backend="track_a",
        source="classical_ta",
        setup_cmds=list(souper0["setup_cmds"]),
        solver_cmds=["QED"],
    )
    # 4. Rejected eval-firewall trace (cloned from Lean Extended 105!)
    lean0 = LEAN_EXTENDED_TRANSFER_BENCHMARK[0]
    tr_lean_leak = HarvestedTrace(
        problem_id="hv_lean_leak",
        family=lean0["family"],
        backend="lean",
        source="arm_b",
        setup_cmds=list(lean0["setup_cmds"]),
        solver_cmds=["QED"],
    )
    # 5. Track-B O_SMT trace on linear Int identity (Phase 7.4: certified natively via `omega` with 0 axioms!)
    tr_lean_osmt_zero_ax = HarvestedTrace(
        problem_id="hv_lean_osmt_zero_ax",
        family="nat_induction",
        backend="lean",
        source="arm_b",
        setup_cmds=["GOAL ?0 : (pi Int (Eq _ (add ^0 (int N0)) ^0))"],
        solver_cmds=["INTRO", "CALL ?1 := O_SMT", "QED"],
    )
    # 6. Accepted pure 0-axiom Lean trace with mid-branch LEARN lemma harvesting!
    pf_add_zero = (
        "(lam Nat (elim (lam Nat (Eq _ (add ^0 N0) ^0)) ^0 refl "
        "(lam Nat (lam (Eq _ (add ^0 N0) ^0) (cong (lam Nat (succ ^0)) ^0)))))"
    )
    tr_lean_ok = HarvestedTrace(
        problem_id="hv_lean_ok",
        family="nat_induction",
        backend="lean",
        source="arm_d",
        setup_cmds=["GOAL ?0 : (pi Nat (Eq _ (add (add ^0 N0) <3E7>) (add ^0 <3E7>)))"],
        solver_cmds=[
            "INTRO",
            f"LEARN L0 : (pi Nat (Eq _ (add ^0 N0) ^0)) := {pf_add_zero}",
            "RW (L0 $0)",
            "TRY ?2 := refl",
            "QED",
        ],
    )

    bank = VerifiedLemmaBank()
    accepted, stats = verify_and_filter_traces(
        [tr_ok, tr_llm, tr_souper, tr_lean_leak, tr_lean_osmt_zero_ax, tr_lean_ok],
        wit_policy="latest_1",
        lemma_bank=bank,
    )
    assert stats["source_rejected"] == 1
    assert stats["firewall_rejected"] == 2
    assert stats["axiom_rejected"] == 0
    assert stats["accepted"] == 3
    assert stats["harvested_lemmas"] == 1
    assert len(bank) == 1

    # JSONL + shard write round-trip
    jpath = tmp_path / "harvest.jsonl"
    save_harvested_jsonl([t for t, _ in accepted], jpath)
    reloaded = load_harvested_jsonl(jpath)
    assert len(reloaded) == 3

    spath = tmp_path / "harvest.pt"
    meta = write_harvest_shard(accepted, spath, stats=stats)
    assert meta["num_traces"] == 3
    assert meta["num_tokens"] > 0
    assert meta["zero_llm_distillation"] is True
