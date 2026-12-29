"""CPU unit tests for Milestone 6 Phase 6.3:
- 105-theorem Lean 4 extended transfer benchmark (100% mask-legal, 0 axioms on pure Init.*)
- 52-target LLVM/Souper BV superoptimization benchmark (100% mask-legal, disjoint from frozen eval/OOD)
- Track-B v2 procedural families (`nat_comm_via_lemma`, `list_map_fold_rev`) clean + mistake traces
- Track-A v2 witness-driven `EVAL (L0 <wit>)` probing & chained `EVAL` idioms (100% mask-legal)
"""

from __future__ import annotations

import random

from tracett_lm.data.track_a import (
    build_trace,
    extract_sft_segments,
    sample_problem,
)
from tracett_lm.data.track_b import (
    TRACK_B_V2_FAMILIES,
    build_track_b_trace,
    sample_track_b_problem,
)
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    verify_lean_extended_benchmark,
)
from tracett_lm.eval.benchmarks.souper import (
    SOUPER_TRANSFER_BENCHMARK,
    verify_souper_transfer_benchmark,
)


def test_extended_lean_105_and_souper_52_benchmarks_verify() -> None:
    assert len(LEAN_EXTENDED_TRANSFER_BENCHMARK) >= 100
    assert len(SOUPER_TRANSFER_BENCHMARK) >= 50
    lc = verify_lean_extended_benchmark()
    assert sum(lc.values()) == len(LEAN_EXTENDED_TRANSFER_BENCHMARK)
    sc = verify_souper_transfer_benchmark()
    assert sum(sc.values()) == len(SOUPER_TRANSFER_BENCHMARK)


def test_track_b_v2_families_clean_and_mistake_traces_verify() -> None:
    rng = random.Random(6301)
    assert "nat_comm_via_lemma" in TRACK_B_V2_FAMILIES
    assert "list_map_fold_rev" in TRACK_B_V2_FAMILIES

    saw_mid_branch_learn = 0
    for fam in ("nat_comm_via_lemma", "list_map_fold_rev"):
        for _ in range(16):
            sp = sample_track_b_problem(fam, rng)
            for with_mistake in (False, True):
                cmds = build_track_b_trace(sp, rng, with_mistake=with_mistake)
                segs = extract_sft_segments(cmds, rolled_back_weight=0.0, backend="lean")
                assert len(segs) >= 1
                # Count mid-branch LEARN commands (appearing after GOAL ?0)
                goal_idx = next(i for i, c in enumerate(cmds) if c.startswith("GOAL "))
                if any(c.startswith("LEARN ") for c in cmds[goal_idx + 1 :]):
                    saw_mid_branch_learn += 1
    assert saw_mid_branch_learn >= 16, f"Expected mid-branch LEARN traces, saw {saw_mid_branch_learn}"


def test_track_a_v2_wit_eval_and_chained_eval_traces_verify() -> None:
    rng = random.Random(6302)
    saw_wit_probe = 0
    saw_zero_probe = 0
    for _ in range(40):
        sp = sample_problem("unary_bithack", rng)
        cmds = build_trace(
            sp,
            rng,
            with_mistake=True,
            smt_mistake_prob=0.5,
            use_fold_eval=True,
            wit_eval_prob=1.0,
            chained_eval_prob=1.0,
        )
        segs = extract_sft_segments(cmds, rolled_back_weight=0.0, backend="track_a")
        assert len(segs) >= 1
        # Check if witness-driven EVAL (L0 ...) ran between FAIL and BACK
        for i, c in enumerate(cmds):
            if c.startswith("EVAL (L0 ") and i + 1 < len(cmds) and (
                cmds[i + 1] == "BACK @0" or cmds[i + 1].startswith("EVAL (run @0 ")
            ):
                saw_wit_probe += 1
            if c.startswith("EVAL (L0 (bv ") and c.endswith(" N0))"):
                saw_zero_probe += 1
    assert saw_wit_probe >= 10, f"Expected witness-driven EVAL probes, saw {saw_wit_probe}"
    assert saw_zero_probe >= 5, f"Expected EVAL (L0 0) constant probes, saw {saw_zero_probe}"
