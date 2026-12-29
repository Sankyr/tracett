"""CPU unit tests for Milestone 5 Phase 5.3 Track-B procedural datagen, WitPolicy shards, and Lean rollouts."""

from __future__ import annotations

from pathlib import Path
import random

import pytest
import torch
import tracett_core

from tracett_lm.eval.runner import evaluate_policy_batched
from tracett_lm.data.segmenter import extract_sft_segments
from tracett_lm.tokens import WIT_ID as TOK_WIT
from tracett_lm.data.track_b import (
    TRACK_B_FAMILIES,
    TRACK_B_OOD_TEMPLATES,
    build_track_b_forced_recovery_problems,
    build_track_b_trace,
    generate_track_b_dataset,
    sample_track_b_ood_problem,
    sample_track_b_problem,
)
from tracett_lm.model import ModelConfig, TraceTTLM


@pytest.mark.parametrize("family", TRACK_B_FAMILIES)
def test_track_b_all_four_families_clean_and_mistake_replay(family: str) -> None:
    rng = random.Random(503 + TRACK_B_FAMILIES.index(family))
    saw_mistake = False
    for _ in range(16):
        spec = sample_track_b_problem(family, rng)
        clean_cmds = build_track_b_trace(spec, rng, with_mistake=False)
        segs = extract_sft_segments(clean_cmds, rolled_back_weight=0.0, backend="lean")
        assert len(segs) >= 1
        assert sum(sum(1 for w in wts if w > 0.0) for _, wts in segs) > 0

        if spec.mistake_traces:
            saw_mistake = True
            mistake_cmds = build_track_b_trace(spec, rng, with_mistake=True)
            msegs = extract_sft_segments(mistake_cmds, rolled_back_weight=0.0, backend="lean")
            assert len(msegs) >= 1
    assert saw_mistake, f"Expected at least one mistake trace in {family}"


@pytest.mark.parametrize("template", TRACK_B_OOD_TEMPLATES)
def test_track_b_all_six_ood_templates_verify(template: str) -> None:
    rng = random.Random(900 + TRACK_B_OOD_TEMPLATES.index(template))
    for _ in range(4):
        spec = sample_track_b_ood_problem(rng, template)
        segs = extract_sft_segments(spec.setup_cmds + spec.gold_cmds, rolled_back_weight=0.0, backend="lean")
        assert len(segs) >= 1


def test_track_b_generate_dataset_disjoint_and_wit_policies(tmp_path: Path) -> None:
    summary_all = generate_track_b_dataset(
        out_dir=tmp_path / "all",
        n_train=24,
        n_val=8,
        n_eval=12,
        n_ood_eval=12,
        seed=503,
        mistake_prob=0.65,
        wit_policy="all",
        workers=4,
    )
    summary_l1 = generate_track_b_dataset(
        out_dir=tmp_path / "latest1",
        n_train=24,
        n_val=8,
        n_eval=12,
        n_ood_eval=0,
        seed=503,
        mistake_prob=0.65,
        wit_policy="latest_1",
        workers=4,
    )
    summary_none = generate_track_b_dataset(
        out_dir=tmp_path / "none",
        n_train=24,
        n_val=8,
        n_eval=12,
        n_ood_eval=0,
        seed=503,
        mistake_prob=0.65,
        wit_policy="none",
        workers=4,
    )
    summary_fc = generate_track_b_dataset(
        out_dir=tmp_path / "flat",
        n_train=24,
        n_val=8,
        n_eval=12,
        n_ood_eval=0,
        seed=503,
        mistake_prob=0.65,
        trace_format="flat_cot",
        workers=4,
    )

    assert summary_all["train"]["num_problems"] == 24
    assert summary_all["eval"]["num_problems"] == 12
    assert summary_all["ood_eval"]["num_problems"] == 12
    # Exact target-token parity across all WIT policies and flat_cot!
    pos_all = summary_all["train"]["positive_weight_tokens"]
    assert summary_l1["train"]["positive_weight_tokens"] == pos_all
    assert summary_none["train"]["positive_weight_tokens"] == pos_all
    assert summary_fc["train"]["positive_weight_tokens"] == pos_all

    # Verify wit_policy='none' contains zero TOK_WIT tokens
    sh_none = torch.load(tmp_path / "none" / "train.pt", map_location="cpu", weights_only=False)
    assert int((sh_none["tokens"] == TOK_WIT).sum().item()) == 0
    sh_all = torch.load(tmp_path / "all" / "train.pt", map_location="cpu", weights_only=False)
    assert int((sh_all["tokens"] == TOK_WIT).sum().item()) > 0


def test_track_b_forced_recovery_and_batched_rollout_smoke_cpu(tmp_path: Path) -> None:
    summary = generate_track_b_dataset(
        out_dir=tmp_path / "tb",
        n_train=8,
        n_val=4,
        n_eval=16,
        n_ood_eval=0,
        seed=777,
        workers=4,
    )
    eval_path = Path(summary["eval"]["path"])
    import json

    eval_probs = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
    forced = build_track_b_forced_recovery_problems(eval_probs, n_failures=1, max_per_family=2)
    assert len(forced) >= 4

    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)
    rep = evaluate_policy_batched(
        model,
        forced[:4],
        k=1,
        temperature=0.0,
        max_turns=4,
        max_cmd_tokens=32,
        batch_problems=4,
        device="cpu",
        seed=42,
        backend="lean",
        wit_policy="latest_1",
    )
    assert rep["num_problems"] == 4


def test_lean_strict_app_argument_typecheck() -> None:
    """Ill-typed function applications in `TRY` must fail eagerly with `FAIL E_TYPE` (not slip to `QED`)."""
    sess = tracett_core.Session(backend="lean", max_turns=32)
    setup = (
        "GOAL ?0 : (pi Prop (pi Prop (pi Prop (pi Prop (pi Prop "
        "(-> (-> ^3 ^0) (-> (-> ^4 ^3) (-> (And ^4 ^1) (And ^0 ^1)))))))))"
    )
    assert sess.step_str(setup).startswith("OK")
    for _ in range(8):
        assert sess.step_str("INTRO").startswith("OK")
    assert sess.step_str("IND $7").startswith("OK")
    # $5 : $1 -> $4, $6 : $0 -> $1, $8 : $0, $9 : $3. Swapping $5/$6 is ill-typed!
    bad_rep = sess.step_str("TRY ?9 := (pair ($6 ($5 $8)) $9)")
    assert bad_rep == "FAIL E_TYPE", f"Expected eager FAIL E_TYPE, got: {bad_rep}"
    # The hole must still be open so the model can immediately fix the order and QED!
    assert sess.step_str("TRY ?9 := (pair ($5 ($6 $8)) $9)").startswith("OK")
    assert sess.step_str("QED") == "OK"
    assert sess.succeeded


def test_wit_policy_latest_1_prunes_diagnostic_wits() -> None:
    """`WitPolicy::Latest(1)` keeps only the latest `WIT` across diagnostic `FAIL E_TEST WIT` turns."""
    setup = [
        "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (Eq _ ^0 (add ^1 (int N1))) (Eq _ ^0 (int N0)))))",
        "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))",
    ]
    bad_cmds = [
        "INTRO",
        "INTRO",
        "CALL _ := O_SMT (pi Int (pi Int (-> (Eq _ ^1 (int <14>)) (-> (L0 ^1 ^0) (Eq _ ^0 (int <14>))))))",
        "CALL _ := O_SMT (pi Int (pi Int (-> (Eq _ ^1 (int <1B>)) (-> (L0 ^1 ^0) (Eq _ ^0 (int <1B>))))))",
        "CALL _ := O_SMT (pi Int (pi Int (-> (Eq _ ^1 (int <22>)) (-> (L0 ^1 ^0) (Eq _ ^0 (int <22>))))))",
    ]
    snaps: dict[str, str] = {}
    for pol in ("all", "latest_1", "none"):
        sess = tracett_core.Session(backend="lean", wit_policy=pol, max_turns=32)
        for c in setup + bad_cmds:
            sess.step_str(c)
        snaps[pol] = sess.snapshot_text()

    assert snaps["all"].count("WIT [") == 3
    assert snaps["latest_1"].count("WIT [") == 1
    assert snaps["none"].count("WIT [") == 0
    assert "<22>" in snaps["latest_1"].split("WIT [")[-1]

