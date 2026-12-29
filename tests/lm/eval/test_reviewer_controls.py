"""CPU unit test for Phase 6.2b unmasked (`use_mask=False`) evaluation path."""

from __future__ import annotations

import torch

from tracett_lm.eval.runner import evaluate_policy_batched
from tracett_lm.model import ModelConfig, TraceTTLM


def test_unmasked_evaluate_policy_batched_handles_invalid_bytes_safely() -> None:
    torch.manual_seed(62)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)

    probs = [
        {
            "id": "unm_ta_0",
            "family": "unary_bithack",
            "setup_cmds": [
                "LEARN L0 : (-> BV8 BV8) := (lam BV8 (add ^0 (bv BV8 N0)))",
                "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
            ],
        }
    ]
    rep = evaluate_policy_batched(
        model,
        probs,
        k=1,
        temperature=0.0,
        use_mask=False,
        max_turns=2,
        max_cmd_tokens=16,
        batch_problems=1,
        device="cpu",
        seed=42,
        return_outcomes=True,
        backend="track_a",
    )
    assert rep["num_problems"] == 1
    assert len(rep["problem_outcomes"]) == 1
