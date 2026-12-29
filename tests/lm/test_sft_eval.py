"""CPU-only unit and integration tests for Stage-1 SFT and benchmark evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import tracett_core

from tracett_lm.eval_bench import (
    NEWLINE_ID,
    evaluate_benchmark,
    main as eval_bench_main,
    solve_problem,
)
from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.train.sft import (
    PackedSegmentDataset,
    evaluate_sft,
    main as sft_main,
    masked_cross_entropy,
    train_sft,
)
from tracett_lm.tokens import BOS_ID, EOS_ID, PAD_ID


def _make_synthetic_shard(path: Path, segments: list[tuple[list[int], list[float]]]) -> Path:
    all_tokens: list[int] = []
    all_weights: list[float] = []
    offsets: list[int] = [0]
    for toks, wts in segments:
        assert len(toks) == len(wts)
        all_tokens.extend(toks)
        all_weights.extend(wts)
        offsets.append(len(all_tokens))
    torch.save(
        {
            "tokens": torch.tensor(all_tokens, dtype=torch.uint8),
            "weights": torch.tensor(all_weights, dtype=torch.float32),
            "segment_offsets": torch.tensor(offsets, dtype=torch.int64),
            "meta": {"num_segments": len(segments)},
        },
        path,
    )
    return path


def _build_valid_episode_segment(setup_cmds: list[str], solve_cmds: list[str]) -> tuple[list[int], list[float]]:
    """Replay a real Track-A episode through tracett_core and build one SFT segment."""
    sess = tracett_core.Session()
    for cmd in setup_cmds:
        rep = sess.step_str(cmd)
        assert not rep.startswith("FAIL"), f"setup failed: {cmd} -> {rep}"

    prefix_len = len(sess.snapshot_tokens())
    cmd_spans: list[tuple[int, int]] = []
    for cmd in solve_cmds:
        cmd_start = len(sess.snapshot_tokens())
        toks = list(tracett_core.py_tokenize(cmd))
        rep_toks, rep_str = sess.step_tokens(toks)
        assert not rep_str.startswith("FAIL"), f"solve cmd failed: {cmd} -> {rep_str}"
        # Command tokens + trailing newline in Zone 3
        cmd_spans.append((cmd_start, cmd_start + len(toks) + 1))

    assert sess.succeeded
    full_tokens = list(sess.snapshot_tokens())
    weights = [0.0] * len(full_tokens)
    for start, end in cmd_spans:
        for idx in range(start, min(end, len(weights))):
            weights[idx] = 1.0
    # Supervise <EOS>
    assert full_tokens[-1] == EOS_ID
    weights[-1] = 1.0
    assert prefix_len > 0
    assert full_tokens[0] == BOS_ID
    return full_tokens, weights


def test_packed_segment_dataset_packing_and_padding(tmp_path: Path) -> None:
    seg1 = ([BOS_ID, 21, 50, 14, 29, 14], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])  # len 6
    seg2 = ([BOS_ID, 22, 60, 14, 29, 14, 27, 14], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])  # len 8
    seg3 = ([BOS_ID, 23, 70, 14, 29, 14], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])  # len 6
    # Oversized segment that must be truncated cleanly to block_size + 1 = 17
    seg_long = ([BOS_ID] + [21] * 25, [0.0] + [1.0] * 25)

    shard = _make_synthetic_shard(tmp_path / "shard.pt", [seg1, seg2, seg3, seg_long])
    ds = PackedSegmentDataset(shard, block_size=16)  # seq_len = 17

    assert ds.num_segments == 4
    assert len(ds) >= 2
    assert len(ds) <= 3  # seg_long takes 1 bin; seg2+seg1 (14<=17) pack together; seg3 takes 1 bin

    bos_count = 0
    found_multi_doc_block = False
    for i in range(len(ds)):
        toks, wts = ds[i]
        assert toks.shape == (17,)
        assert wts.shape == (17,)
        assert toks.dtype == torch.long
        assert wts.dtype == torch.float32

        # Every block starts with <BOS> and has weight 0.0 on every <BOS> and <PAD>
        assert int(toks[0].item()) == BOS_ID
        pad_mask = toks == PAD_ID
        if pad_mask.any():
            assert torch.all(wts[pad_mask] == 0.0)
        bos_mask = toks == BOS_ID
        assert torch.all(wts[bos_mask] == 0.0)

        n_bos = int(bos_mask.sum().item())
        bos_count += n_bos
        if n_bos >= 2:
            found_multi_doc_block = True

    assert bos_count == 4
    assert found_multi_doc_block


def test_masked_cross_entropy_exact_zero_grad_and_exact_ce() -> None:
    torch.manual_seed(0)
    B, T, V = 2, 6, 16
    logits = torch.randn(B, T, V, requires_grad=True)
    targets = torch.randint(0, V, (B, T))
    weights = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )

    loss, weighted_sum, weight_total = masked_cross_entropy(logits, targets, weights)

    # Exact match with manual cross-entropy over active (weight == 1.0) positions
    active = weights == 1.0
    expected_ce = F.cross_entropy(logits[active].float(), targets[active], reduction="mean")
    assert torch.isclose(weight_total, active.float().sum(), atol=1e-6)
    assert torch.isclose(loss, expected_ce, atol=1e-6)
    assert torch.isclose(weighted_sum, expected_ce * weight_total, atol=1e-5)

    loss.backward()
    assert logits.grad is not None

    # EXACT zero gradient wrt logits where weights == 0.0
    zero_mask = weights == 0.0
    assert torch.all(logits.grad[zero_mask] == 0.0)
    # Non-zero gradient where weights == 1.0
    assert logits.grad[active].abs().sum().item() > 0.0

    # Verify all-zero weights produce finite 0.0 loss and exact 0.0 gradients
    logits2 = torch.randn(B, T, V, requires_grad=True)
    loss0, wsum0, wtot0 = masked_cross_entropy(logits2, targets, torch.zeros_like(weights))
    assert float(loss0.item()) == 0.0
    assert float(wsum0.item()) == 0.0
    assert float(wtot0.item()) == 0.0
    loss0.backward()
    assert logits2.grad is not None
    assert torch.all(logits2.grad == 0.0)


def test_train_sft_end_to_end_cpu_and_checkpoint_reload(tmp_path: Path) -> None:
    torch.manual_seed(7)
    setup_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N0)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))",
    ]
    solve_cmds = [
        "STEP @0 : (Code BV32 BV32) := (c_var N0)",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    seg = _build_valid_episode_segment(setup_cmds, solve_cmds)
    train_shard = _make_synthetic_shard(tmp_path / "train.pt", [seg] * 8)
    val_shard = _make_synthetic_shard(tmp_path / "val.pt", [seg] * 2)

    block_size = 160
    train_ds = PackedSegmentDataset(train_shard, block_size=block_size)
    val_ds = PackedSegmentDataset(val_shard, block_size=block_size)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    cfg = ModelConfig.preset("tiny_test")
    model = TraceTTLM(cfg)
    init_eval = evaluate_sft(model, val_loader, "cpu", torch.float32, False)
    assert init_eval["masked_tokens"] > 0

    ckpt_path = tmp_path / "tiny_best.pt"
    summary = train_sft(
        model,
        train_loader,
        val_loader,
        epochs=6,
        grad_accum_steps=1,
        max_lr=5e-3,
        muon_lr=5e-3,
        warmup_steps=2,
        eval_interval=3,
        log_interval=3,
        max_steps=8,
        checkpoint_path=ckpt_path,
        device="cpu",
        use_compile=False,
    )

    assert ckpt_path.exists()
    assert summary["final_step"] == 8
    assert summary["best_val_loss"] < init_eval["val_loss"]
    assert summary["best_val_ppl"] < init_eval["val_ppl"]

    # Reload checkpoint and confirm exact state parity
    reloaded, ckpt = load_checkpoint(ckpt_path, device="cpu")
    assert ckpt["model_config"]["d_model"] == cfg.d_model
    assert ckpt["model_config"]["n_layers"] == cfg.n_layers
    assert ckpt["step"] > 0
    reloaded_eval = evaluate_sft(reloaded, val_loader, "cpu", torch.float32, False)
    assert reloaded_eval["val_loss"] == pytest.approx(summary["best_val_loss"], rel=1e-5, abs=1e-5)


def test_solve_problem_and_evaluate_benchmark_cpu(tmp_path: Path) -> None:
    torch.manual_seed(123)
    setup_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N0)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))",
    ]
    solve_cmds = [
        "STEP @0 : (Code BV32 BV32) := (c_var N0)",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    seg = _build_valid_episode_segment(setup_cmds, solve_cmds)
    train_shard = _make_synthetic_shard(tmp_path / "train.pt", [seg] * 6)
    train_ds = PackedSegmentDataset(train_shard, block_size=160)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=False)

    cfg = ModelConfig.preset("tiny_test")
    model = TraceTTLM(cfg)

    # Brief CPU SFT so tiny_test emits complete masked commands cleanly
    train_sft(
        model,
        train_loader,
        None,
        epochs=15,
        grad_accum_steps=1,
        max_lr=8e-3,
        muon_lr=8e-3,
        warmup_steps=2,
        eval_interval=50,
        log_interval=50,
        max_steps=25,
        checkpoint_path=tmp_path / "rollout_ckpt.pt",
        device="cpu",
        use_compile=False,
    )

    ep = solve_problem(
        model,
        setup_cmds,
        device="cpu",
        max_turns=10,
        max_cmd_tokens=80,
        temperature=0.0,
        use_mask=True,
        seed=0,
    )
    assert ep["e_term_count"] == 0
    assert ep["turns"] >= 1
    assert isinstance(ep["succeeded"], bool)
    assert isinstance(ep["had_fail"], bool)
    assert isinstance(ep["had_back"], bool)
    assert isinstance(ep["recovered_after_back"], bool)
    assert "<BOS>" in ep["final_snapshot"]

    # Evaluate benchmark JSONL across 2 families with k=2
    eval_file = tmp_path / "eval_problems.jsonl"
    problems = [
        {
            "id": "p0",
            "family": "unary_bv",
            "setup_cmds": setup_cmds,
            "gold_cmds": solve_cmds,
        },
        {
            "id": "p1",
            "family": "cross_width",
            "setup_cmds": [
                "LEARN L0 : (-> BV16 BV32) := (lam BV16 (zext BV32 ^0))",
                "GOAL ?0 : (sig (Code BV16 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
            ],
            "gold_cmds": [
                "STEP @0 : (Code BV16 BV32) := (c_op zext BV32 (c_var N0))",
                "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "CALL ?1 := O_SMT",
                "TRY ?2 := decide",
                "QED",
            ],
        },
    ]
    with eval_file.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p) + "\n")

    bench = evaluate_benchmark(
        model,
        eval_file,
        device="cpu",
        k=2,
        temperature=0.2,
        top_p=0.9,
        use_mask=True,
        max_turns=6,
        max_cmd_tokens=64,
        seed=42,
    )
    assert bench["num_problems"] == 2
    assert bench["k"] == 2
    assert bench["total_e_term"] == 0
    assert bench["e_term_rate"] == 0.0
    assert 0.0 <= bench["pass@1"] <= 1.0
    assert 0.0 <= bench["pass@k"] <= 1.0
    assert bench["pass@k"] >= bench["pass@1"]
    assert set(bench["per_family"].keys()) == {"unary_bv", "cross_width"}
    assert bench["per_family"]["unary_bv"]["num_problems"] == 1
    assert bench["per_family"]["cross_width"]["num_problems"] == 1


class _ScriptedPolicyModel(torch.nn.Module):
    """Minimal scripted policy implementing TraceTTLM's cached forward interface."""

    def __init__(self, script_cmds: list[str]) -> None:
        super().__init__()
        self.config = ModelConfig.preset("tiny_test")
        self._cmd_seqs = [list(tracett_core.py_tokenize(c)) + [NEWLINE_ID] for c in script_cmds]
        self._turn = -1
        self._pos = 0

    def forward(
        self,
        tokens: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        B, T = tokens.shape
        if kv_cache is None:
            self._turn += 1
            self._pos = 0
        else:
            self._pos += 1

        seq = self._cmd_seqs[min(self._turn, len(self._cmd_seqs) - 1)]
        target_tok = seq[min(self._pos, len(seq) - 1)]
        logits = torch.full((B, T, self.config.vocab_size), -20.0, device=tokens.device)
        logits[:, -1, target_tok] = 20.0

        if use_cache:
            dummy_kv = [(torch.zeros(1, 1, 1, 1, device=tokens.device), torch.zeros(1, 1, 1, 1, device=tokens.device))]
            return logits, dummy_kv
        return logits


def test_solve_problem_tracks_fail_back_recovery_and_benchmark_metrics(tmp_path: Path) -> None:
    setup_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))",
    ]
    # Spec Example 6.1: mistake -> O_FUZZ FAIL -> BACK @0 -> fix -> O_SMT -> decide -> QED
    script_cmds = [
        "STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL _ := O_FUZZ ?1",
        "BACK @0",
        "STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))))",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]

    ep = solve_problem(
        _ScriptedPolicyModel(script_cmds),  # type: ignore[arg-type]
        setup_cmds,
        device="cpu",
        max_turns=16,
        max_cmd_tokens=160,
        temperature=0.0,
        use_mask=True,
        seed=0,
    )
    assert ep["succeeded"] is True
    assert ep["turns"] == 9
    assert ep["had_fail"] is True
    assert ep["had_back"] is True
    assert ep["back_count"] == 1
    assert ep["recovered_after_back"] is True
    assert ep["e_term_count"] == 0

    eval_file = tmp_path / "eval_6_1.jsonl"
    eval_file.write_text(
        json.dumps({"id": "ex61", "family": "relu_bv32", "setup_cmds": setup_cmds, "gold_cmds": script_cmds}) + "\n",
        encoding="utf-8",
    )
    bench = evaluate_benchmark(
        _ScriptedPolicyModel(script_cmds),  # type: ignore[arg-type]
        eval_file,
        device="cpu",
        k=1,
        temperature=0.0,
        use_mask=True,
        max_turns=16,
    )
    assert bench["pass@1"] == pytest.approx(1.0)
    assert bench["pass@k"] == pytest.approx(1.0)
    assert bench["e_term_rate"] == pytest.approx(0.0)
    assert bench["back_count"] == 1
    assert bench["back_recovery_rate"] == pytest.approx(1.0)
    assert bench["avg_turns_solved"] == pytest.approx(9.0)
    assert bench["per_family"]["relu_bv32"]["pass@1"] == pytest.approx(1.0)


def test_cli_entrypoints_cpu_smoke(tmp_path: Path) -> None:
    setup_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add ^0 (bv BV32 N0)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))",
    ]
    solve_cmds = [
        "STEP @0 : (Code BV32 BV32) := (c_var N0)",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    seg = _build_valid_episode_segment(setup_cmds, solve_cmds)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _make_synthetic_shard(data_dir / "train.pt", [seg] * 4)
    _make_synthetic_shard(data_dir / "val.pt", [seg] * 2)

    ckpt_path = tmp_path / "cli_ckpt.pt"
    sft_main(
        [
            "--data-dir",
            str(data_dir),
            "--out",
            str(ckpt_path),
            "--arch",
            "tiny_test",
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--block-size",
            "160",
            "--max-steps",
            "3",
            "--eval-interval",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert ckpt_path.exists()

    eval_file = data_dir / "eval_problems.jsonl"
    eval_file.write_text(
        json.dumps({"id": "cli0", "family": "unary_bv", "setup_cmds": setup_cmds, "gold_cmds": solve_cmds}) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "eval_report.json"
    eval_bench_main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--eval-file",
            str(eval_file),
            "--k",
            "1",
            "--temperature",
            "0.0",
            "--max-turns",
            "4",
            "--max-cmd-tokens",
            "48",
            "--device",
            "cpu",
            "--out-json",
            str(out_json),
        ]
    )
    assert out_json.exists()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["num_problems"] == 1
    assert "per_family" in report

