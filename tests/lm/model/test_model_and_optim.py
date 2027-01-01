"""CPU-only unit tests for tracett_lm.model and tracett_lm.optim."""

from __future__ import annotations

from dataclasses import asdict
import math

import pytest
import torch
import torch.nn.functional as F

from tracett_lm.model import (
    ModelConfig,
    TraceTTLM,
    build_doc_positions_and_mask,
)
from tracett_lm.model.optim import (
    FastMuon,
    split_muon_and_adamw_params,
    wsd_lr_scale,
)


def test_preset_parameter_counts() -> None:
    cfg_12l = ModelConfig.preset("12l_256d")
    model_12l = TraceTTLM(cfg_12l)
    n_12l = model_12l.count_parameters()
    assert 9_000_000 <= n_12l <= 10_500_000, f"12l_256d param count out of range: {n_12l:,}"

    cfg_8l = ModelConfig.preset("8l_320d")
    model_8l = TraceTTLM(cfg_8l)
    n_8l = model_8l.count_parameters()
    assert 9_000_000 <= n_8l <= 10_800_000, f"8l_320d param count out of range: {n_8l:,}"

    cfg_3m = ModelConfig.preset("8l_160d")
    cfg_3m.use_mudd = False
    cfg_3m.use_xsa = False
    n_3m = TraceTTLM(cfg_3m).count_parameters()
    assert 2_700_000 <= n_3m <= 3_300_000, f"8l_160d plain param count out of range: {n_3m:,}"

    cfg_28m = ModelConfig.preset("16l_384d")
    cfg_28m.use_mudd = False
    cfg_28m.use_xsa = False
    n_28m = TraceTTLM(cfg_28m).count_parameters()
    assert 26_000_000 <= n_28m <= 31_000_000, f"16l_384d plain param count out of range: {n_28m:,}"

    # Verify ModelConfig round-trips cleanly through dataclasses.asdict
    assert ModelConfig(**asdict(cfg_12l)) == cfg_12l
    assert ModelConfig(**asdict(cfg_8l)) == cfg_8l
    assert ModelConfig(**asdict(cfg_3m)) == cfg_3m
    assert ModelConfig(**asdict(cfg_28m)) == cfg_28m

    with pytest.raises(ValueError, match="Unknown ModelConfig preset"):
        ModelConfig.preset("nonexistent_preset")


@pytest.mark.parametrize("preset_name", ["8l_160d", "16l_384d"])
def test_scaling_presets_forward_backward_and_kv_cache_parity_cpu(preset_name: str) -> None:
    """Fast CPU forward, backward, and incremental KV-cache parity check for Phase 6.4 presets."""
    torch.manual_seed(64)
    cfg = ModelConfig.preset(preset_name)
    cfg.use_mudd = False
    cfg.use_xsa = False
    model = TraceTTLM(cfg)

    # Forward + backward smoke on short sequence
    tokens = torch.randint(0, cfg.vocab_size, (1, 10), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (1, 10), dtype=torch.long)
    logits = model(tokens)
    assert logits.shape == (1, 10, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    # Exact KV-cache parity (prefill + token-by-token)
    model.eval()
    with torch.no_grad():
        full_logits = model(tokens)
        prefill_logits, cache = model(tokens[:, :6], use_cache=True)
        step_list = [prefill_logits]
        for t in range(6, 10):
            sl, cache = model(tokens[:, t : t + 1], kv_cache=cache, use_cache=True)
            step_list.append(sl)
        cached_logits = torch.cat(step_list, dim=1)
        max_diff = (cached_logits - full_logits).abs().max().item()
        assert max_diff < 1e-4, f"{preset_name} KV-cache parity failed: max_diff={max_diff}"


@pytest.mark.parametrize("use_mudd", [True, False])
@pytest.mark.parametrize("use_xsa", [True, False])
@pytest.mark.parametrize("chunk_matrices", [False, True])
def test_forward_backward_cpu(
    use_mudd: bool,
    use_xsa: bool,
    chunk_matrices: bool,
) -> None:
    torch.manual_seed(42)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = use_mudd
    cfg.use_xsa = use_xsa
    cfg.chunk_matrices = chunk_matrices

    model = TraceTTLM(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)

    logits = model(tokens)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


@pytest.mark.parametrize("use_mudd", [True, False])
def test_packed_doc_mask_isolation(use_mudd: bool) -> None:
    """Mutating tokens in doc 2 must NOT change logits of doc 1 (max_diff == 0)."""
    torch.manual_seed(123)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = use_mudd
    model = TraceTTLM(cfg)
    model.eval()

    bos_id = 1
    # Sequence of length 16: doc 1 is [0:7], doc 2 is [7:16]
    seq_a = torch.tensor(
        [
            [bos_id, 10, 20, 30, 40, 50, 60, bos_id, 70, 80, 90, 100, 110, 120, 130, 140],
            [bos_id, 5, 6, 7, 8, 9, 11, bos_id, 12, 13, 14, 15, 16, 17, 18, 19],
        ],
        dtype=torch.long,
    )
    seq_b = seq_a.clone()
    # Mutate all non-BOS tokens in doc 2
    seq_b[:, 8:] = torch.tensor(
        [
            [200, 201, 202, 203, 204, 205, 206, 207],
            [210, 211, 212, 213, 214, 215, 216, 217],
        ],
        dtype=torch.long,
    )

    pos_a, mask_a = build_doc_positions_and_mask(seq_a, bos_id=bos_id)
    pos_b, mask_b = build_doc_positions_and_mask(seq_b, bos_id=bos_id)

    expected_pos = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert torch.equal(pos_a[0], expected_pos)
    assert torch.equal(pos_b[0], expected_pos)
    assert torch.equal(mask_a, mask_b)

    with torch.no_grad():
        logits_a = model(seq_a, position_ids=pos_a, attn_mask=mask_a)
        logits_b = model(seq_b, position_ids=pos_b, attn_mask=mask_b)

    doc1_diff = (logits_a[:, :7, :] - logits_b[:, :7, :]).abs().max().item()
    doc2_diff = (logits_a[:, 8:, :] - logits_b[:, 8:, :]).abs().max().item()
    assert doc1_diff == 0.0, f"Doc 2 leaked into doc 1 logits: max_diff={doc1_diff}"
    assert doc2_diff > 0.0, "Doc 2 mutation should change doc 2 logits"


@pytest.mark.parametrize("use_mudd", [True, False])
@pytest.mark.parametrize("use_xsa", [True, False])
def test_kv_cache_exact_parity(use_mudd: bool, use_xsa: bool) -> None:
    """Prefill + incremental token-by-token AND multi-token cached decoding matches full forward."""
    torch.manual_seed(7)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = use_mudd
    cfg.use_xsa = use_xsa
    model = TraceTTLM(cfg)
    model.eval()

    B, T_total = 2, 18
    T_prefill = 10
    tokens = torch.randint(0, cfg.vocab_size, (B, T_total), dtype=torch.long)

    with torch.no_grad():
        full_logits = model(tokens)

        # 1. Prefill + token-by-token (T_new == 1) decoding
        prefill_logits, cache = model(tokens[:, :T_prefill], use_cache=True)
        assert isinstance(cache, list) and len(cache) == cfg.n_layers
        assert prefill_logits.shape == (B, T_prefill, cfg.vocab_size)
        assert (prefill_logits - full_logits[:, :T_prefill, :]).abs().max().item() < 1e-4

        step_logits_list = [prefill_logits]
        for t in range(T_prefill, T_total):
            step_logits, cache = model(
                tokens[:, t : t + 1], kv_cache=cache, use_cache=True
            )
            assert step_logits.shape == (B, 1, cfg.vocab_size)
            step_logits_list.append(step_logits)

        cached_logits = torch.cat(step_logits_list, dim=1)
        max_diff_1 = (cached_logits - full_logits).abs().max().item()
        assert max_diff_1 < 1e-4, f"KV cache 1-token parity failed: max_diff={max_diff_1}"

        # 2. Prefill + multi-token chunk (T_new > 1) cached continuation
        _, cache_chunk = model(tokens[:, :T_prefill], use_cache=True)
        chunk_logits, cache_chunk = model(
            tokens[:, T_prefill:], kv_cache=cache_chunk, use_cache=True
        )
        assert cache_chunk[0][0].shape[2] == T_total
        max_diff_chunk = (chunk_logits - full_logits[:, T_prefill:, :]).abs().max().item()
        assert max_diff_chunk < 1e-4, f"KV cache chunk parity failed: max_diff={max_diff_chunk}"


def test_split_params_and_cpu_fastmuon_adamw_step() -> None:
    torch.manual_seed(99)
    cfg = ModelConfig.preset("tiny_test")
    cfg.use_mudd = True
    model = TraceTTLM(cfg)

    muon_params, adamw_decay, adamw_nodecay = split_muon_and_adamw_params(model)

    # Disjointness and completeness
    muon_ids = {id(p) for p in muon_params}
    decay_ids = {id(p) for p in adamw_decay}
    nodecay_ids = {id(p) for p in adamw_nodecay}
    all_ids = {id(p) for p in model.parameters() if p.requires_grad}

    assert muon_ids.isdisjoint(decay_ids)
    assert muon_ids.isdisjoint(nodecay_ids)
    assert decay_ids.isdisjoint(nodecay_ids)
    assert (muon_ids | decay_ids | nodecay_ids) == all_ids

    assert len(muon_params) > 0
    assert len(adamw_decay) > 0
    assert len(adamw_nodecay) > 0
    assert id(model.w_embed.weight) in nodecay_ids
    assert all(p.ndim == 2 for p in muon_params)

    opt_muon = FastMuon(
        muon_params,
        lr=1e-2,
        weight_decay=0.06,
        momentum=0.85,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )
    opt_adamw = torch.optim.AdamW(
        [
            {"params": adamw_decay, "weight_decay": 0.02},
            {"params": adamw_nodecay, "weight_decay": 0.0},
        ],
        lr=1e-2,
        betas=(0.9, 0.95),
    )

    before_by_id = {id(p): p.detach().clone() for p in model.parameters()}

    tokens = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)

    # Step 1: verify finite gradients and all Muon + AdamW-decay params update
    logits = model(tokens)
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss.backward()

    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    opt_muon.step()
    opt_adamw.step()
    opt_muon.zero_grad(set_to_none=True)
    opt_adamw.zero_grad(set_to_none=True)

    for p in muon_params:
        assert torch.isfinite(p).all()
        assert not torch.equal(before_by_id[id(p)], p), "Muon param did not update on step 1"

    # Step 2: once MUDD w2 is non-zero, MUDD norm gains also receive non-zero gradients
    logits2 = model(tokens)
    loss2 = F.cross_entropy(logits2.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss2.backward()

    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    opt_muon.step()
    opt_adamw.step()
    opt_muon.zero_grad(set_to_none=True)
    opt_adamw.zero_grad(set_to_none=True)

    for name, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight after step 2: {name}"
        assert not torch.equal(before_by_id[id(p)], p), f"Parameter did not update: {name}"


@pytest.mark.parametrize("adjust_lr_fn", [None, "original", "match_rms_adamw", "spectral_unclamped"])
def test_fastmuon_shapes_and_lr_modes(adjust_lr_fn: str | None) -> None:
    torch.manual_seed(0)
    tall = torch.nn.Parameter(torch.randn(32, 12))
    wide = torch.nn.Parameter(torch.randn(12, 32))
    square = torch.nn.Parameter(torch.randn(16, 16))
    opt = FastMuon([tall, wide, square], lr=1e-2, adjust_lr_fn=adjust_lr_fn)

    for p in (tall, wide, square):
        p.grad = torch.randn_like(p)
    before = [p.detach().clone() for p in (tall, wide, square)]
    opt.step()

    for p0, p1 in zip(before, (tall, wide, square), strict=True):
        assert torch.isfinite(p1).all()
        assert not torch.equal(p0, p1)


def test_wsd_lr_scale() -> None:
    total_steps = 100
    warmup_steps = 10

    assert math.isclose(wsd_lr_scale(0, total_steps, warmup_steps), 0.1)
    assert math.isclose(wsd_lr_scale(4, total_steps, warmup_steps), 0.5)
    assert math.isclose(wsd_lr_scale(9, total_steps, warmup_steps), 1.0)
    assert math.isclose(wsd_lr_scale(10, total_steps, warmup_steps), 1.0)
    assert math.isclose(wsd_lr_scale(74, total_steps, warmup_steps), 1.0)
    assert math.isclose(wsd_lr_scale(75, total_steps, warmup_steps), 1.0)
    assert math.isclose(
        wsd_lr_scale(85, total_steps, warmup_steps), 1.0 - math.sqrt(10 / 25)
    )
    assert math.isclose(wsd_lr_scale(100, total_steps, warmup_steps), 0.0)
    assert math.isclose(wsd_lr_scale(120, total_steps, warmup_steps), 0.0)


def test_looped_1p_4r_1c_384d_preset_params_and_roundtrip() -> None:
    cfg = ModelConfig.preset("looped_1p_4r_1c_384d")
    assert cfg.use_mudd is False
    assert cfg.use_xsa is False
    assert cfg.n_prelude_layers == 1
    assert cfg.n_core_layers == 4
    assert cfg.n_coda_layers == 1
    assert cfg.num_loops == 4
    assert ModelConfig(**asdict(cfg)) == cfg

    model = TraceTTLM(cfg)
    n_params = model.count_parameters()
    assert 10_400_000 <= n_params <= 11_100_000, f"Unexpected looped param count: {n_params:,}"
    assert model.is_looped is True
    assert model.effective_layers() == 18
    assert model.effective_layers(2) == 10
    assert model.effective_layers(6) == 26
    assert model.effective_layers(8) == 34

    # Verify parameter partitioning includes loop_inj_proj in Muon and loop_inj_norm in AdamW nodecay
    muon_params, adamw_decay, adamw_nodecay = split_muon_and_adamw_params(model)
    assert model.loop_inj_proj is not None and model.loop_inj_norm is not None
    assert id(model.loop_inj_proj.weight) in {id(p) for p in muon_params}
    assert id(model.loop_inj_norm.weight) in {id(p) for p in adamw_nodecay}
    assert len(adamw_decay) == 0


def test_looped_forward_backward_grad_checkpoint_parity_and_doc_mask() -> None:
    torch.manual_seed(72)
    cfg = ModelConfig.preset("looped_tiny_test")
    m_plain = TraceTTLM(cfg)
    m_ckpt = TraceTTLM(cfg)
    m_ckpt.load_state_dict(m_plain.state_dict())
    m_ckpt.set_gradient_checkpointing(True)

    tokens = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    pos, mask = build_doc_positions_and_mask(tokens, bos_id=1)

    for R in (2, 4):
        m_plain.zero_grad(set_to_none=True)
        m_ckpt.zero_grad(set_to_none=True)
        logits_a = m_plain(tokens, position_ids=pos, attn_mask=mask, num_loops=R)
        logits_b = m_ckpt(tokens, position_ids=pos, attn_mask=mask, num_loops=R)
        assert (logits_a - logits_b).abs().max().item() < 1e-5

        F.cross_entropy(logits_a.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
        F.cross_entropy(logits_b.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
        for (na, pa), (_, pb) in zip(m_plain.named_parameters(), m_ckpt.named_parameters(), strict=True):
            assert pa.grad is not None and pb.grad is not None, f"Missing grad for {na}"
            diff = (pa.grad - pb.grad).abs().max().item()
            assert diff < 1e-5, f"Grad checkpoint mismatch on {na} (R={R}): max_diff={diff}"

    # Verify strict packed-document causal isolation across loops
    m_plain.eval()
    seq_a = torch.tensor(
        [[1, 10, 20, 30, 40, 50, 1, 70, 80, 90, 100, 110]], dtype=torch.long
    )
    seq_b = seq_a.clone()
    seq_b[:, 7:] = torch.tensor([[200, 201, 202, 203, 204]], dtype=torch.long)
    pa, ma = build_doc_positions_and_mask(seq_a, bos_id=1)
    pb, mb = build_doc_positions_and_mask(seq_b, bos_id=1)
    with torch.no_grad():
        la = m_plain(seq_a, position_ids=pa, attn_mask=ma, num_loops=4)
        lb = m_plain(seq_b, position_ids=pb, attn_mask=mb, num_loops=4)
    assert (la[:, :6, :] - lb[:, :6, :]).abs().max().item() == 0.0
    assert (la[:, 7:, :] - lb[:, 7:, :]).abs().max().item() > 0.0


@pytest.mark.parametrize("num_loops", [2, 4, 6])
def test_looped_kv_cache_per_loop_exact_parity_and_shared_last_smoke(num_loops: int) -> None:
    """Verify exact per_loop KV-cache parity (max_diff < 1e-4) and shared_last cache shapes."""
    torch.manual_seed(17)
    cfg = ModelConfig.preset("looped_tiny_test")
    model = TraceTTLM(cfg)
    model.eval()

    B, T_total, T_prefill = 2, 16, 9
    tokens = torch.randint(0, cfg.vocab_size, (B, T_total), dtype=torch.long)

    with torch.no_grad():
        full_logits = model(tokens, num_loops=num_loops)

        # 1. per_loop KV cache: exact 1-token and chunk parity
        pre_logits, cache = model(
            tokens[:, :T_prefill], use_cache=True, num_loops=num_loops, kv_cache_mode="per_loop"
        )
        assert len(cache) == model.effective_layers(num_loops)
        assert (pre_logits - full_logits[:, :T_prefill, :]).abs().max().item() < 1e-4

        step_list = [pre_logits]
        for t in range(T_prefill, T_total):
            sl, cache = model(
                tokens[:, t : t + 1],
                kv_cache=cache,
                use_cache=True,
                num_loops=num_loops,
                kv_cache_mode="per_loop",
            )
            step_list.append(sl)
        cached_logits = torch.cat(step_list, dim=1)
        max_diff = (cached_logits - full_logits).abs().max().item()
        assert max_diff < 1e-4, f"Looped per_loop KV parity failed (R={num_loops}): {max_diff}"

        # Chunk continuation parity
        _, chunk_cache = model(
            tokens[:, :T_prefill], use_cache=True, num_loops=num_loops, kv_cache_mode="per_loop"
        )
        chunk_logits, chunk_cache = model(
            tokens[:, T_prefill:],
            kv_cache=chunk_cache,
            use_cache=True,
            num_loops=num_loops,
            kv_cache_mode="per_loop",
        )
        assert (chunk_logits - full_logits[:, T_prefill:, :]).abs().max().item() < 1e-4

        # 2. shared_last KV cache: constant O(n_prelude + n_core + n_coda) layers
        s_pre, s_cache = model(
            tokens[:, :T_prefill], use_cache=True, num_loops=num_loops, kv_cache_mode="shared_last"
        )
        expected_shared = cfg.n_prelude_layers + cfg.n_core_layers + cfg.n_coda_layers
        assert len(s_cache) == expected_shared
        assert (s_pre - full_logits[:, :T_prefill, :]).abs().max().item() < 1e-4
        s_step, s_cache = model(
            tokens[:, T_prefill : T_prefill + 1],
            kv_cache=s_cache,
            use_cache=True,
            num_loops=num_loops,
            kv_cache_mode="shared_last",
        )
        assert s_step.shape == (B, 1, cfg.vocab_size) and torch.isfinite(s_step).all()

    # Exact parity for shared_last at R=1
    with torch.no_grad():
        full_r1 = model(tokens, num_loops=1)
        p1, c1 = model(tokens[:, :T_prefill], use_cache=True, num_loops=1, kv_cache_mode="shared_last")
        s1, _ = model(tokens[:, T_prefill:], kv_cache=c1, use_cache=True, num_loops=1, kv_cache_mode="shared_last")
        assert (torch.cat([p1, s1], dim=1) - full_r1).abs().max().item() < 1e-4


@pytest.mark.parametrize("num_loops", [2, 4, 6])
def test_looped_forward_loop_trajectory_matches_standard_forward(num_loops: int) -> None:
    """Verify `forward_loop_trajectory` shapes and final-iteration logit parity (< 1e-5)."""
    torch.manual_seed(23)
    cfg = ModelConfig.preset("looped_tiny_test")
    model = TraceTTLM(cfg)
    model.eval()

    B, T = 2, 12
    tokens = torch.randint(0, cfg.vocab_size, (B, T), dtype=torch.long)

    traj = model.forward_loop_trajectory(tokens, num_loops=num_loops)
    assert len(traj) == num_loops
    for idx, step in enumerate(traj):
        assert step["loop"] == idx + 1
        assert step["hidden"].shape == (B, T, cfg.d_model)
        assert step["coda_hidden"].shape == (B, T, cfg.d_model)
        assert step["logits"].shape == (B, T, cfg.vocab_size)
        assert torch.isfinite(step["hidden"]).all()
        assert torch.isfinite(step["logits"]).all()

    with torch.no_grad():
        std_logits = model(tokens, num_loops=num_loops)
        # Also verify every intermediate loop r matches standard forward(..., num_loops=r)
        for r in range(1, num_loops + 1):
            r_logits = model(tokens, num_loops=r)
            diff_r = (traj[r - 1]["logits"] - r_logits).abs().max().item()
            assert diff_r < 1e-5, f"Loop {r}/{num_loops} trajectory mismatch: {diff_r}"
        diff_last = (traj[-1]["logits"] - std_logits).abs().max().item()
        assert diff_last < 1e-5, f"Final trajectory logits mismatch: {diff_last}"

    plain_model = TraceTTLM(ModelConfig.preset("tiny_test"))
    with pytest.raises(ValueError, match="only supported on looped"):
        plain_model.forward_loop_trajectory(tokens)


