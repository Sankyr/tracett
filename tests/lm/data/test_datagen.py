"""Unit & integration tests for python/tracett_lm/datagen.py (CPU-only)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
import tracett_core

from tracett_lm.data.track_a import (
    FAMILIES,
    build_gold_solver_cmds,
    build_trace,
    extract_sft_segments,
    generate_dataset,
    main as datagen_main,
    sample_problem,
)
from tracett_lm.tokens import (
    BACK_ID as TOK_BACK,
    BAN_ID as TOK_BAN,
    BOS_ID as TOK_BOS,
    CALL_ID as TOK_CALL,
    EOS_ID as TOK_EOS,
    EVAL_ID as TOK_EVAL,
    FAIL_ID as TOK_FAIL,
    GOAL_ID as TOK_GOAL,
    LEARN_ID as TOK_LEARN,
    NEWLINE_ID as TOK_NEWLINE,
    OK_ID as TOK_OK,
    PAD_ID as TOK_PAD,
    QED_ID as TOK_QED,
    RES_ID as TOK_RES,
    STEP_ID as TOK_STEP,
    TRY_ID as TOK_TRY,
    WIT_ID as TOK_WIT,
    Z2_ID as TOK_Z2,
    Z3_ID as TOK_Z3,
)


def _find_subseq_positions(seq: list[int], sub: list[int]) -> list[int]:
    """Return all start indices where `sub` occurs contiguously inside `seq`."""
    n, m = len(seq), len(sub)
    return [i for i in range(n - m + 1) if seq[i : i + m] == sub]


def _cmd_with_nl(cmd: str) -> list[int]:
    return list(tracett_core.py_tokenize(cmd)) + [TOK_NEWLINE]


def _extract_zone1_tuple(seg_toks: list[int]) -> tuple[int, ...]:
    z2_pos = seg_toks.index(TOK_Z2)
    return tuple(seg_toks[1:z2_pos])


# ---------------------------------------------------------------------------
# 1. All 4 Problem Families: Kernel Replay + Logit-Mask Validity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_all_four_families_clean_and_mistake_replay(family: str) -> None:
    """Every family replays cleanly through tracett_core.Session with 100% logit-mask validity."""
    rng = random.Random(1000 + FAMILIES.index(family))
    saw_mistake_segment = False

    # Sample 12 diverse instances per family (mix of clean and mistake/BACK traces)
    for i in range(12):
        spec = sample_problem(family, rng)
        with_mistake = (i % 2 == 0)
        cmds = build_trace(spec, rng, with_mistake=with_mistake)
        segs = extract_sft_segments(cmds, rolled_back_weight=0.0)
        assert len(segs) >= 1
        if with_mistake and len(segs) >= 2:
            saw_mistake_segment = True

        for toks, wts in segs:
            assert len(toks) == len(wts)
            assert toks[0] == TOK_BOS
            assert all(0 <= t < tracett_core.USED_VOCAB_SIZE for t in toks)
            assert any(w == 1.0 for w in wts)

        # Final segment ends with <EOS> carrying weight 1.0
        assert segs[-1][0][-1] == TOK_EOS
        assert segs[-1][1][-1] == 1.0

    assert saw_mistake_segment, f"Expected at least one multi-segment BACK trace for family {family}"


# ---------------------------------------------------------------------------
# 2. Mutation-Boundary Prefix-Deduplicated Loss Masking
# ---------------------------------------------------------------------------

def test_root_back_example_6_1_loss_masking() -> None:
    """Verify exact Stage-1 masking on Spec Example 6.1 (root BACK -> Zone 2 BAN)."""
    cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))",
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

    segs = extract_sft_segments(cmds, rolled_back_weight=0.0)
    assert len(segs) == 2

    # --- Segment 1: pre-BACK snapshot + "BACK @0\n" ---
    toks1, wts1 = segs[0]
    assert toks1[0] == TOK_BOS and wts1[0] == 0.0
    z2_idx1 = toks1.index(TOK_Z2)
    z3_idx1 = toks1.index(TOK_Z3)
    # Framing + Zone 1 + Zone 2 all have weight 0.0
    assert all(w == 0.0 for w in wts1[: z3_idx1 + 1])
    assert z2_idx1 + 1 == z3_idx1  # Zone 2 is empty before root BACK

    # Rolled-back STEP and TRY get weight 0.0
    bad_step_t = _cmd_with_nl(cmds[2])
    bad_try_t = _cmd_with_nl(cmds[3])
    fuzz_t = _cmd_with_nl(cmds[4])
    back_t = _cmd_with_nl(cmds[5])

    for sub in (bad_step_t, bad_try_t):
        pos = _find_subseq_positions(toks1, sub)
        assert len(pos) == 1
        assert all(w == 0.0 for w in wts1[pos[0] : pos[0] + len(sub)])

    # Diagnostic O_FUZZ gets weight 1.0 (and its FAIL reply gets 0.0)
    fuzz_pos = _find_subseq_positions(toks1, fuzz_t)
    assert len(fuzz_pos) == 1
    f0 = fuzz_pos[0]
    assert all(w == 1.0 for w in wts1[f0 : f0 + len(fuzz_t)])
    assert toks1[f0 + len(fuzz_t)] == TOK_FAIL

    # Recovery BACK @0 at tail of segment 1 gets weight 1.0
    assert toks1[-len(back_t) :] == back_t
    assert all(w == 1.0 for w in wts1[-len(back_t) :])
    # Everything between O_FUZZ cmd and BACK @0 cmd is the FAIL reply -> weight 0.0
    assert all(w == 0.0 for w in wts1[f0 + len(fuzz_t) : len(toks1) - len(back_t)])

    # Segment 1 must NOT end with <EOS>
    assert toks1[-1] == TOK_NEWLINE

    # --- Segment 2: post-BACK snapshot (Zone 2 has BAN) through QED\nOK\n<EOS> ---
    toks2, wts2 = segs[1]
    z2_idx2 = toks2.index(TOK_Z2)
    z3_idx2 = toks2.index(TOK_Z3)
    # Zone 2 contains root BAN and ALL tokens up to <Z3> have weight 0.0
    assert TOK_BAN in toks2[z2_idx2 + 1 : z3_idx2]
    assert all(w == 0.0 for w in wts2[: z3_idx2 + 1])

    # Every surviving command in Segment 2 gets weight 1.0
    for c in cmds[6:]:
        ct = _cmd_with_nl(c)
        pos = _find_subseq_positions(toks2, ct)
        assert len(pos) == 1
        assert all(w == 1.0 for w in wts2[pos[0] : pos[0] + len(ct)])

    # Kernel replies OK ... get 0.0; final <EOS> gets 1.0
    assert toks2[-1] == TOK_EOS and wts2[-1] == 1.0
    assert toks2[-3:] == [TOK_OK, TOK_NEWLINE, TOK_EOS]
    assert wts2[-3:] == [0.0, 0.0, 1.0]

    # Verify non-zero rolled_back_weight works as configured
    segs_rb = extract_sft_segments(cmds, rolled_back_weight=0.05)
    t_rb, w_rb = segs_rb[0]
    p_step = _find_subseq_positions(t_rb, bad_step_t)[0]
    assert all(pytest.approx(w) == 0.05 for w in w_rb[p_step : p_step + len(bad_step_t)])


def test_child_back_prefix_deduplication_surviving_step() -> None:
    """Verify exact prefix deduplication when an earlier Zone-3 STEP survives across child BACK."""
    cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N4)) (bv BV32 N7)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
        "EVAL (L0 (bv BV32 N3))",
        "STEP @0 : (Code BV32 BV32) := (c_op shl (c_var N0) (c_const (bv BV32 N2)))",
        "STEP @1 : (Code BV32 BV32) := (c_op add (c_app @0 (c_var N0)) (c_const (bv BV32 N6)))",
        "TRY ?0 := (pair @1 (pair ?1 ?2))",
        "CALL _ := O_FUZZ ?1",
        "BACK @1",
        "STEP @1 : (Code BV32 BV32) := (c_op add (c_app @0 (c_var N0)) (c_const (bv BV32 N7)))",
        "TRY ?0 := (pair @1 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]

    segs = extract_sft_segments(cmds, rolled_back_weight=0.0)
    assert len(segs) == 2

    toks1, wts1 = segs[0]
    toks2, wts2 = segs[1]

    eval_t = _cmd_with_nl(cmds[2])
    surviving_step_t = _cmd_with_nl(cmds[3])
    rolled_step_t = _cmd_with_nl(cmds[4])
    rolled_try_t = _cmd_with_nl(cmds[5])
    fuzz_t = _cmd_with_nl(cmds[6])
    back_t = _cmd_with_nl(cmds[7])
    fixed_step_t = _cmd_with_nl(cmds[8])

    # Segment 1: surviving earlier EVAL and STEP @0 get weight 1.0!
    for sub in (eval_t, surviving_step_t, fuzz_t):
        p = _find_subseq_positions(toks1, sub)
        assert len(p) == 1
        assert all(w == 1.0 for w in wts1[p[0] : p[0] + len(sub)])

    # Segment 1: rolled-back STEP @1 and TRY ?0 get weight 0.0!
    for sub in (rolled_step_t, rolled_try_t):
        p = _find_subseq_positions(toks1, sub)
        assert len(p) == 1
        assert all(w == 0.0 for w in wts1[p[0] : p[0] + len(sub)])

    # Segment 1: recovery BACK @1 at tail gets weight 1.0!
    assert toks1[-len(back_t) :] == back_t
    assert all(w == 1.0 for w in wts1[-len(back_t) :])

    # Segment 2: Zone 2 is still empty (child BAN lives in Zone 3!)
    z2_idx2 = toks2.index(TOK_Z2)
    z3_idx2 = toks2.index(TOK_Z3)
    assert z2_idx2 + 1 == z3_idx2
    assert TOK_BAN in toks2[z3_idx2 + 1 :]

    # Segment 2: surviving earlier EVAL and STEP @0 MUST have weight 0.0 (exact prefix deduplication!)
    for sub in (eval_t, surviving_step_t):
        p = _find_subseq_positions(toks2, sub)
        assert len(p) == 1
        assert all(w == 0.0 for w in wts2[p[0] : p[0] + len(sub)])

    # Segment 2: child BAN reply tokens must have weight 0.0
    ban_pos = toks2.index(TOK_BAN, z3_idx2)
    ban_end = toks2.index(TOK_NEWLINE, ban_pos)
    assert all(w == 0.0 for w in wts2[ban_pos : ban_end + 1])

    # Segment 2: post-BAN new commands and <EOS> get weight 1.0
    for c in cmds[8:]:
        ct = _cmd_with_nl(c)
        p = _find_subseq_positions(toks2, ct)
        assert len(p) == 1
        assert all(w == 1.0 for w in wts2[p[0] : p[0] + len(ct)])
    assert toks2[-1] == TOK_EOS and wts2[-1] == 1.0


def test_child_back_inside_local_cut_and_mid_branch_learn() -> None:
    """Verify prefix dedup on (a) child BACK ?2 inside local cut and (b) mid-branch LEARN."""
    # (a) Local cut with child BACK ?2 preserving STEP @0 and TRY ?1
    cut_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N4)) (bv BV32 N1)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
        "STEP @0 : (Code BV32 BV32) := ?1",
        "TRY ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv BV32 N1)))",
        "TRY ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N1)))",
        "TRY ?0 := (pair @0 (pair ?3 ?4))",
        "CALL _ := O_FUZZ ?3",
        "BACK ?2",
        "TRY ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N2)))",
        "TRY ?0 := (pair @0 (pair ?3 ?4))",
        "CALL ?3 := O_SMT",
        "TRY ?4 := decide",
        "QED",
    ]
    segs = extract_sft_segments(cut_cmds, rolled_back_weight=0.0)
    assert len(segs) == 2
    step0_t = _cmd_with_nl(cut_cmds[2])
    try1_t = _cmd_with_nl(cut_cmds[3])
    bad_try2_t = _cmd_with_nl(cut_cmds[4])
    # Surviving STEP @0 and TRY ?1: weight 1.0 in seg 0, weight 0.0 in seg 1
    for sub in (step0_t, try1_t):
        p0 = _find_subseq_positions(segs[0][0], sub)[0]
        p1 = _find_subseq_positions(segs[1][0], sub)[0]
        assert all(w == 1.0 for w in segs[0][1][p0 : p0 + len(sub)])
        assert all(w == 0.0 for w in segs[1][1][p1 : p1 + len(sub)])
    # Rolled-back TRY ?2: weight 0.0 in seg 0
    pb = _find_subseq_positions(segs[0][0], bad_try2_t)[0]
    assert all(w == 0.0 for w in segs[0][1][pb : pb + len(bad_try2_t)])

    # (b) Mid-branch LEARN mutation boundary
    learn_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N2)) (bv BV32 N1)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
        "STEP @0 : (Code BV32 BV32) := (c_op add (c_op shl (c_var N0) (c_const (bv BV32 N1))) (c_const (bv BV32 N1)))",
        "LEARN L1 : (-> BV32 BV32) := (lam BV32 (shl ^0 (bv BV32 N1)))",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    lsegs = extract_sft_segments(learn_cmds, rolled_back_weight=0.0)
    assert len(lsegs) == 2
    step_t = _cmd_with_nl(learn_cmds[2])
    l1_t = _cmd_with_nl(learn_cmds[3])
    # Seg 0 ends with LEARN L1 (weight 1.0), STEP @0 trained once (weight 1.0)
    assert lsegs[0][0][-len(l1_t) :] == l1_t
    assert all(w == 1.0 for w in lsegs[0][1][-len(l1_t) :])
    ps0 = _find_subseq_positions(lsegs[0][0], step_t)[0]
    assert all(w == 1.0 for w in lsegs[0][1][ps0 : ps0 + len(step_t)])
    # Seg 1 has LEARN L1 in Zone 2 (weight 0.0) and STEP @0 deduplicated in Zone 3 (weight 0.0)
    z2_pos = lsegs[1][0].index(TOK_Z2)
    z3_pos = lsegs[1][0].index(TOK_Z3)
    assert _find_subseq_positions(lsegs[1][0][z2_pos:z3_pos], l1_t)
    assert all(w == 0.0 for w in lsegs[1][1][: z3_pos + 1])
    ps1 = _find_subseq_positions(lsegs[1][0], step_t)[0]
    assert all(w == 0.0 for w in lsegs[1][1][ps1 : ps1 + len(step_t)])
    assert lsegs[1][0][-1] == TOK_EOS and lsegs[1][1][-1] == 1.0


# ---------------------------------------------------------------------------
# 3. End-to-End `generate_dataset` Shard Format & Disjoint Splits
# ---------------------------------------------------------------------------

def test_generate_dataset_disjoint_shards(tmp_path: Path) -> None:
    """Test generate_dataset writes valid train.pt, val.pt, and disjoint eval_problems.jsonl."""
    summary = generate_dataset(
        out_dir=tmp_path,
        n_train=20,
        n_val=8,
        n_eval=8,
        seed=123,
        mistake_prob=0.6,
    )

    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"
    eval_path = tmp_path / "eval_problems.jsonl"
    assert train_path.is_file()
    assert val_path.is_file()
    assert eval_path.is_file()

    def load_and_check_shard(path: Path, expected_problems: int) -> set[tuple[int, ...]]:
        data = torch.load(path, map_location="cpu", weights_only=False)
        assert set(data.keys()) == {"tokens", "weights", "segment_offsets", "meta"}
        toks = data["tokens"]
        wts = data["weights"]
        offs = data["segment_offsets"]
        meta = data["meta"]

        assert toks.dtype == torch.uint8 and toks.ndim == 1
        assert wts.dtype == torch.float32 and wts.ndim == 1
        assert offs.dtype == torch.int64 and offs.ndim == 1
        assert toks.shape == wts.shape
        assert meta["num_problems"] == expected_problems
        assert len(offs) == meta["num_segments"] + 1
        assert offs[0].item() == 0
        assert offs[-1].item() == len(toks)
        assert int(toks.max().item()) < tracett_core.USED_VOCAB_SIZE
        assert all(meta["family_counts"][f] > 0 for f in FAMILIES)

        z1_keys: set[tuple[int, ...]] = set()
        for i in range(meta["num_segments"]):
            s = int(offs[i].item())
            e = int(offs[i + 1].item())
            seg_toks = toks[s:e].tolist()
            seg_wts = wts[s:e].tolist()
            assert seg_toks[0] == TOK_BOS
            assert seg_wts[0] == 0.0
            assert TOK_Z2 in seg_toks and TOK_Z3 in seg_toks
            z1_keys.add(_extract_zone1_tuple(seg_toks))
        assert len(z1_keys) == expected_problems
        return z1_keys

    train_z1 = load_and_check_shard(train_path, 20)
    val_z1 = load_and_check_shard(val_path, 8)
    assert summary["train"]["num_mistake_traces"] > 0

    # Check eval_problems.jsonl schema, replayability, and strict zero-leakage disjointness
    eval_lines = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(eval_lines) == 8
    eval_families = set()
    eval_z1: set[tuple[int, ...]] = set()

    for row in eval_lines:
        assert set(row.keys()) == {"id", "family", "setup_cmds", "gold_cmds"}
        assert row["family"] in FAMILIES
        eval_families.add(row["family"])
        assert len(row["setup_cmds"]) == 2
        assert row["gold_cmds"][-1] == "QED"

        # Replay setup_cmds + gold_cmds cleanly
        segs = extract_sft_segments(row["setup_cmds"] + row["gold_cmds"])
        assert len(segs) == 1
        eval_z1.add(_extract_zone1_tuple(segs[0][0]))

    assert eval_families == set(FAMILIES)
    assert len(eval_z1) == 8
    assert train_z1.isdisjoint(val_z1)
    assert train_z1.isdisjoint(eval_z1)
    assert val_z1.isdisjoint(eval_z1)


def test_cli_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `python -m tracett_lm.datagen` CLI entrypoint works end-to-end."""
    datagen_main([
        "--out-dir",
        str(tmp_path),
        "--n-train",
        "8",
        "--n-val",
        "4",
        "--n-eval",
        "4",
        "--seed",
        "7",
    ])
    out = json.loads(capsys.readouterr().out)
    assert out["train"]["num_problems"] == 8
    assert out["val"]["num_problems"] == 4
    assert out["eval"]["num_problems"] == 4
    assert (tmp_path / "train.pt").is_file()
    assert (tmp_path / "val.pt").is_file()
    assert (tmp_path / "eval_problems.jsonl").is_file()


def test_fold_eval_and_smt_e_conf_recovery_traces() -> None:
    """Verify EVAL constant-folding and O_SMT FAIL E_CONF -> BACK @0 -> recovery traces."""
    rng = random.Random(99)
    saw_fold_eval = False
    saw_smt_e_conf_back = False
    for _ in range(40):
        spec = sample_problem("unary_bithack", rng)
        cmds = build_trace(spec, rng, with_mistake=True, smt_mistake_prob=1.0, use_fold_eval=True)
        segs = extract_sft_segments(cmds, rolled_back_weight=0.0)
        if spec.fold_eval_cmds:
            assert any(c in cmds for c in spec.fold_eval_cmds)
            saw_fold_eval = True
        if len(segs) >= 2 and "CALL ?1 := O_SMT" in cmds and "BACK @0" in cmds:
            saw_smt_e_conf_back = True
            # Verify Segment 2 has BAN ... FAIL E_CONF in Zone 2!
            decoded = tracett_core.py_detokenize(segs[1][0])
            assert "BAN @0" in decoded and "E_CONF" in decoded
    assert saw_fold_eval
    assert saw_smt_e_conf_back


def test_exclude_eval_and_ood_eval_generation(tmp_path: Path) -> None:
    """Verify --exclude-eval prevents leakage and OOD eval JSONL generates & verifies cleanly."""
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    generate_dataset(out_dir=v1_dir, n_train=8, n_val=4, n_eval=8, seed=11)
    v1_eval_path = v1_dir / "eval_problems.jsonl"

    summary = generate_dataset(
        out_dir=v2_dir,
        n_train=12,
        n_val=4,
        n_eval=4,
        seed=11,
        exclude_eval_paths=[v1_eval_path],
        n_ood_eval=12,
    )
    assert summary["excluded_eval_count"] == 8
    assert summary["ood_eval"]["num_problems"] == 12
    ood_path = v2_dir / "ood_eval_problems.jsonl"
    assert ood_path.is_file()
    ood_rows = [json.loads(l) for l in ood_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(ood_rows) == 12
    for row in ood_rows:
        segs = extract_sft_segments(row["setup_cmds"] + row["gold_cmds"])
        assert len(segs) == 1


def test_trace_formats_flat_cot_and_no_wit_exact_loss_parity(tmp_path: Path) -> None:
    """Verify flat_cot & three_zone_no_wit match three_zone's exact positive-weight target tokens."""
    # 1. Root-BACK + child-BACK traces
    root_cmds = [
        "LEARN L0 : (-> BV8 BV8) := (lam BV8 (ite (sltb ^0 (bv BV8 N0)) (bv BV8 N0) ^0))",
        "GOAL ?0 : (sig (Code BV8 BV8) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))",
        "STEP @0 : (Code BV8 BV8) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV8 N7)))))",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL _ := O_FUZZ ?1",
        "BACK @0",
        "STEP @0 : (Code BV8 BV8) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV8 N7)))))",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    child_cmds = [
        "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N4)) (bv BV32 N1)))",
        "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
        "STEP @0 : (Code BV32 BV32) := ?1",
        "TRY ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv BV32 N1)))",
        "TRY ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N1)))",
        "TRY ?0 := (pair @0 (pair ?3 ?4))",
        "CALL _ := O_FUZZ ?3",
        "BACK ?2",
        "TRY ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N2)))",
        "TRY ?0 := (pair @0 (pair ?3 ?4))",
        "CALL ?3 := O_SMT",
        "TRY ?4 := decide",
        "QED",
    ]

    for cmds in (root_cmds, child_cmds):
        s_3z = extract_sft_segments(cmds, rolled_back_weight=0.0, trace_format="three_zone")
        s_nw = extract_sft_segments(cmds, rolled_back_weight=0.0, trace_format="three_zone_no_wit")
        s_fc = extract_sft_segments(cmds, rolled_back_weight=0.0, trace_format="flat_cot")

        assert len(s_3z) == 2 and len(s_nw) == 2 and len(s_fc) == 1
        # three_zone_no_wit strips every WIT token
        assert all(TOK_WIT not in seg_t for seg_t, _ in s_nw)
        # flat_cot keeps BAN + full chronological tokens in one sequence
        assert TOK_BAN in s_fc[0][0] and s_fc[0][0][0] == TOK_BOS and s_fc[0][0][-1] == TOK_EOS

        pos_3z = [t for seg_t, seg_w in s_3z for t, w in zip(seg_t, seg_w) if w > 0.0]
        pos_nw = [t for seg_t, seg_w in s_nw for t, w in zip(seg_t, seg_w) if w > 0.0]
        pos_fc = [t for seg_t, seg_w in s_fc for t, w in zip(seg_t, seg_w) if w > 0.0]
        assert pos_3z == pos_nw == pos_fc

    # 2. Matched dataset generation across all 3 formats with same seed & --exclude-eval
    excl_dir = tmp_path / "excl"
    generate_dataset(out_dir=excl_dir, n_train=4, n_val=4, n_eval=4, seed=7)
    excl_path = excl_dir / "eval_problems.jsonl"

    metas = {}
    for fmt in ("three_zone", "three_zone_no_wit", "flat_cot"):
        res = generate_dataset(
            out_dir=tmp_path / fmt,
            n_train=12,
            n_val=4,
            n_eval=4,
            seed=99,
            exclude_eval_paths=[excl_path],
            trace_format=fmt,
        )
        metas[fmt] = res
        assert res["train"]["trace_format"] == fmt
        assert res["excluded_eval_count"] == 4

    # Exact same number of positive-weight target tokens across all 3 matched formats!
    assert (
        metas["three_zone"]["train"]["positive_weight_tokens"]
        == metas["three_zone_no_wit"]["train"]["positive_weight_tokens"]
        == metas["flat_cot"]["train"]["positive_weight_tokens"]
    )
    assert metas["flat_cot"]["train"]["num_segments"] == 12
    assert metas["three_zone_no_wit"]["train"]["num_tokens"] < metas["three_zone"]["train"]["num_tokens"]



