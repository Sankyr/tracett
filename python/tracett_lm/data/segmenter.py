"""Domain-agnostic Stage-1 SFT segment extractor, WIT stripper, and .pt shard writer.

Shared by Track-A (`data/track_a.py`), Track-B (`data/track_b.py`), and future
Milestone 7 Expert Iteration / lemma-bank harvesters (`harvest.py`, `lemma_bank.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import tracett_core

from tracett_lm.session import make_session
from tracett_lm.tokens import (
    BACK_ID,
    BAN_ID,
    BOS_ID,
    EOS_ID,
    FAIL_ID,
    GOAL_ID,
    LBRACK_ID,
    NEWLINE_ID,
    OK_ID,
    RBRACK_ID,
    WIT_ID,
    Z2_ID,
    Z3_ID,
    is_diagnostic_cmd,
    is_mid_branch_lemma_cmd,
)

# ---------------------------------------------------------------------------
# Stage-1 Mutation-Boundary Prefix-Deduplicated Segment Extractor
# ---------------------------------------------------------------------------

@dataclass
class _ZoneEntry:
    eid: int
    kind: str  # "turn" | "ban"
    cmd_toks: list[int]
    rep_toks: list[int]
    is_diagnostic: bool = False


def _entry_tokens(entry: _ZoneEntry) -> list[int]:
    if entry.kind == "ban":
        return entry.rep_toks + [NEWLINE_ID]
    return entry.cmd_toks + [NEWLINE_ID] + entry.rep_toks + [NEWLINE_ID]


def _build_snapshot(
    z1: Sequence[_ZoneEntry],
    z2: Sequence[_ZoneEntry],
    z3: Sequence[_ZoneEntry],
    *,
    include_eos: bool = False,
) -> list[int]:
    out = [BOS_ID]
    for e in z1:
        out.extend(_entry_tokens(e))
    out.append(Z2_ID)
    for e in z2:
        out.extend(_entry_tokens(e))
    out.append(Z3_ID)
    for e in z3:
        out.extend(_entry_tokens(e))
    if include_eos:
        out.append(EOS_ID)
    return out


def _strip_wit_tokens_and_weights(
    toks: list[int],
    wts: list[float],
) -> tuple[list[int], list[float]]:
    """Strip `WIT [ ... ]` spans from `(toks, wts)` while preserving exact alignment."""
    out_t: list[int] = []
    out_w: list[float] = []
    i = 0
    n = len(toks)
    while i < n:
        if toks[i] == WIT_ID and i + 1 < n and toks[i + 1] == LBRACK_ID:
            assert wts[i] == 0.0, "WIT token must always live in a weight-0 kernel reply"
            depth = 0
            i += 1
            while i < n:
                assert wts[i] == 0.0, "WIT payload must always have weight 0.0"
                if toks[i] == LBRACK_ID:
                    depth += 1
                elif toks[i] == RBRACK_ID:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            continue
        out_t.append(toks[i])
        out_w.append(wts[i])
        i += 1
    return out_t, out_w


TRACE_FORMATS: tuple[str, ...] = ("three_zone", "three_zone_no_wit", "flat_cot")


def extract_sft_segments(
    cmds: list[str],
    rolled_back_weight: float = 0.0,
    trace_format: str = "three_zone",
    backend: str = "track_a",
    wit_policy: str = "all",
) -> list[tuple[list[int], list[float]]]:
    """Replay `cmds` through a fresh `tracett_core.Session` and extract Stage-1 SFT segments.

    Verifies 100% logit-mask validity for every token (plus terminating `\\n`) of every
    command, asserts `session.succeeded == True`, and serializes according to `trace_format`:
      - `three_zone`: splits at `BACK`/mid-branch `LEARN` mutations with exact prefix-dedup masking.
      - `three_zone_no_wit`: identical to `three_zone`, stripping `WIT [ ... ]` from replies.
      - `flat_cot`: single continuous chronological `<BOS> ... <EOS>` transcript with no Zone-3
        truncation and identical per-command loss weights (`0.0` on framing/Z1/replies/rolled-back).
    Supports `backend="track_a"` or `"lean"` and `wit_policy="all"|"latest_<k>"|"none"`.
    """
    if trace_format not in TRACE_FORMATS:
        raise ValueError(f"Unknown trace_format: {trace_format!r}; expected one of {TRACE_FORMATS}")
    latest_k: int | None = None
    if wit_policy == "all":
        pass
    elif wit_policy == "none":
        pass
    elif wit_policy.startswith("latest_") and wit_policy[7:].isdigit():
        latest_k = int(wit_policy[7:])
    else:
        raise ValueError(f"Unknown wit_policy: {wit_policy!r}")

    sess = make_session(backend=backend)
    z1: list[_ZoneEntry] = []
    z2: list[_ZoneEntry] = []
    z3: list[_ZoneEntry] = []

    goal_started = False
    next_eid = 0
    rolled_back_eids: set[int] = set()
    # Chronological post-GOAL events for `flat_cot`: `(eid, kind, cmd_toks, rep_toks, is_diag, is_rec_back)`
    chrono_post_goal: list[tuple[int, str, list[int], list[int], bool, bool]] = []

    # Pass 1: replay commands, verify logit mask + kernel snapshots, record segment boundaries.
    # Each recorded event is `(z1_snap, z2_snap, z3_snap, tail_cmd_toks | None, tail_weight, is_eos)`.
    raw_segments: list[
        tuple[list[_ZoneEntry], list[_ZoneEntry], list[_ZoneEntry], list[int] | None, float, bool]
    ] = []

    for cmd in cmds:
        cmd_toks = list(tracett_core.py_tokenize(cmd))
        # Assert every token + terminating newline is allowed by the LL(2)+scope logit mask.
        for i in range(len(cmd_toks)):
            mask = sess.logit_mask(cmd_toks[:i])
            if not mask[cmd_toks[i]]:
                raise AssertionError(
                    f"logit_mask blocked token {cmd_toks[i]} at pos {i} in command: {cmd}"
                )
        if not sess.logit_mask(cmd_toks)[NEWLINE_ID]:
            raise AssertionError(f"logit_mask blocked newline at end of command: {cmd}")

        snap_before = list(sess.snapshot_tokens())
        expected_before = _build_snapshot(z1, z2, z3, include_eos=False)
        if snap_before != expected_before:
            raise AssertionError(
                f"Mirrored snapshot mismatch before command {cmd!r}: "
                f"len(actual)={len(snap_before)} vs len(expected)={len(expected_before)}"
            )

        rep_toks_u8, rep_str = sess.step_tokens(cmd_toks)
        rep_toks = list(rep_toks_u8)
        snap_after = list(sess.snapshot_tokens())

        # Case 1: Pre-GOAL Zone-1 setup commands
        if not goal_started:
            if rep_toks and rep_toks[0] == OK_ID:
                z1.append(_ZoneEntry(next_eid, "turn", cmd_toks, rep_toks))
                next_eid += 1
                if cmd_toks and cmd_toks[0] == GOAL_ID:
                    goal_started = True
            # Verify mirror matches kernel
            if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
                raise AssertionError(f"Mirrored snapshot mismatch after pre-GOAL command: {cmd!r}")
            continue

        # Case 2: Successful `BACK` mutation (`BAN` reply)
        if cmd_toks and cmd_toks[0] == BACK_ID and rep_toks and rep_toks[0] == BAN_ID:
            # Recovery BACK iff truncated suffix contained a FAIL -> kernel includes FAIL_ID in BAN reply
            is_recovery = FAIL_ID in rep_toks
            raw_segments.append(
                (list(z1), list(z2), list(z3), list(cmd_toks), 1.0 if is_recovery else 0.0, False)
            )
            chrono_post_goal.append((next_eid, "back", list(cmd_toks), list(rep_toks), False, is_recovery))

            # Determine exact cut_idx in z3 directly from snap_after
            z3_marker_pos = snap_after.index(Z3_ID)
            z3_after_toks = snap_after[z3_marker_pos + 1 :]
            ban_entry = _ZoneEntry(next_eid, "ban", [], rep_toks)
            next_eid += 1

            if len(z3_after_toks) == 0:
                # Root-emptying BACK: all of z3 truncated, BAN appended to Zone 2
                for e in z3:
                    rolled_back_eids.add(e.eid)
                z3 = []
                z2.append(ban_entry)
            else:
                ban_toks_nl = _entry_tokens(ban_entry)
                if z3_after_toks[-len(ban_toks_nl) :] != ban_toks_nl:
                    raise AssertionError(f"Expected child BAN at tail of Zone 3 after {cmd!r}")
                surviving_z3_toks = z3_after_toks[: -len(ban_toks_nl)]
                # Match prefix of z3 entries
                acc: list[int] = []
                cut_idx = -1
                if len(surviving_z3_toks) == 0:
                    cut_idx = 0
                else:
                    for idx, e in enumerate(z3):
                        acc.extend(_entry_tokens(e))
                        if acc == surviving_z3_toks:
                            cut_idx = idx + 1
                            break
                if cut_idx < 0:
                    raise AssertionError(f"Could not locate exact Zone-3 cut index after {cmd!r}")
                for e in z3[cut_idx:]:
                    rolled_back_eids.add(e.eid)
                z3 = z3[:cut_idx] + [ban_entry]

            if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
                raise AssertionError(f"Mirrored snapshot mismatch after BACK command: {cmd!r}")
            continue

        # Case 3: Mid-branch `LEARN` / `CALL Lk` mutation into Zone 2
        if is_mid_branch_lemma_cmd(cmd_toks) and rep_toks and rep_toks[0] == OK_ID:
            raw_segments.append((list(z1), list(z2), list(z3), list(cmd_toks), 1.0, False))
            chrono_post_goal.append((next_eid, "learn", list(cmd_toks), list(rep_toks), False, False))
            z2.append(_ZoneEntry(next_eid, "turn", cmd_toks, rep_toks))
            next_eid += 1
            if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
                raise AssertionError(f"Mirrored snapshot mismatch after mid-branch LEARN: {cmd!r}")
            continue

        # Case 4: Normal Zone-3 turn (STEP, TRY, CALL, EVAL, FOCUS, QED, or non-mutating FAIL)
        is_diag = is_diagnostic_cmd(cmd_toks)
        chrono_post_goal.append((next_eid, "turn", list(cmd_toks), list(rep_toks), is_diag, False))
        z3.append(
            _ZoneEntry(
                eid=next_eid,
                kind="turn",
                cmd_toks=cmd_toks,
                rep_toks=rep_toks,
                is_diagnostic=is_diag,
            )
        )
        next_eid += 1
        if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
            raise AssertionError(
                f"Mirrored snapshot mismatch after Zone-3 command {cmd!r} (reply={rep_str!r})"
            )

    if not sess.succeeded:
        raise AssertionError(f"Trace did not succeed (terminated={sess.terminated}, focus={sess.focus})")

    if trace_format == "flat_cot":
        toks_fc: list[int] = [BOS_ID]
        wts_fc: list[float] = [0.0]
        # Exact initial snapshot matching collect_batched_rollouts(flat_cot=True):
        # <BOS> [Z1 setup] <Z2> <Z3> (all weight 0.0)
        for e in z1:
            et = _entry_tokens(e)
            toks_fc.extend(et)
            wts_fc.extend([0.0] * len(et))
        toks_fc.extend([Z2_ID, Z3_ID])
        wts_fc.extend([0.0, 0.0])

        for eid, kind, c_toks, r_toks, is_diag, is_rec_back in chrono_post_goal:
            if kind == "back":
                cmd_w = 1.0 if is_rec_back else 0.0
            elif kind == "learn":
                cmd_w = 1.0
            elif is_diag:
                cmd_w = 1.0
            elif eid in rolled_back_eids:
                cmd_w = float(rolled_back_weight)
            elif r_toks and r_toks[0] == FAIL_ID:
                cmd_w = float(rolled_back_weight)
            else:
                cmd_w = 1.0
            cmd_part = c_toks + [NEWLINE_ID]
            rep_part = r_toks + [NEWLINE_ID]
            toks_fc.extend(cmd_part)
            wts_fc.extend([cmd_w] * len(cmd_part))
            toks_fc.extend(rep_part)
            wts_fc.extend([0.0] * len(rep_part))

        toks_fc.append(EOS_ID)
        wts_fc.append(1.0)
        assert len(toks_fc) == len(wts_fc)
        assert toks_fc[0] == BOS_ID
        assert all(0 <= t < tracett_core.USED_VOCAB_SIZE for t in toks_fc)
        return [(toks_fc, wts_fc)]

    # Final segment ending with QED\nOK\n<EOS>
    raw_segments.append((list(z1), list(z2), list(z3), None, 0.0, True))

    # Pass 2: assign exact prefix-deduplicated loss weights across segments.
    seen_eids: set[int] = set()
    segments: list[tuple[list[int], list[float]]] = []

    for seg_z1, seg_z2, seg_z3, tail_cmd, tail_w, is_eos in raw_segments:
        toks: list[int] = [BOS_ID]
        wts: list[float] = [0.0]

        # Zone 1: problem setup (all weight 0.0)
        for e in seg_z1:
            et = _entry_tokens(e)
            toks.extend(et)
            wts.extend([0.0] * len(et))

        # <Z2> + Zone 2 (root BANs and previously trained mid-branch LEARNs: all weight 0.0)
        toks.append(Z2_ID)
        wts.append(0.0)
        total_bans = sum(1 for e in seg_z2 if e.kind == "ban") + sum(
            1 for e in seg_z3 if e.kind == "ban"
        )
        ban_seen = 0
        for e in seg_z2:
            et = _entry_tokens(e)
            ew = [0.0] * len(et)
            if e.kind == "ban":
                ban_idx = ban_seen
                ban_seen += 1
                if latest_k is not None and ban_idx + latest_k < total_bans:
                    et, ew = _strip_wit_tokens_and_weights(et, ew)
            toks.extend(et)
            wts.extend(ew)

        # <Z3> + Zone 3
        toks.append(Z3_ID)
        wts.append(0.0)
        for e in seg_z3:
            if e.kind == "ban":
                et = _entry_tokens(e)
                ew = [0.0] * len(et)
                ban_idx = ban_seen
                ban_seen += 1
                if latest_k is not None and ban_idx + latest_k < total_bans:
                    et, ew = _strip_wit_tokens_and_weights(et, ew)
                toks.extend(et)
                wts.extend(ew)
                continue

            if e.eid in seen_eids:
                cmd_w = 0.0
            else:
                seen_eids.add(e.eid)
                if e.is_diagnostic:
                    cmd_w = 1.0
                elif e.eid in rolled_back_eids:
                    cmd_w = float(rolled_back_weight)
                elif e.rep_toks and e.rep_toks[0] == FAIL_ID:
                    cmd_w = float(rolled_back_weight)
                else:
                    cmd_w = 1.0

            cmd_part = e.cmd_toks + [NEWLINE_ID]
            rep_part = e.rep_toks + [NEWLINE_ID]
            toks.extend(cmd_part)
            wts.extend([cmd_w] * len(cmd_part))
            toks.extend(rep_part)
            wts.extend([0.0] * len(rep_part))

        if tail_cmd is not None:
            tail_part = tail_cmd + [NEWLINE_ID]
            toks.extend(tail_part)
            wts.extend([float(tail_w)] * len(tail_part))

        if is_eos:
            toks.append(EOS_ID)
            wts.append(1.0)

        if trace_format == "three_zone_no_wit" or wit_policy == "none":
            toks, wts = _strip_wit_tokens_and_weights(toks, wts)

        assert len(toks) == len(wts)
        assert toks[0] == BOS_ID
        assert all(0 <= t < tracett_core.USED_VOCAB_SIZE for t in toks)
        segments.append((toks, wts))

    return segments




# Canonical domain-agnostic alias for Milestone 7 harvesters
trace_to_segments = extract_sft_segments


def strip_wit_from_tokens(tokens: list[int]) -> list[int]:
    """Strip `WIT [ ... ]` clauses from a token snapshot (for Ablation (b))."""
    out: list[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] == WIT_ID and i + 1 < n and tokens[i + 1] == LBRACK_ID:
            depth = 0
            i += 1
            while i < n:
                if tokens[i] == LBRACK_ID:
                    depth += 1
                elif tokens[i] == RBRACK_ID:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            continue
        out.append(tokens[i])
        i += 1
    return out




def write_sft_segments_shard(
    out_path: str | Path,
    *,
    meta: dict[str, Any],
    segments: Sequence[tuple[Sequence[int], Sequence[float]]] | None = None,
    tokens: torch.Tensor | Sequence[int] | None = None,
    weights: torch.Tensor | Sequence[float] | None = None,
    segment_offsets: torch.Tensor | Sequence[int] | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `<BOS>`-prefixed SFT `(tokens, weights, segment_offsets)` into TraceTT's `.pt` shard schema.

    Accepts either `segments=[(seg_toks, seg_wts), ...]` or pre-concatenated
    `(tokens, weights, segment_offsets)` tensors/lists, preserving exact dtypes and metadata keys.
    """
    if segments is not None:
        all_tokens: list[int] = []
        all_weights: list[float] = []
        offsets: list[int] = [0]
        for seg_toks, seg_wts in segments:
            all_tokens.extend(seg_toks)
            all_weights.extend(seg_wts)
            offsets.append(len(all_tokens))
        tok_t = torch.tensor(all_tokens, dtype=torch.uint8)
        wt_t = torch.tensor(all_weights, dtype=torch.float32)
        off_t = torch.tensor(offsets, dtype=torch.int64)
    else:
        if tokens is None or weights is None or segment_offsets is None:
            raise ValueError("Provide either `segments` or `(tokens, weights, segment_offsets)`")
        tok_t = tokens.to(dtype=torch.uint8) if isinstance(tokens, torch.Tensor) else torch.tensor(tokens, dtype=torch.uint8)
        wt_t = weights.to(dtype=torch.float32) if isinstance(weights, torch.Tensor) else torch.tensor(weights, dtype=torch.float32)
        off_t = (
            segment_offsets.to(dtype=torch.int64)
            if isinstance(segment_offsets, torch.Tensor)
            else torch.tensor(segment_offsets, dtype=torch.int64)
        )

    full_meta = dict(meta)
    full_meta.setdefault("num_segments", max(0, int(off_t.numel()) - 1))
    full_meta.setdefault("num_tokens", int(tok_t.numel()))
    full_meta.setdefault("positive_weight_tokens", int((wt_t > 0.0).sum().item()))
    full_meta.setdefault("vocab_size", tracett_core.VOCAB_SIZE)
    full_meta.setdefault("used_vocab_size", tracett_core.USED_VOCAB_SIZE)

    payload: dict[str, Any] = {
        "tokens": tok_t,
        "weights": wt_t,
        "segment_offsets": off_t,
    }
    if extra_fields:
        payload.update(extra_fields)
    payload["meta"] = full_meta

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, p)
    return full_meta


def write_shard(
    out_path: str | Path,
    segments: Sequence[tuple[Sequence[int], Sequence[float]]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Write `<BOS>`-prefixed `(tokens, weights)` segments into TraceTT's `.pt` shard schema."""
    return write_sft_segments_shard(out_path, segments=segments, meta=meta)
