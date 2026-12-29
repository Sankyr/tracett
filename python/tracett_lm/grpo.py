"""Stage-2 Sign-Aware Rollback GRPO & AZR-Style Proposer-Solver Self-Play (Milestone 4).

Implements Spec Section 7 & PROJECT_HANDOFF Section 4/6:
- Batched KV-cached rollout collection across `G` parallel episodes on GPU or CPU.
- Exact turn-level on-policy rollout buffer storing `(3-zone snapshot, sampled_cmd_tokens,
  old_logprobs, token_masks, action_role)` across every `BACK` / mid-branch `LEARN`
  mutation so GRPO log-probs stay 100% on-policy across Zone-3 truncations.
- Sign-aware rollback credit assignment (`rollback_mode="sign_aware"` vs `"naive"`):
    * advantage > 0: weight=1.0 on SURVIVING, DIAGNOSTIC (O_FUZZ/EVAL), RECOVERY_BACK;
                     weight=0.0 on ROLLED_BACK_ATTEMPT, UNFORCED_BACK, FAILING_TAIL.
    * advantage < 0: weight=1.0 on ROLLED_BACK_ATTEMPT, UNFORCED_BACK, FAILING_TAIL, SURVIVING;
                     weight=0.0 on RECOVERY_BACK, DIAGNOSTIC.
- Domain-aware verifiable reward: +1.0 for kernel-verified QED, zero O_SMT penalty on
  opaque BV leaf goals, small brevity bonus on solved traces, and anti-repeat-BAN
  shaping on failed traces.
- AZR-style Proposer-Solver curriculum targeting hard unary_bithack hex-folding,
  composed multi-step bit-hacks, and frontier learnability replay (0 < pass_rate < 1).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import dataclasses
from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.datagen import (
    BV_WIDTHS,
    OOD_TEMPLATES,
    bv_mask,
    fmt_bv,
    fmt_bv_type,
    fmt_nat,
    sample_ood_problem,
    sample_problem,
)
from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.sft import load_checkpoint

# Frozen TraceTT v11 token IDs (crates/tracett-core/src/vocab.rs)
PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
Z2_ID: int = 3
Z3_ID: int = 4
NEWLINE_ID: int = 14
FOCUS_ID: int = 16
INTRO_ID: int = 17
STEP_ID: int = 21
TRY_ID: int = 22
EVAL_ID: int = 23
CALL_ID: int = 24
LEARN_ID: int = 25
BACK_ID: int = 26
QED_ID: int = 27
UNDERSCORE_ID: int = 28
OK_ID: int = 29
RES_ID: int = 30
FAIL_ID: int = 31
WIT_ID: int = 32
BAN_ID: int = 33
E_TERM_ID: int = 36
LBRACK_ID: int = 7
RBRACK_ID: int = 8
ASSIGN_ID: int = 12
SLOT0_ID: int = 65
HOLE0_ID: int = 105
SLOT_PLUS_ID: int = 170
HOLE_PLUS_ID: int = 173
O_FUZZ_ID: int = 251


class ActionRole(str, Enum):
    SURVIVING = "surviving"
    DIAGNOSTIC = "diagnostic"
    RECOVERY_BACK = "recovery_back"
    UNFORCED_BACK = "unforced_back"
    ROLLED_BACK_ATTEMPT = "rolled_back_attempt"
    FAILING_TAIL = "failing_tail"


def compute_turn_weight(
    role: ActionRole,
    advantage: float,
    rollback_mode: str = "sign_aware",
) -> float:
    """Compute sign-aware (or naive) GRPO policy-gradient weight for a single LLM turn."""
    if advantage == 0.0:
        return 0.0
    if rollback_mode == "naive":
        return 1.0
    if rollback_mode != "sign_aware":
        raise ValueError(f"Unknown rollback_mode: {rollback_mode!r}")

    if advantage > 0.0:
        if role in (ActionRole.SURVIVING, ActionRole.DIAGNOSTIC, ActionRole.RECOVERY_BACK):
            return 1.0
        return 0.0
    else:
        if role in (ActionRole.RECOVERY_BACK, ActionRole.DIAGNOSTIC):
            return 0.0
        return 1.0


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


def _pack_bool_mask(mask: list[bool]) -> bytes:
    """Pack a 256-entry boolean mask into 32 bytes for compact rollout storage."""
    buf = bytearray(32)
    for idx, allowed in enumerate(mask):
        if allowed:
            buf[idx >> 3] |= 1 << (idx & 7)
    return bytes(buf)


def _unpack_bool_mask(packed: bytes, device: torch.device) -> torch.Tensor:
    """Unpack 32 bytes back into a `(256,)` bool tensor."""
    vals = [bool((packed[i >> 3] >> (i & 7)) & 1) for i in range(256)]
    return torch.tensor(vals, dtype=torch.bool, device=device)


@dataclass
class TurnRecord:
    """One on-policy LLM command turn captured before any subsequent Zone-3 mutation."""

    prompt_tokens: list[int]
    cmd_tokens: list[int]  # includes terminating NEWLINE_ID
    old_logprobs: list[float]  # exact sampling log-prob per token in cmd_tokens
    packed_masks: list[bytes | None]  # packed 32-byte logit mask per token (or None if unmasked)
    role: ActionRole
    reply_tokens: list[int]
    reply_text: str
    temperature: float = 0.7  # exact per-turn sampling temperature for strict on-policy parity


@dataclass
class EpisodeRollout:
    problem_id: str
    family: str
    turns: list[TurnRecord]
    succeeded: bool
    terminated: bool
    had_fail: bool
    had_back: bool
    back_count: int
    recovery_back_count: int
    unforced_back_count: int
    recovered_after_back: bool
    e_term_count: int
    dup_ban_count: int
    peak_prompt_tokens: int
    tracked_axiom_count: int
    reward: float = 0.0
    advantage: float = 0.0
    final_snapshot: str = ""


def _parse_addr_after(tokens: list[int], start: int) -> tuple[str | None, int | None]:
    """Parse Slot (@k) or Hole (?h) ID starting at `tokens[start]`."""
    if start >= len(tokens):
        return None, None
    t = tokens[start]
    if SLOT0_ID <= t < SLOT0_ID + 16:
        return "slot", t - SLOT0_ID
    if HOLE0_ID <= t < HOLE0_ID + 16:
        return "hole", t - HOLE0_ID
    if t in (SLOT_PLUS_ID, HOLE_PLUS_ID):
        kind = "slot" if t == SLOT_PLUS_ID else "hole"
        # Parse <HEX>
        if start + 1 < len(tokens) and tokens[start + 1] == 9:  # LAngle
            val = 0
            j = start + 2
            while j < len(tokens) and tokens[j] != 10:  # RAngle
                d = tokens[j] - 153  # Hex0 = 153
                if 0 <= d < 16:
                    val = (val << 4) | d
                j += 1
            return kind, val
    return None, None


def _is_diagnostic_cmd(cmd_prefix: list[int]) -> bool:
    if not cmd_prefix:
        return False
    if cmd_prefix[0] == EVAL_ID:
        return True
    if cmd_prefix[0] == CALL_ID and len(cmd_prefix) >= 4:
        if cmd_prefix[1] == UNDERSCORE_ID and cmd_prefix[2] == ASSIGN_ID:
            return True
    return False


def _is_mid_branch_learn(cmd_prefix: list[int]) -> bool:
    if not cmd_prefix:
        return False
    if cmd_prefix[0] == LEARN_ID:
        return True
    if cmd_prefix[0] == CALL_ID and len(cmd_prefix) >= 2:
        t = cmd_prefix[1]
        if (121 <= t < 137) or t == 174:  # L0..L15 or L+
            return True
    return False


def _detect_step_cut_hole(cmd_prefix: list[int]) -> int | None:
    """Return cut hole ID if `cmd_prefix` is `STEP @k : T := ?h`, else None."""
    if not cmd_prefix or cmd_prefix[0] != STEP_ID:
        return None
    # Find top-level `:=`
    depth = 0
    for i, t in enumerate(cmd_prefix):
        if t == 5:  # (
            depth += 1
        elif t == 6:  # )
            depth = max(0, depth - 1)
        elif depth == 0 and t == ASSIGN_ID:
            kind, hid = _parse_addr_after(cmd_prefix, i + 1)
            if kind == "hole" and hid is not None:
                return hid
            return None
    return None


@dataclass
class _EpisodeTracker:
    """Mutable per-episode state during batched rollout collection."""

    problem_id: str
    family: str
    session: Any
    turns: list[TurnRecord] = field(default_factory=list)
    z3_mirror: list[dict[str, Any]] = field(default_factory=list)
    flat_history: list[int] = field(default_factory=list)
    seen_bans: set[str] = field(default_factory=set)
    dup_ban_count: int = 0
    had_fail: bool = False
    had_back: bool = False
    back_count: int = 0
    recovery_back_count: int = 0
    unforced_back_count: int = 0
    e_term_count: int = 0
    peak_prompt_tokens: int = 0
    done: bool = False

    def get_prompt_tokens(
        self,
        *,
        strip_wit: bool = False,
        flat_cot: bool = False,
    ) -> list[int]:
        if flat_cot:
            toks = list(self.flat_history)
        else:
            toks = list(self.session.snapshot_tokens())
        if strip_wit:
            toks = strip_wit_from_tokens(toks)
        self.peak_prompt_tokens = max(self.peak_prompt_tokens, len(toks))
        return toks

    def record_turn(
        self,
        prompt_tokens: list[int],
        cmd_prefix: list[int],
        old_logprobs: list[float],
        packed_masks: list[bytes | None],
        *,
        emitted_nl: bool = True,
        turn_temperature: float = 0.7,
        max_turns: int,
    ) -> None:
        focus_before = self.session.focus
        if any(t >= 252 for t in cmd_prefix):
            rep_toks_raw, rep_text = self.session.step_tokens([])
        else:
            rep_toks_raw, rep_text = self.session.step_tokens(cmd_prefix)
        rep_toks = list(rep_toks_raw)
        cmd_with_nl = list(cmd_prefix) + [NEWLINE_ID]
        sampled_cmd_tokens = list(cmd_prefix) + ([NEWLINE_ID] if emitted_nl else [])

        # Append to flat chronological history for flat_cot ablation
        self.flat_history.extend(cmd_with_nl)
        self.flat_history.extend(rep_toks)
        self.flat_history.append(NEWLINE_ID)

        turn_idx = len(self.turns)
        is_diag = _is_diagnostic_cmd(cmd_prefix)
        is_back = bool(cmd_prefix and cmd_prefix[0] == BACK_ID)
        is_fail = bool(rep_toks and rep_toks[0] == FAIL_ID)
        is_ban = bool(rep_toks and rep_toks[0] == BAN_ID)

        if is_fail:
            self.had_fail = True
            if (len(rep_toks) >= 2 and rep_toks[1] == E_TERM_ID) or rep_text.startswith("FAIL E_TERM"):
                self.e_term_count += 1

        role = ActionRole.SURVIVING
        if is_back and is_ban:
            self.had_back = True
            self.back_count += 1
            if rep_text in self.seen_bans:
                self.dup_ban_count += 1
            else:
                self.seen_bans.add(rep_text)

            # Locate cut_idx on z3_mirror matching machine.rs BACK semantics
            target_kind, target_id = _parse_addr_after(cmd_prefix, 1)
            cut_idx = self._find_back_cut_idx(target_kind, target_id)
            if cut_idx is not None:
                suffix = self.z3_mirror[cut_idx:]
                has_fail = any(entry["is_fail"] for entry in suffix)
                role = ActionRole.RECOVERY_BACK if has_fail else ActionRole.UNFORCED_BACK
                if has_fail:
                    self.recovery_back_count += 1
                else:
                    self.unforced_back_count += 1
                # Relabel committed attempts in the truncated suffix as ROLLED_BACK_ATTEMPT
                for entry in suffix:
                    if entry["committed"] and entry["turn_idx"] is not None:
                        self.turns[entry["turn_idx"]].role = ActionRole.ROLLED_BACK_ATTEMPT
                # Truncate z3_mirror with root-emptying rule
                has_prior_commit = any(e["committed"] for e in self.z3_mirror[:cut_idx])
                if not has_prior_commit:
                    self.z3_mirror.clear()
                else:
                    self.z3_mirror = self.z3_mirror[:cut_idx]
                    self.z3_mirror.append(
                        {"turn_idx": None, "committed": False, "is_fail": False, "kind": "ban"}
                    )
            else:
                # Fallback if mirror missed mark
                role = ActionRole.RECOVERY_BACK if self.had_fail else ActionRole.UNFORCED_BACK
                if role == ActionRole.RECOVERY_BACK:
                    self.recovery_back_count += 1
                else:
                    self.unforced_back_count += 1
        elif is_diag:
            role = ActionRole.DIAGNOSTIC
            self.z3_mirror.append(
                {"turn_idx": turn_idx, "committed": False, "is_fail": is_fail, "kind": "diag"}
            )
        elif is_fail:
            role = ActionRole.FAILING_TAIL
            self.z3_mirror.append(
                {"turn_idx": turn_idx, "committed": False, "is_fail": True, "kind": "fail"}
            )
        elif _is_mid_branch_learn(cmd_prefix):
            role = ActionRole.SURVIVING
        elif cmd_prefix and cmd_prefix[0] == QED_ID:
            role = ActionRole.SURVIVING
        elif cmd_prefix and cmd_prefix[0] == FOCUS_ID:
            role = ActionRole.DIAGNOSTIC
            self.z3_mirror.append(
                {"turn_idx": turn_idx, "committed": False, "is_fail": False, "kind": "focus"}
            )
        else:
            # Committed STEP / TRY / INTRO / CALL ?h / CALL @k
            role = ActionRole.SURVIVING
            op = cmd_prefix[0] if cmd_prefix else -1
            if op == STEP_ID:
                _, slot_id = _parse_addr_after(cmd_prefix, 1)
                cut_hole = _detect_step_cut_hole(cmd_prefix)
                self.z3_mirror.append(
                    {
                        "turn_idx": turn_idx,
                        "committed": True,
                        "is_fail": False,
                        "kind": "slot",
                        "owner_hole": focus_before,
                        "slot": slot_id,
                        "cut_hole": cut_hole,
                    }
                )
            elif op == CALL_ID:
                kind, target_id = _parse_addr_after(cmd_prefix, 1)
                if kind == "slot":
                    self.z3_mirror.append(
                        {
                            "turn_idx": turn_idx,
                            "committed": True,
                            "is_fail": False,
                            "kind": "slot",
                            "owner_hole": focus_before,
                            "slot": target_id,
                            "cut_hole": None,
                        }
                    )
                else:
                    self.z3_mirror.append(
                        {
                            "turn_idx": turn_idx,
                            "committed": True,
                            "is_fail": False,
                            "kind": "try",
                            "hole": target_id if target_id is not None else focus_before,
                        }
                    )
            else:
                # TRY / INTRO
                _, hid = _parse_addr_after(cmd_prefix, 1)
                self.z3_mirror.append(
                    {
                        "turn_idx": turn_idx,
                        "committed": True,
                        "is_fail": False,
                        "kind": "try",
                        "hole": hid if hid is not None else focus_before,
                    }
                )

        self.turns.append(
            TurnRecord(
                prompt_tokens=prompt_tokens,
                cmd_tokens=sampled_cmd_tokens,
                old_logprobs=old_logprobs,
                packed_masks=packed_masks,
                role=role,
                reply_tokens=rep_toks,
                reply_text=rep_text,
                temperature=float(turn_temperature),
            )
        )
        if self.session.terminated or len(self.turns) >= max_turns:
            self.done = True

    def _find_back_cut_idx(self, target_kind: str | None, target_id: int | None) -> int | None:
        if target_kind == "slot" and target_id is not None:
            for idx in range(len(self.z3_mirror) - 1, -1, -1):
                e = self.z3_mirror[idx]
                if e.get("kind") == "slot" and e.get("slot") == target_id:
                    return idx
        elif target_kind == "hole" and target_id is not None:
            # Phase 1: mark_try(?h)
            for idx in range(len(self.z3_mirror) - 1, -1, -1):
                e = self.z3_mirror[idx]
                if e.get("kind") == "try" and e.get("hole") == target_id:
                    return idx
            # Phase 2: mark_step(?h)
            for idx in range(len(self.z3_mirror) - 1, -1, -1):
                e = self.z3_mirror[idx]
                if e.get("kind") == "slot" and e.get("owner_hole") == target_id:
                    return idx
            # Phase 3: mark_cut(?h)
            for idx in range(len(self.z3_mirror) - 1, -1, -1):
                e = self.z3_mirror[idx]
                if e.get("kind") == "slot" and e.get("cut_hole") == target_id:
                    return idx
        return None

    def finalize(self, *, max_turns: int, backend: str = "track_a") -> EpisodeRollout:
        succeeded = bool(self.session.succeeded)
        ep = EpisodeRollout(
            problem_id=self.problem_id,
            family=self.family,
            turns=self.turns,
            succeeded=succeeded,
            terminated=bool(self.session.terminated),
            had_fail=self.had_fail,
            had_back=self.had_back,
            back_count=self.back_count,
            recovery_back_count=self.recovery_back_count,
            unforced_back_count=self.unforced_back_count,
            recovered_after_back=bool(succeeded and self.had_back),
            e_term_count=self.e_term_count,
            dup_ban_count=self.dup_ban_count,
            peak_prompt_tokens=self.peak_prompt_tokens,
            tracked_axiom_count=int(self.session.tracked_axiom_count),
            final_snapshot=self.session.snapshot_text(),
        )
        ep.reward = compute_episode_reward(ep, max_turns=max_turns, backend=backend)
        return ep


def compute_episode_reward(
    ep: EpisodeRollout,
    *,
    max_turns: int = 24,
    backend: str = "track_a",
) -> float:
    """Domain-aware verifiable reward (Spec Section 7).

    - Track A (`backend="track_a"`): Zero O_SMT penalty on opaque BV leaf goals (sole v1.0 prover).
    - Track B (`backend="lean"`): Zero O_SMT penalty on state-space invariant families
      (`reach_invariants`, `ood_reach_*`, `tb_r1_reach_*`, `StateSpace.*`); heavy penalty
      on tracked `O_SMT` axioms in pure inductive/propositional families so the policy learns
      genuine `IND`/`RW`/`UNFOLD`/`TRY` Lean kernel proofs instead of oracle shortcuts.
    - Clean solves always earn >= recovered solves (preventing fake-mistake hacking),
      while failed episodes penalize repeated identical BANs and unforced BACK thrashing.
    """
    if ep.succeeded:
        if backend == "lean" and ep.tracked_axiom_count > 0:
            fam_l = ep.family.lower()
            allow_smt = ("reach" in fam_l) or ("statespace" in fam_l) or ("inv" in fam_l)
            if not allow_smt:
                return max(0.0, 0.15 - 0.10 * float(ep.tracked_axiom_count))
        brevity = 0.10 * max(0.0, 1.0 - max(0, len(ep.turns) - 4) / float(max(1, max_turns)))
        return 1.0 + brevity
    # Failed episode shaping: penalize repeating banned proposals & unforced rollbacks
    penalty = 0.05 * min(ep.dup_ban_count, 4) + 0.02 * min(ep.unforced_back_count, 4)
    return -penalty


def _sample_from_masked_logits(
    logits_1d: torch.Tensor,  # CPU float32 tensor of shape (256,)
    *,
    mask: list[bool] | None,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> tuple[int, float]:
    """Sample one token and return `(token_id, exact_masked_logprob)`."""
    work = logits_1d.clone()
    if mask is not None:
        mask_t = torch.tensor(mask, dtype=torch.bool)
        work = work.masked_fill(~mask_t, float("-inf"))

    if temperature <= 0.0:
        log_probs = F.log_softmax(work, dim=-1)
        tok = int(torch.argmax(work).item())
        return tok, float(log_probs[tok].item())

    scaled = work / float(temperature)
    log_probs = F.log_softmax(scaled, dim=-1)
    probs = log_probs.exp()

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum - sorted_probs) < top_p
        keep[0] = True
        filtered = sorted_probs.masked_fill(~keep, 0.0)
        denom = float(filtered.sum().item())
        if denom > 0.0:
            filtered = filtered / denom
        pos = int(torch.multinomial(filtered, num_samples=1, generator=generator).item())
        tok = int(sorted_idx[pos].item())
        # Store un-truncated temperature-scaled masked logprob (matches policy gradient step)
        return tok, float(log_probs[tok].item())

    tok = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return tok, float(log_probs[tok].item())


def _resolve_rollout_temperatures(
    group_size: int,
    temperature: float,
    rollout_temperatures: list[float] | None,
) -> list[float]:
    """Expand a per-rollout temperature ladder to exact length `group_size`."""
    if not rollout_temperatures:
        return [float(temperature)] * group_size
    if len(rollout_temperatures) == group_size:
        return [float(t) for t in rollout_temperatures]
    # Split evenly across provided temperatures (e.g. [0.9, 1.25] -> half 0.9, half 1.25)
    out: list[float] = []
    n_t = len(rollout_temperatures)
    for g in range(group_size):
        bucket = min(n_t - 1, (g * n_t) // group_size)
        out.append(float(rollout_temperatures[bucket]))
    return out


@torch.inference_mode()
def collect_batched_rollouts(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    group_size: int = 4,
    device: str | torch.device = "cpu",
    max_turns: int = 16,
    max_cmd_tokens: int = 140,
    temperature: float = 0.7,
    rollout_temperatures: list[float] | None = None,
    post_ban_temperature: float | None = None,
    top_p: float = 0.95,
    use_mask: bool = True,
    strip_wit: bool = False,
    flat_cot: bool = False,
    disable_back: bool = False,
    allow_back_in_flat: bool = False,
    seed: int = 0,
    smt_timeout_ms: int = 3000,
    backend: str = "track_a",
    wit_policy: str = "all",
) -> list[list[EpisodeRollout]]:
    """Collect `group_size` rollouts per problem using batched left-padded KV-cache decoding.

    Supports mixed-temperature exploration within each group (`rollout_temperatures`)
    and a `post_ban_temperature` boost on turns whose snapshot contains a `BAN` tombstone.
    Every `TurnRecord` stores the exact per-turn temperature used so on-policy log-prob
    evaluation matches strictly (`exp(new_lp - old_lp) == 1.0`).
    """
    device_obj = torch.device(device)
    device_type = "cuda" if device_obj.type == "cuda" else "cpu"
    use_amp = device_type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32

    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()
    max_seq_len = int(raw_model.config.max_seq_len)

    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(int(seed))

    group_temps = _resolve_rollout_temperatures(group_size, temperature, rollout_temperatures)

    # Initialize trackers for all (problem, rollout_idx) pairs
    trackers: list[_EpisodeTracker] = []
    tracker_base_temps: list[float] = []
    for prob in problems:
        setup_cmds = prob["setup_cmds"]
        forced_prefix_cmds = prob.get("forced_prefix_cmds") or []
        for g_idx in range(group_size):
            sess = tracett_core.Session(
                max_turns=max(128, max_turns + len(setup_cmds) + len(forced_prefix_cmds) + 4),
                smt_timeout_ms=smt_timeout_ms,
                backend=backend,
                wit_policy=wit_policy,
            )
            for cmd in setup_cmds:
                rep = sess.step_str(cmd)
                if rep.startswith("FAIL"):
                    raise ValueError(f"Setup command failed for {prob['id']}: {cmd!r} -> {rep!r}")
            init_snap = list(sess.snapshot_tokens())
            flat_hist = list(init_snap)
            seen_bans_init: set[str] = set()
            had_fail_init = False
            for fcmd in forced_prefix_cmds:
                ftoks = list(tracett_core.py_tokenize(fcmd))
                rep_raw, rep_txt = sess.step_tokens(ftoks)
                rep_toks = list(rep_raw)
                flat_hist.extend(ftoks)
                flat_hist.append(NEWLINE_ID)
                flat_hist.extend(rep_toks)
                flat_hist.append(NEWLINE_ID)
                if rep_toks and rep_toks[0] == FAIL_ID:
                    had_fail_init = True
                if rep_toks and rep_toks[0] == BAN_ID:
                    seen_bans_init.add(rep_txt)
            trackers.append(
                _EpisodeTracker(
                    problem_id=prob["id"],
                    family=prob["family"],
                    session=sess,
                    flat_history=flat_hist,
                    seen_bans=seen_bans_init,
                    had_fail=had_fail_init,
                )
            )
            tracker_base_temps.append(group_temps[g_idx])

    try:
        while True:
            active_indices = [i for i, tr in enumerate(trackers) if not tr.done]
            if not active_indices:
                break
            active = [trackers[i] for i in active_indices]

            B = len(active)
            prompts: list[list[int]] = []
            zone3_empties: list[bool] = []
            turn_temps: list[float] = []
            max_prompt_cap = max(1, max_seq_len - min(max_cmd_tokens, max_seq_len - 1) - 1)

            for idx_in_all, tr in zip(active_indices, active):
                p_toks = tr.get_prompt_tokens(strip_wit=strip_wit, flat_cot=flat_cot)
                raw_snap = tr.session.snapshot_tokens()
                zone3_empties.append(bool(raw_snap and raw_snap[-1] == Z3_ID))
                base_t = tracker_base_temps[idx_in_all]
                if post_ban_temperature is not None and (BAN_ID in p_toks):
                    t_eff = max(base_t, float(post_ban_temperature)) if base_t > 0.0 else float(post_ban_temperature)
                else:
                    t_eff = base_t
                turn_temps.append(t_eff)
                if len(p_toks) > max_prompt_cap:
                    p_toks = [BOS_ID] + p_toks[-(max_prompt_cap - 1) :]
                prompts.append(p_toks)

            lens = [len(p) for p in prompts]
            max_len = max(lens)
            pad_lens = [max_len - l for l in lens]
            step_budget = min(max_cmd_tokens, max_seq_len - max_len - 1)

            # Build left-padded prefill batch, position_ids, and attention mask
            input_ids = torch.full((B, max_len), PAD_ID, dtype=torch.long, device=device_obj)
            pos_ids = torch.zeros((B, max_len), dtype=torch.long, device=device_obj)
            prefill_mask = torch.zeros((B, 1, max_len, max_len), dtype=torch.bool, device=device_obj)
            causal = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=device_obj))

            for bi, p_toks in enumerate(prompts):
                pl = pad_lens[bi]
                l = lens[bi]
                input_ids[bi, pl:] = torch.tensor(p_toks, dtype=torch.long, device=device_obj)
                pos_ids[bi, pl:] = torch.arange(l, dtype=torch.long, device=device_obj)
                valid_k = torch.arange(max_len, device=device_obj) >= pl
                row_mask = causal & valid_k.unsqueeze(0)
                # Ensure pad query rows attend to themselves (prevents NaN in SDPA)
                if pl > 0:
                    eye_idx = torch.arange(pl, device=device_obj)
                    row_mask[eye_idx, eye_idx] = True
                prefill_mask[bi, 0] = row_mask

            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                logits, kv_cache = raw_model(
                    input_ids,
                    position_ids=pos_ids,
                    attn_mask=prefill_mask,
                    use_cache=True,
                )
            next_logits_cpu = logits[:, -1, :].float().cpu()  # (B, 256)

            cmd_prefixes: list[list[int]] = [[] for _ in range(B)]
            cmd_logprobs: list[list[float]] = [[] for _ in range(B)]
            cmd_masks: list[list[bytes | None]] = [[] for _ in range(B)]
            finished_cmd = [False] * B
            emitted_nl = [False] * B

            for step_idx in range(step_budget):
                next_toks_batch = [PAD_ID] * B
                any_still_open = False

                for bi, tr in enumerate(active):
                    if finished_cmd[bi]:
                        continue
                    t_eff = turn_temps[bi]
                    mask: list[bool] | None = None
                    if use_mask:
                        mask = tr.session.logit_mask(cmd_prefixes[bi])
                        if not cmd_prefixes[bi]:
                            if mask[FOCUS_ID] and not any(tr.session.logit_mask([FOCUS_ID])):
                                mask[FOCUS_ID] = False
                            if mask[BACK_ID] and (
                                zone3_empties[bi]
                                or disable_back
                                or (flat_cot and not allow_back_in_flat)
                            ):
                                mask[BACK_ID] = False
                        if not any(mask):
                            finished_cmd[bi] = True
                            continue
                        if step_idx == step_budget - 1 and mask[NEWLINE_ID]:
                            # Force clean newline close on last allowed token
                            nl_logits = next_logits_cpu[bi].masked_fill(
                                ~torch.tensor(mask, dtype=torch.bool), float("-inf")
                            )
                            if t_eff > 0.0:
                                nl_logits = nl_logits / float(t_eff)
                            nl_logp = float(F.log_softmax(nl_logits, dim=-1)[NEWLINE_ID].item())
                            cmd_logprobs[bi].append(nl_logp)
                            cmd_masks[bi].append(_pack_bool_mask(mask))
                            finished_cmd[bi] = True
                            emitted_nl[bi] = True
                            continue

                    tok, lp = _sample_from_masked_logits(
                        next_logits_cpu[bi],
                        mask=mask,
                        temperature=t_eff,
                        top_p=top_p,
                        generator=cpu_gen,
                    )
                    cmd_logprobs[bi].append(lp)
                    cmd_masks[bi].append(_pack_bool_mask(mask) if mask is not None else None)
                    if tok == NEWLINE_ID:
                        finished_cmd[bi] = True
                        emitted_nl[bi] = True
                    else:
                        cmd_prefixes[bi].append(tok)
                        next_toks_batch[bi] = tok
                        any_still_open = True

                if not any_still_open or step_idx + 1 >= step_budget:
                    break

                # Batched 1-token incremental KV-cache step on GPU/CPU
                tok_t = torch.tensor(next_toks_batch, dtype=torch.long, device=device_obj).unsqueeze(1)
                cur_pos = torch.tensor(
                    [lens[bi] + step_idx for bi in range(B)], dtype=torch.long, device=device_obj
                ).unsqueeze(1)
                total_k = max_len + step_idx + 1
                k_arange = torch.arange(total_k, device=device_obj).unsqueeze(0)
                pad_t = torch.tensor(pad_lens, dtype=torch.long, device=device_obj).unsqueeze(1)
                step_mask = (k_arange >= pad_t).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, total_k)

                with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                    step_logits, kv_cache = raw_model(
                        tok_t,
                        position_ids=cur_pos,
                        attn_mask=step_mask,
                        kv_cache=kv_cache,
                        use_cache=True,
                    )
                next_logits_cpu = step_logits[:, -1, :].float().cpu()

            # Step each active session with its sampled command (parallelized across warm Lean pool)
            if backend == "lean" and len(active) > 1:
                def _step_one(bi_tr: tuple[int, _EpisodeTracker]) -> None:
                    bi, tr = bi_tr
                    tr.record_turn(
                        prompt_tokens=prompts[bi],
                        cmd_prefix=cmd_prefixes[bi],
                        old_logprobs=cmd_logprobs[bi],
                        packed_masks=cmd_masks[bi],
                        emitted_nl=emitted_nl[bi],
                        turn_temperature=turn_temps[bi],
                        max_turns=max_turns,
                    )

                with ThreadPoolExecutor(max_workers=min(4, len(active))) as pool:
                    list(pool.map(_step_one, enumerate(active)))
            else:
                for bi, tr in enumerate(active):
                    tr.record_turn(
                        prompt_tokens=prompts[bi],
                        cmd_prefix=cmd_prefixes[bi],
                        old_logprobs=cmd_logprobs[bi],
                        packed_masks=cmd_masks[bi],
                        emitted_nl=emitted_nl[bi],
                        turn_temperature=turn_temps[bi],
                        max_turns=max_turns,
                    )
    finally:
        raw_model.train(was_training)

    # Finalize and group by problem
    groups: list[list[EpisodeRollout]] = []
    idx = 0
    for _ in problems:
        group = [
            trackers[idx + g].finalize(max_turns=max_turns, backend=backend)
            for g in range(group_size)
        ]
        idx += group_size
        # Compute group-normalized advantages
        rewards = [ep.reward for ep in group]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        for ep in group:
            ep.advantage = (ep.reward - mean_r) / (std_r + 1e-6) if std_r > 1e-8 else 0.0
        groups.append(group)
    return groups


def compute_turn_policy_logprobs(
    model: TraceTTLM,
    turn: TurnRecord,
    *,
    device: torch.device,
    temperature: float | None = None,
    amp_dtype: torch.dtype,
    use_amp: bool,
    return_entropy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute exact on-policy per-token log-probabilities (and optional entropy) for `turn.cmd_tokens`.

    When `temperature` is `None`, uses `turn.temperature` (exact per-turn sampling temperature).
    """
    eff_temp = turn.temperature if temperature is None else float(temperature)
    seq = turn.prompt_tokens + turn.cmd_tokens
    max_seq_len = int(getattr(model, "_orig_mod", model).config.max_seq_len)
    cmd_len = len(turn.cmd_tokens)
    if len(seq) > max_seq_len + 1:
        seq = [BOS_ID] + seq[-(max_seq_len):]
    inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(seq[-cmd_len:], dtype=torch.long, device=device)

    device_type = "cuda" if device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
        logits = model(inp)
    cmd_logits = logits[0, -cmd_len:, :].float()  # (cmd_len, 256)

    # Apply the exact sampling logit masks so ratio = exp(new_lp - old_lp) is 100% on-policy!
    masked_logits = cmd_logits.clone()
    for t_idx, packed in enumerate(turn.packed_masks[:cmd_len]):
        if packed is not None:
            m = _unpack_bool_mask(packed, device=device)
            masked_logits[t_idx] = masked_logits[t_idx].masked_fill(~m, float("-inf"))

    if eff_temp > 0.0:
        masked_logits = masked_logits / float(eff_temp)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    selected = log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    if return_entropy:
        probs = log_probs.exp()
        safe_lp = torch.where(probs > 0.0, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_lp).sum(dim=-1)
        return selected, entropy
    return selected


def grpo_update_step(
    model: TraceTTLM,
    ref_model: TraceTTLM | None,
    optimizer: torch.optim.Optimizer,
    groups: list[list[EpisodeRollout]],
    *,
    device: torch.device,
    temperature: float = 0.7,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
    entropy_coef: float = 0.0,
    rollback_mode: str = "sign_aware",
    grad_clip: float = 1.0,
    ppo_epochs: int = 1,
) -> dict[str, float]:
    """Perform `ppo_epochs` of sign-aware (or naive) clipped GRPO updates on collected groups."""
    device_type = "cuda" if device.type == "cuda" else "cpu"
    use_amp = device_type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32

    # Gather all weighted `(turn, advantage, weight)` items
    weighted_items: list[tuple[TurnRecord, float, float]] = []
    for group in groups:
        for ep in group:
            if ep.advantage == 0.0:
                continue
            for turn in ep.turns:
                w = compute_turn_weight(turn.role, ep.advantage, rollback_mode=rollback_mode)
                if w > 0.0 and len(turn.cmd_tokens) > 0:
                    weighted_items.append((turn, ep.advantage, w))

    if not weighted_items:
        return {"pg_loss": 0.0, "kl": 0.0, "entropy": 0.0, "grad_norm": 0.0, "active_turns": 0, "active_tokens": 0}

    # Precompute frozen reference log-probs once if kl_beta > 0 (using each turn's exact sampling temp)
    ref_lps_list: list[torch.Tensor | None] = []
    if ref_model is not None and kl_beta > 0.0:
        ref_model.eval()
        with torch.inference_mode():
            for turn, _, _ in weighted_items:
                rlp = compute_turn_policy_logprobs(
                    ref_model,
                    turn,
                    device=device,
                    temperature=None,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
                assert isinstance(rlp, torch.Tensor)
                ref_lps_list.append(rlp.detach())
    else:
        ref_lps_list = [None] * len(weighted_items)

    total_tokens = sum(len(t.cmd_tokens) for t, _, _ in weighted_items)
    total_pg_loss = 0.0
    total_kl = 0.0
    total_ent = 0.0
    last_grad_norm = 0.0

    model.train()
    for _ in range(ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_pg = 0.0
        epoch_kl = 0.0
        epoch_ent = 0.0

        for (turn, adv, w), ref_lp in zip(weighted_items, ref_lps_list):
            if entropy_coef > 0.0:
                out_lp_ent = compute_turn_policy_logprobs(
                    model,
                    turn,
                    device=device,
                    temperature=None,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                    return_entropy=True,
                )
                assert isinstance(out_lp_ent, tuple)
                new_lp, ent_vec = out_lp_ent
            else:
                new_lp_only = compute_turn_policy_logprobs(
                    model,
                    turn,
                    device=device,
                    temperature=None,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
                assert isinstance(new_lp_only, torch.Tensor)
                new_lp = new_lp_only
                ent_vec = None
            old_lp = torch.tensor(turn.old_logprobs[: len(turn.cmd_tokens)], dtype=torch.float32, device=device)

            # Clamp log-ratio for fp16/numerical safety
            log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
            ratio = log_ratio.exp()
            adv_t = float(adv)
            surr1 = ratio * adv_t
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            pg_vec = -torch.minimum(surr1, surr2) * float(w)
            loss_vec = pg_vec

            if ref_lp is not None and kl_beta > 0.0:
                # Non-negative Schulman k3 KL estimator: exp(ref - new) - (ref - new) - 1
                delta = (ref_lp - new_lp).clamp(-10.0, 10.0)
                kl_vec = (delta.exp() - delta - 1.0) * float(w)
                loss_vec = loss_vec + kl_beta * kl_vec
                epoch_kl += float(kl_vec.sum().item())

            if ent_vec is not None and entropy_coef > 0.0:
                loss_vec = loss_vec - entropy_coef * ent_vec * float(w)
                epoch_ent += float((ent_vec * float(w)).sum().item())

            epoch_pg += float(pg_vec.sum().item())
            scaled = loss_vec.sum() / float(max(1, total_tokens))
            scaled.backward()

        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        last_grad_norm = float(grad_norm_t.item())
        if math.isfinite(last_grad_norm):
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        total_pg_loss = epoch_pg / float(max(1, total_tokens))
        total_kl = epoch_kl / float(max(1, total_tokens))
        total_ent = epoch_ent / float(max(1, total_tokens))

    return {
        "pg_loss": total_pg_loss,
        "kl": total_kl,
        "entropy": total_ent,
        "grad_norm": last_grad_norm,
        "active_turns": len(weighted_items),
        "active_tokens": total_tokens,
    }


# ============================================================================
# AZR-Style Hard Curriculum & Proposer-Solver Problem Generator
# ============================================================================


def _propose_hard_hex_problem(rng: random.Random, idx: int) -> dict[str, Any]:
    """Propose hard constant-folding & composed BV bit-hacks (AZR frontier tasks)."""
    width = rng.choice(BV_WIDTHS)
    bvt = fmt_bv_type(width)
    mask_all = (1 << width) - 1
    kind = rng.choice(["add_sub_fold", "mask_or_mask", "double_div_pow2", "double_mul_pow2", "xor_mask_fold"])

    if kind == "add_sub_fold":
        a = rng.randint(16, min(mask_all, 0xFFFF))
        b = rng.randint(1, min(a - 1, 0xFF))
        l0 = f"LEARN L0 : (-> {bvt} {bvt}) := (lam {bvt} (sub (add ^0 {fmt_bv(width, a)}) {fmt_bv(width, b)}))"
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"
    elif kind == "mask_or_mask":
        m1 = rng.randint(0x10, min(mask_all, 0xFFFF))
        c1 = rng.randint(1, min(mask_all, 0xFF))
        m2 = rng.randint(0x10, min(mask_all, 0xFF))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (band (bor (band ^0 {fmt_bv(width, m1)}) {fmt_bv(width, c1)}) {fmt_bv(width, m2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))"
    elif kind == "double_div_pow2":
        s1 = rng.randint(1, max(1, width // 2 - 1))
        s2 = rng.randint(1, max(1, width - s1 - 1))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (div (div ^0 {fmt_bv(width, 1 << s1)}) {fmt_bv(width, 1 << s2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"
    elif kind == "double_mul_pow2":
        s1 = rng.randint(1, max(1, width // 2 - 1))
        s2 = rng.randint(1, max(1, width - s1 - 1))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (mul (mul ^0 {fmt_bv(width, 1 << s1)}) {fmt_bv(width, 1 << s2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"
    else:
        c1 = rng.randint(16, min(mask_all, 0xFF))
        c2 = rng.randint(1, min(mask_all, 0xFF))
        l0 = (
            f"LEARN L0 : (-> {bvt} {bvt}) := "
            f"(lam {bvt} (bxor (bxor ^0 {fmt_bv(width, c1)}) {fmt_bv(width, c2)}))"
        )
        goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N2)))"

    # Kernel-verify setup commands before accepting into AZR curriculum
    sess = tracett_core.Session()
    assert sess.step_str(l0) == "OK", f"Invalid proposed L0: {l0}"
    assert sess.step_str(goal) == "OK", f"Invalid proposed GOAL: {goal}"
    return {
        "id": f"azr_{kind}_{idx:05d}",
        "family": "unary_bithack",
        "setup_cmds": [l0, goal],
    }


RUNG1_TEMPLATES: tuple[str, ...] = (
    "ood_bithack_mask_compose",
    "r1_sub_add_mul_pow2",
    "r1_bor_bor_mul_pow2",
    "r1_bxor_bxor_mul_pow2",
    "r1_add_add_const_fold",
    "r1_relu_sub_c",
    "r1_div_pow2_add_add_fold",
)

RUNG2_TEMPLATES: tuple[str, ...] = OOD_TEMPLATES

RUNG3_TEMPLATES: tuple[str, ...] = (
    "r3_triple_shift_fold",
    "r3_clet_add_fold",
    "r3_mask_shift_xor_fold",
    "r3_abs_plus_fold",
)


def _rand_nonzero_bv(rng: random.Random, w: int) -> int:
    mask = bv_mask(w)
    u = rng.random()
    if u < 0.35:
        return rng.randint(1, min(mask, 0xFF))
    if u < 0.70:
        return rng.randint(1, min(mask, 0xFFFF))
    return rng.randint(1, mask)


def sample_rung1_problem(rng: random.Random, idx: int, kind: str | None = None) -> dict[str, Any]:
    """Rung 1: Bridging / 1-edit OOD variations where sft_v2 has non-zero pass@16 support."""
    if kind is None:
        kind = rng.choice(RUNG1_TEMPLATES)
    if kind == "ood_bithack_mask_compose":
        spec = sample_ood_problem(rng, "ood_bithack_mask_compose")
        gold_cmds = [
            f"STEP @0 : (Code {spec.in_type} {spec.out_type}) := {spec.gold_code}",
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "CALL ?1 := O_SMT",
            "TRY ?2 := decide",
            "QED",
        ]
        return {
            "id": f"r1_bithack_mask_{idx:05d}",
            "family": "ood_bithack_mask_compose",
            "rung": 1,
            "setup_cmds": list(spec.setup_cmds),
            "gold_cmds": gold_cmds,
        }

    w = rng.choice(BV_WIDTHS)
    bvt = fmt_bv_type(w)
    mask = bv_mask(w)

    if kind == "r1_sub_add_mul_pow2":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 - c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(sub (add (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = (c1 - c2) & mask
        gold_code = (
            f"(c_op add (c_op shl (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    elif kind == "r1_bor_bor_mul_pow2":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while (c1 | c2) == mask or (c1 | c2) == (c1 & c2):
            c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        spec_expr = f"(bor (bor (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = c1 | c2
        gold_code = (
            f"(c_op bor (c_op shl (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    elif kind == "r1_bxor_bxor_mul_pow2":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while (c1 ^ c2) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(bxor (bxor (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = c1 ^ c2
        gold_code = (
            f"(c_op bxor (c_op shl (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    elif kind == "r1_add_add_const_fold":
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (add ^0 {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = (c1 + c2) & mask
        gold_code = f"(c_op add (c_var N0) (c_const {fmt_bv(w, folded)}))"
        bound = 2
    elif kind == "r1_div_pow2_add_add_fold":
        k = rng.randint(1, w - 1)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (add (div ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        folded = (c1 + c2) & mask
        gold_code = (
            f"(c_op add (c_op lshr (c_var N0) (c_const {fmt_bv(w, k)})) "
            f"(c_const {fmt_bv(w, folded)}))"
        )
        bound = 3
    else:  # r1_relu_sub_c
        c = _rand_nonzero_bv(rng, w)
        spec_expr = f"(sub (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} ^0) {fmt_bv(w, c)})"
        gold_code = (
            f"(c_op sub (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const {fmt_bv(w, w - 1)})))) "
            f"(c_const {fmt_bv(w, c)}))"
        )
        bound = 5

    l0 = f"LEARN L0 : (-> {bvt} {bvt}) := (lam {bvt} {spec_expr})"
    goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {fmt_nat(bound)})))"
    sess = tracett_core.Session()
    assert sess.step_str(l0) == "OK", f"Invalid R1 L0: {l0}"
    assert sess.step_str(goal) == "OK", f"Invalid R1 GOAL: {goal}"
    gold_cmds = [
        f"STEP @0 : (Code {bvt} {bvt}) := {gold_code}",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]
    return {
        "id": f"{kind}_{idx:05d}",
        "family": kind,
        "rung": 1,
        "setup_cmds": [l0, goal],
        "gold_cmds": gold_cmds,
    }


def sample_rung2_problem(rng: random.Random, idx: int, kind: str | None = None) -> dict[str, Any]:
    """Rung 2: Target 2-step OOD compositions & chained EVAL folds."""
    spec = sample_ood_problem(rng, kind)
    return {
        "id": f"r2_{spec.family}_{idx:05d}",
        "family": spec.family,
        "rung": 2,
        "setup_cmds": list(spec.setup_cmds),
    }


def sample_rung3_problem(rng: random.Random, idx: int, kind: str | None = None) -> dict[str, Any]:
    """Rung 3: Harder multi-stage compositions (3-op folds & c_let + constant-folding mixes)."""
    if kind is None:
        kind = rng.choice(RUNG3_TEMPLATES)
    w = rng.choice(BV_WIDTHS)
    bvt = fmt_bv_type(w)
    mask = bv_mask(w)

    if kind == "r3_triple_shift_fold":
        k = rng.randint(1, w - 1)
        c1, c2, c3 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 - c2 + c3) & mask) == 0:
            c3 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (sub (add (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)}) {fmt_bv(w, c3)})"
        bound = 3
    elif kind == "r3_clet_add_fold":
        c1, c2, c3 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c2 - c3) & mask) == 0:
            c3 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (mul (add ^0 {fmt_bv(w, c1)}) (add ^0 {fmt_bv(w, c1)})) (sub {fmt_bv(w, c2)} {fmt_bv(w, c3)}))"
        bound = 4
    elif kind == "r3_mask_shift_xor_fold":
        k = rng.randint(1, w - 1)
        m = _rand_nonzero_bv(rng, w)
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while (c1 ^ c2) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(bxor (bxor (band (lshr ^0 {fmt_bv(w, k)}) {fmt_bv(w, m)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        bound = 4
    else:  # r3_abs_plus_fold
        c1, c2 = _rand_nonzero_bv(rng, w), _rand_nonzero_bv(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_nonzero_bv(rng, w)
        spec_expr = f"(add (add (ite (sltb ^0 {fmt_bv(w, 0)}) (sub {fmt_bv(w, 0)} ^0) ^0) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        bound = 5

    l0 = f"LEARN L0 : (-> {bvt} {bvt}) := (lam {bvt} {spec_expr})"
    goal = f"GOAL ?0 : (sig (Code {bvt} {bvt}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {fmt_nat(bound)})))"
    sess = tracett_core.Session()
    assert sess.step_str(l0) == "OK", f"Invalid R3 L0: {l0}"
    assert sess.step_str(goal) == "OK", f"Invalid R3 GOAL: {goal}"
    return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 3, "setup_cmds": [l0, goal]}


class GradualOODCurriculum:
    """3-Rung Gradual Compositional Curriculum with dynamic AZR frontier advancement.

    Tracks per-rung solve EMA and shifts probability mass upward:
      - Stage 0 (init):         R1=0.55, R2=0.25, R3=0.05, ID=0.15
      - Stage 1 (R1 EMA >= 0.55): R1=0.25, R2=0.50, R3=0.10, ID=0.15
      - Stage 2 (R2 EMA >= 0.45): R1=0.15, R2=0.45, R3=0.25, ID=0.15
    Maintains an AZR frontier replay buffer (`0 < pass_rate < 1`) and strictly excludes
    all eval specs in `eval_exclude_keys`.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        replay_prob: float = 0.30,
        max_buffer: int = 256,
        ema_alpha: float = 0.25,
        r1_advance_thresh: float = 0.55,
        r2_advance_thresh: float = 0.45,
        eval_exclude_keys: set[str] | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.replay_prob = replay_prob
        self.max_buffer = max_buffer
        self.ema_alpha = ema_alpha
        self.r1_advance_thresh = r1_advance_thresh
        self.r2_advance_thresh = r2_advance_thresh
        self.eval_exclude_keys = eval_exclude_keys or set()
        self.frontier_buffer: list[dict[str, Any]] = []
        self.rung_ema: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.rung_seen: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self.stage: int = 0
        self._counter = 0

    @property
    def rung_weights(self) -> tuple[float, float, float, float]:
        """Return `(w_r1, w_r2, w_r3, w_id)` for the active curriculum stage."""
        if self.stage == 0:
            return (0.55, 0.25, 0.05, 0.15)
        if self.stage == 1:
            return (0.25, 0.50, 0.10, 0.15)
        return (0.15, 0.45, 0.25, 0.15)

    def _sample_fresh(self) -> dict[str, Any]:
        w1, w2, w3, _ = self.rung_weights
        for _ in range(32):
            self._counter += 1
            u = self.rng.random()
            if u < w1:
                prob = sample_rung1_problem(self.rng, self._counter)
            elif u < w1 + w2:
                prob = sample_rung2_problem(self.rng, self._counter)
            elif u < w1 + w2 + w3:
                prob = sample_rung3_problem(self.rng, self._counter)
            else:
                fam = self.rng.choice(["unary_bithack", "multi_arg_dag", "cross_width", "modular_cut"])
                spec = sample_problem(fam, self.rng)
                prob = {
                    "id": f"id_{fam}_{self._counter:05d}",
                    "family": fam,
                    "rung": 0,
                    "setup_cmds": list(spec.setup_cmds),
                }
            key = "\n".join(prob["setup_cmds"])
            if key not in self.eval_exclude_keys:
                return prob
        raise RuntimeError("GradualOODCurriculum exhausted exclusion attempts")

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.frontier_buffer and self.rng.random() < self.replay_prob:
                out.append(self.rng.choice(self.frontier_buffer))
            else:
                out.append(self._sample_fresh())
        return out

    def update_frontier(self, problems: list[dict[str, Any]], groups: list[list[EpisodeRollout]]) -> None:
        for prob, group in zip(problems, groups):
            solved = sum(1 for ep in group if ep.succeeded)
            pass_rate = solved / float(max(1, len(group)))
            rung = int(prob.get("rung", 0))
            if rung in (1, 2, 3):
                if self.rung_seen[rung] == 0:
                    self.rung_ema[rung] = pass_rate
                else:
                    self.rung_ema[rung] = (
                        (1.0 - self.ema_alpha) * self.rung_ema[rung] + self.ema_alpha * pass_rate
                    )
                self.rung_seen[rung] += 1
            if 0 < solved < len(group):
                if all(p["setup_cmds"] != prob["setup_cmds"] for p in self.frontier_buffer):
                    self.frontier_buffer.append(prob)
                    if len(self.frontier_buffer) > self.max_buffer:
                        self.frontier_buffer.pop(0)

        # Dynamic stage advancement with gentle hysteresis
        if self.stage == 0 and self.rung_seen[1] >= 4 and self.rung_ema[1] >= self.r1_advance_thresh:
            self.stage = 1
        elif self.stage == 1 and self.rung_seen[2] >= 4 and self.rung_ema[2] >= self.r2_advance_thresh:
            self.stage = 2
        elif self.stage == 1 and self.rung_seen[1] >= 6 and self.rung_ema[1] < self.r1_advance_thresh - 0.20:
            self.stage = 0


# ============================================================================
# Milestone 5 Phase 5.4: Track-B 3-Rung Gradual Compositional OOD Curriculum
# ============================================================================

TB_RUNG1_TEMPLATES: tuple[str, ...] = (
    "tb_r1_imp_chain_and",
    "tb_r1_or_imp_map",
    "tb_r1_or_cases_elim",
    "tb_r1_dne_contrapositive",
    "tb_r1_unwrapped_nat_add_zero",
    "tb_r1_unwrapped_list_concat_nil",
    "tb_r1_reach_guarded_clamp",
)

TB_RUNG2_TEMPLATES: tuple[str, ...] = (
    "tb_r2_nat_refl_zero_left",
    "tb_r2_unwrapped_nat_mul_id",
    "tb_r2_prop_and_comm_padded",
    "tb_r2_prop_or_assoc_padded",
    "tb_r2_list_nil_left_refl",
    "tb_r2_list_cons_inj_padded",
)

TB_RUNG3_TEMPLATES: tuple[str, ...] = (
    "tb_r3_prop_or_assoc_rl",
    "tb_r3_prop_and_assoc",
    "tb_r3_ood_mix",
)


def _tb_wrap_pi_props(n: int, body: str) -> str:
    cur = body
    for _ in range(n):
        cur = f"(pi Prop {cur})"
    return cur


def _tb_wrap_arrows(prems: list[str], ret: str) -> str:
    cur = ret
    for p in reversed(prems):
        cur = f"(-> {p} {cur})"
    return cur


def sample_tb_rung1_problem(
    rng: random.Random,
    idx: int,
    template: str | None = None,
) -> dict[str, Any]:
    """Sample a Track-B Rung-1 problem (high-signal frontier + 1-edit unwrapped bridges)."""
    from tracett_lm.datagen_track_b import (
        fmt_int,
        fmt_nat as tb_fmt_nat,
        sample_track_b_problem,
    )

    kind = template or rng.choice(TB_RUNG1_TEMPLATES)

    if kind in ("tb_r1_imp_chain_and", "tb_r1_or_imp_map", "tb_r1_or_cases_elim", "tb_r1_dne_contrapositive"):
        target_tpl = kind.replace("tb_r1_", "")
        for _ in range(128):
            sp = sample_track_b_problem("prop_logic", rng)
            if sp.template == target_tpl:
                return {
                    "id": f"{kind}_{idx:05d}",
                    "family": kind,
                    "rung": 1,
                    "setup_cmds": list(sp.setup_cmds),
                }
        sp = sample_track_b_problem("prop_logic", rng)
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": list(sp.setup_cmds)}

    if kind == "tb_r1_unwrapped_nat_add_zero":
        # Direct unwrapped Nat `add x N0` (NO `LEARN L0` wrapper — bridges to `Init.Data.Nat.add_zero`!)
        k = rng.randint(0, 63)
        ks = tb_fmt_nat(k)
        if k == 0 or rng.random() < 0.35:
            goal = "GOAL ?0 : (pi Nat (Eq _ (add ^0 N0) ^0))"
        else:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add (add ^0 N0) {ks}) (add ^0 {ks})))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": [goal]}

    if kind == "tb_r1_unwrapped_list_concat_nil":
        # Direct unwrapped `concat xs (nil T)` (NO `LEARN L0` — bridges to `Init.Data.List.append_nil`!)
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        nil_e = f"(nil {elem_ty})"
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat ^0 {nil_e}) ^0))"
        else:
            c = tb_fmt_nat(rng.randint(0, 31)) if elem_ty == "Nat" else (
                fmt_int(rng.randint(-15, 15)) if elem_ty == "Int" else rng.choice(["true", "false"])
            )
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat (concat ^0 {nil_e}) (cons {c} {nil_e})) (concat ^0 (cons {c} {nil_e}))))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": [goal]}

    # tb_r1_reach_guarded_clamp: guarded decrement-or-reset & 3-mode range invariants
    mode = rng.choice(["dec_clamp", "inc_reset", "three_mode_range"])
    if mode == "dec_clamp":
        lo = rng.randint(-10, 10)
        hi = lo + rng.randint(3, 18)
        d = rng.randint(1, 3)
        guard_lo = lo + d - 1
        l0 = (
            f"LEARN L0 : (StepRel Int) := "
            f"(lam Int (lam Int (Or (And (Lt {fmt_int(guard_lo)} ^1) (Eq _ ^0 (sub ^1 {fmt_int(d)}))) "
            f"(Eq _ ^0 {fmt_int(hi)}))))"
        )
        inv = f"(lam Int (And (Le {fmt_int(lo)} ^0) (Le ^0 {fmt_int(hi)})))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(hi)} {inv})"
    elif mode == "inc_reset":
        lo = rng.randint(-15, 15)
        s0 = lo + rng.randint(0, 6)
        d = rng.randint(1, 8)
        l0 = (
            f"LEARN L0 : (StepRel Int) := "
            f"(lam Int (lam Int (Or (Eq _ ^0 (add ^1 {fmt_int(d)})) (Eq _ ^0 {fmt_int(s0)}))))"
        )
        inv = f"(lam Int (Le {fmt_int(lo)} ^0))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv})"
    else:
        lo = rng.randint(-12, 12)
        v1 = lo + rng.randint(0, 4)
        v2 = v1 + rng.randint(1, 6)
        v3 = v2 + rng.randint(1, 6)
        hi = v3 + rng.randint(0, 4)
        l0 = (
            f"LEARN L0 : (StepRel Int) := "
            f"(lam Int (lam Int (Or (Eq _ ^0 {fmt_int(v1)}) "
            f"(Or (Eq _ ^0 {fmt_int(v2)}) (Eq _ ^0 {fmt_int(v3)})))))"
        )
        inv = f"(lam Int (And (Le {fmt_int(lo)} ^0) (Le ^0 {fmt_int(hi)})))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(v2)} {inv})"
    return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 1, "setup_cmds": [l0, goal]}


def sample_tb_rung2_problem(
    rng: random.Random,
    idx: int,
    template: str | None = None,
) -> dict[str, Any]:
    """Sample a Track-B Rung-2 problem (unwrapped Nat/List identities, direct refl, And/Or struct)."""
    from tracett_lm.datagen_track_b import fmt_int, fmt_nat as tb_fmt_nat

    kind = template or rng.choice(TB_RUNG2_TEMPLATES)

    if kind == "tb_r2_nat_refl_zero_left":
        k = rng.randint(0, 31)
        ks = tb_fmt_nat(k)
        expr = f"(add ^0 {ks})" if k > 0 else "^0"
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add N0 {expr}) {expr}))"
        else:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (mul N0 {expr}) N0))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_unwrapped_nat_mul_id":
        k = rng.randint(0, 31)
        ks = tb_fmt_nat(k)
        if rng.random() < 0.5:
            lhs = f"(add (mul ^0 N1) {ks})" if k > 0 else "(mul ^0 N1)"
            rhs = f"(add ^0 {ks})" if k > 0 else "^0"
            goal = f"GOAL ?0 : (pi Nat (Eq _ {lhs} {rhs}))"
        else:
            lhs = f"(add (mul ^0 N0) {ks})" if k > 0 else "(mul ^0 N0)"
            rhs = ks if k > 0 else "N0"
            goal = f"GOAL ?0 : (pi Nat (Eq _ {lhs} {rhs}))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_prop_and_comm_padded":
        n_vars = rng.randint(2, 5)
        a_i, b_i = rng.sample(range(n_vars), 2)
        a, b = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.4 else []) + [f"(And {a} {b})"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(And {b} {a})'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_prop_or_assoc_padded":
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}", f"^{n_vars - 1 - c_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.35 else []) + [f"(Or (Or {a} {b}) {c})"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(Or {a} (Or {b} {c}))'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    if kind == "tb_r2_list_nil_left_refl":
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        nil_e = f"(nil {elem_ty})"
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat {nil_e} ^0) ^0))"
        else:
            c = tb_fmt_nat(rng.randint(0, 31)) if elem_ty == "Nat" else (
                fmt_int(rng.randint(-15, 15)) if elem_ty == "Int" else rng.choice(["true", "false"])
            )
            goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat {nil_e} (cons {c} ^0)) (cons {c} ^0)))"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}

    # tb_r2_list_cons_inj_padded
    elem_ty = rng.choice(["Nat", "Int", "Bool"])
    list_ty = f"(List {elem_ty})"
    if elem_ty == "Nat" and rng.random() < 0.5:
        k = rng.randint(1, 31)
        ks = tb_fmt_nat(k)
        goal = (
            f"GOAL ?0 : (pi Nat (pi Nat (pi {list_ty} (pi {list_ty} "
            f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ (add ^3 {ks}) (add ^2 {ks})))))))"
        )
    else:
        goal = (
            f"GOAL ?0 : (pi {elem_ty} (pi {elem_ty} (pi {list_ty} (pi {list_ty} "
            f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ ^3 ^2))))))"
        )
    return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 2, "setup_cmds": [goal]}


def sample_tb_rung3_problem(
    rng: random.Random,
    idx: int,
    template: str | None = None,
) -> dict[str, Any]:
    """Sample a Track-B Rung-3 deep compositional problem."""
    from tracett_lm.datagen_track_b import sample_track_b_ood_problem

    kind = template or rng.choice(TB_RUNG3_TEMPLATES)

    if kind == "tb_r3_prop_or_assoc_rl":
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}", f"^{n_vars - 1 - c_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.3 else []) + [f"(Or {a} (Or {b} {c}))"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(Or (Or {a} {b}) {c})'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 3, "setup_cmds": [goal]}

    if kind == "tb_r3_prop_and_assoc":
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}", f"^{n_vars - 1 - c_i}"
        prems = ([f"^{n_vars - 1 - rng.randrange(n_vars)}"] if rng.random() < 0.3 else []) + [f"(And (And {a} {b}) {c})"]
        goal = f"GOAL ?0 : {_tb_wrap_pi_props(n_vars, _tb_wrap_arrows(prems, f'(And {a} (And {b} {c}))'))}"
        return {"id": f"{kind}_{idx:05d}", "family": kind, "rung": 3, "setup_cmds": [goal]}

    # tb_r3_ood_mix
    sp = sample_track_b_ood_problem(rng)
    return {"id": f"tb_r3_{sp.family}_{idx:05d}", "family": sp.family, "rung": 3, "setup_cmds": list(sp.setup_cmds)}


class TrackBGradualOODCurriculum:
    """3-Rung Gradual Compositional OOD Curriculum for Track B (Lean 4) with AZR frontier replay.

    Strictly excludes held-out Track-B ID eval (`eval_problems.jsonl`), held-out Track-B OOD
    eval (`ood_eval_problems.jsonl`), the 5 Track-B Spec Worked Examples, and the 30 curated
    Lean 4 `Init.Core`/`Init.Data` transfer benchmark theorems.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        replay_prob: float = 0.25,
        max_buffer: int = 256,
        eval_exclude_keys: set[str] | None = None,
        ema_alpha: float = 0.25,
        r1_advance_thresh: float = 0.55,
        r2_advance_thresh: float = 0.45,
    ) -> None:
        self.rng = random.Random(seed)
        self.replay_prob = replay_prob
        self.max_buffer = max_buffer
        self.eval_exclude_keys = set(eval_exclude_keys or ())
        self.ema_alpha = ema_alpha
        self.r1_advance_thresh = r1_advance_thresh
        self.r2_advance_thresh = r2_advance_thresh
        self.frontier_buffer: list[dict[str, Any]] = []
        self.stage: int = 0
        self.rung_ema: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.rung_seen: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._counter = 0

        # Always exclude Spec Worked Examples and ALL 105 Lean extended transfer benchmark theorems!
        try:
            from tracett_lm.lean_bench_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
            for row in LEAN_EXTENDED_TRANSFER_BENCHMARK:
                self.eval_exclude_keys.add("\n".join(row["setup_cmds"]))
        except Exception:
            pass
        try:
            from tracett_lm.workbench import SPEC_WORKED_EXAMPLES
            for ex in SPEC_WORKED_EXAMPLES:
                if ex.get("backend") == "lean":
                    self.eval_exclude_keys.add("\n".join(ex["setup_cmds"]))
        except Exception:
            pass

    def _stage_weights(self) -> tuple[float, float, float, float]:
        if self.stage == 0:
            return (0.60, 0.20, 0.00, 0.20)
        if self.stage == 1:
            return (0.30, 0.45, 0.10, 0.15)
        return (0.20, 0.35, 0.30, 0.15)

    def _sample_fresh(self) -> dict[str, Any]:
        from tracett_lm.datagen_track_b import TRACK_B_FAMILIES, sample_track_b_problem

        w1, w2, w3, _ = self._stage_weights()
        for _ in range(64):
            self._counter += 1
            u = self.rng.random()
            if u < w1:
                prob = sample_tb_rung1_problem(self.rng, self._counter)
            elif u < w1 + w2:
                prob = sample_tb_rung2_problem(self.rng, self._counter)
            elif u < w1 + w2 + w3:
                prob = sample_tb_rung3_problem(self.rng, self._counter)
            else:
                fam = self.rng.choice(TRACK_B_FAMILIES)
                sp = sample_track_b_problem(fam, self.rng)
                prob = {
                    "id": f"tb_id_{fam}_{self._counter:05d}",
                    "family": fam,
                    "rung": 0,
                    "setup_cmds": list(sp.setup_cmds),
                }
            key = "\n".join(prob["setup_cmds"])
            if key not in self.eval_exclude_keys:
                return prob
        raise RuntimeError("TrackBGradualOODCurriculum exhausted exclusion attempts")

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.frontier_buffer and self.rng.random() < self.replay_prob:
                out.append(self.rng.choice(self.frontier_buffer))
            else:
                out.append(self._sample_fresh())
        return out

    def update_frontier(self, problems: list[dict[str, Any]], groups: list[list[EpisodeRollout]]) -> None:
        for prob, group in zip(problems, groups):
            solved = sum(1 for ep in group if ep.succeeded)
            pass_rate = solved / float(max(1, len(group)))
            rung = int(prob.get("rung", 0))
            if rung in (1, 2, 3):
                if self.rung_seen[rung] == 0:
                    self.rung_ema[rung] = pass_rate
                else:
                    self.rung_ema[rung] = (
                        (1.0 - self.ema_alpha) * self.rung_ema[rung] + self.ema_alpha * pass_rate
                    )
                self.rung_seen[rung] += 1
            if 0 < solved < len(group):
                if all(p["setup_cmds"] != prob["setup_cmds"] for p in self.frontier_buffer):
                    self.frontier_buffer.append(prob)
                    if len(self.frontier_buffer) > self.max_buffer:
                        self.frontier_buffer.pop(0)

        if self.stage == 0 and self.rung_seen[1] >= 4 and self.rung_ema[1] >= self.r1_advance_thresh:
            self.stage = 1
        elif self.stage == 1 and self.rung_seen[2] >= 4 and self.rung_ema[2] >= self.r2_advance_thresh:
            self.stage = 2
        elif self.stage == 1 and self.rung_seen[1] >= 6 and self.rung_ema[1] < self.r1_advance_thresh - 0.20:
            self.stage = 0


# ============================================================================
# Milestone 6 Phase 6.1: Joint Track A + B Curriculum & Forced-Failure Injection
# ============================================================================

def _extract_track_a_code_type(setup_cmds: list[str]) -> str | None:
    """Extract the `(Code In Out)` type from a Track-A `GOAL ?0 : (sig (Code ...) ...)` command."""
    for cmd in setup_cmds:
        if cmd.startswith("GOAL ?0 : (sig (Code "):
            start = cmd.index("(Code ")
            depth = 0
            for idx in range(start, len(cmd)):
                if cmd[idx] == "(":
                    depth += 1
                elif cmd[idx] == ")":
                    depth -= 1
                    if depth == 0:
                        return cmd[start : idx + 1]
    return None


def _build_forced_failure_prefix(
    prob: dict[str, Any],
    *,
    backend: str,
    rng: random.Random,
    wit_policy: str = "latest_1",
    max_forced_bans: int = 4,
) -> list[str]:
    """Construct `1..max_forced_bans` kernel-verified forced-failure prefix turns (`FAIL E_TEST WIT` / `BAN`)
    for a Track-A or Track-B problem without modifying `prob` in-place.

    Returns `[]` cleanly if no quick verified failure prefix applies to `prob`.
    """
    max_bans = max(1, int(max_forced_bans))
    setup = list(prob["setup_cmds"])
    if backend == "track_a":
        code_ty = _extract_track_a_code_type(setup)
        if not code_ty:
            return []
        # Extract output type from `(Code <InTy> <OutTy>)` (handles both scalar and `(sig ...)` inputs)
        inner = code_ty[len("(Code ") : -1].strip()
        # Split into `<InTy>` and `<OutTy>` balancing parens
        if inner.startswith("("):
            depth = 0
            split_i = -1
            for idx, ch in enumerate(inner):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        split_i = idx + 1
                        break
            if split_i < 0:
                return []
            in_ty = inner[:split_i].strip()
            out_ty = inner[split_i:].strip()
        else:
            parts = inner.split(None, 1)
            if len(parts) != 2:
                return []
            in_ty, out_ty = parts[0].strip(), parts[1].strip()

        wrong_exprs: list[str] = []
        if in_ty == out_ty:
            wrong_exprs.append("(c_var N0)")
        if out_ty in ("BV8", "BV16", "BV32", "BV64"):
            wrong_exprs.append(f"(c_const (bv {out_ty} N0))")
            wrong_exprs.append(f"(c_const (bv {out_ty} N1))")
            wrong_exprs.append(f"(c_const (bv {out_ty} N2))")
            wrong_exprs.append(f"(c_const (bv {out_ty} N3))")
            wrong_exprs.append(f"(c_const (bv {out_ty} N7))")
            if in_ty == out_ty:
                wrong_exprs.append("(c_op bnot (c_var N0))")
                wrong_exprs.append(f"(c_op add (c_var N0) (c_const (bv {out_ty} N1)))")
                wrong_exprs.append(f"(c_op bxor (c_var N0) (c_const (bv {out_ty} N1)))")
        if not wrong_exprs:
            return []
        rng.shuffle(wrong_exprs)
        target_k = rng.randint(1, min(max_bans, len(wrong_exprs)))
        prefix: list[str] = []
        seen_bans: set[str] = set()
        sess = tracett_core.Session(backend="track_a", wit_policy=wit_policy, max_turns=64)
        for c in setup:
            if sess.step_str(c).startswith("FAIL"):
                return []
        injected = 0
        for expr in wrong_exprs:
            if injected >= target_k:
                break
            step_cmd = f"STEP @0 : {code_ty} := {expr}"
            fuzz_cmd = "CALL _ := O_FUZZ ?1"
            back_cmd = "BACK @0"
            for try_cmd in (
                "TRY ?0 := (pair @0 (pair ?1 decide))",
                "TRY ?0 := (pair @0 (pair decide ?1))",
            ):
                sh = tracett_core.Session(backend="track_a", wit_policy=wit_policy, max_turns=64)
                for c in setup + prefix:
                    sh.step_str(c)
                if sh.step_str(step_cmd).startswith("FAIL"):
                    break
                if sh.step_str(try_cmd).startswith("FAIL"):
                    continue
                frep = sh.step_str(fuzz_cmd)
                if not (frep.startswith("FAIL E_TEST") and "WIT [" in frep):
                    continue
                brep = sh.step_str(back_cmd)
                if brep.startswith("BAN") and brep not in seen_bans and not sh.terminated:
                    for rc in (step_cmd, try_cmd, fuzz_cmd, back_cmd):
                        sess.step_str(rc)
                    seen_bans.add(brep)
                    prefix.extend([step_cmd, try_cmd, fuzz_cmd, back_cmd])
                    injected += 1
                    break
        return prefix if injected >= 1 else []

    if backend == "lean":
        from tracett_lm.datagen_track_b import fmt_int

        fam_l = str(prob.get("family", "")).lower()
        sess = tracett_core.Session(backend="lean", wit_policy=wit_policy, max_turns=64)
        for c in setup:
            if sess.step_str(c).startswith("FAIL"):
                return []

        # 1. Reachability invariants: inject 1..4 buggy inductive-step `CALL _ := O_SMT` -> `FAIL E_TEST/E_CONF WIT`
        is_reach = (
            "reach" in fam_l
            or "statespace" in fam_l
            or "inv" in fam_l
            or any("(Inv " in c or "(StepRel " in c for c in setup)
        )
        if is_reach:
            prefix: list[str] = []
            for _ in range(2):
                if sess.step_str("INTRO").startswith("FAIL"):
                    return []
                prefix.append("INTRO")
            k_fail = rng.randint(1, max_bans)
            base_b = rng.randint(30, 80)
            injected = 0
            for i in range(k_fail):
                bad_b = base_b + i * 7
                cmd = (
                    f"CALL _ := O_SMT (pi Int (pi Int (-> (Eq _ ^1 {fmt_int(bad_b)}) "
                    f"(-> (L0 ^1 ^0) (Eq _ ^0 {fmt_int(bad_b)})))))"
                )
                rep = sess.step_str(cmd)
                if (rep.startswith("FAIL E_TEST") or rep.startswith("FAIL E_CONF")) and "WIT [" in rep:
                    prefix.append(cmd)
                    injected += 1
            return prefix if injected >= 1 and not sess.terminated else []

        # 2. Wrapped Nat/List induction with `L0`: premature `IND $0` -> `TRY refl` -> `RW $2` -> `BACK ?1`
        if any(c.startswith("LEARN L0") for c in setup):
            if sess.step_str("INTRO").startswith("FAIL") or sess.focus is None:
                return []
            h_dec = sess.focus
            cand = ["IND $0", f"TRY ?{h_dec + 1} := refl", "RW $2", f"BACK ?{h_dec}"]
            saw_fail = False
            saw_ban = False
            for rc in cand:
                rep = sess.step_str(rc)
                if rep.startswith("FAIL"):
                    saw_fail = True
                elif rep.startswith("BAN"):
                    saw_ban = True
                elif not rep.startswith("OK"):
                    return []
            if saw_fail and saw_ban and sess.focus == h_dec and not sess.terminated:
                return ["INTRO"] + cand
            # Fall through to generic unwrapped strategy if `L0` shape differs (e.g. multi-arg L0)
            sess = tracett_core.Session(backend="lean", wit_policy=wit_policy, max_turns=64)
            for c in setup:
                if sess.step_str(c).startswith("FAIL"):
                    return []

        # 3. General unwrapped Track-B goals (Nat, List, Prop):
        #    Peel outer `INTRO` binders cleanly, then attempt a realistic tactic/term failure + `BACK`
        #    (producing a genuine `BAN ?h := ... FAIL E_UNIF/E_TYPE` or Zone-3 `FAIL E_UNIF`).
        intros: list[str] = []
        for _ in range(8):
            probe = tracett_core.Session(backend="lean", wit_policy=wit_policy, max_turns=64)
            for c in setup + intros:
                probe.step_str(c)
            if probe.step_str("INTRO").startswith("OK"):
                sess.step_str("INTRO")
                intros.append("INTRO")
            else:
                break
        if not intros or sess.focus is None or sess.terminated:
            return []
        h_cur = sess.focus
        n_ctx = len(intros)

        # (3a) Try up to `target_k` distinct wrong `IND $k` -> FAIL -> `BACK ?h` tombstones
        target_k = rng.randint(1, max_bans)
        cand_vars = list(range(n_ctx - 1, -1, -1))
        rng.shuffle(cand_vars)
        tb_prefix: list[str] = list(intros)
        seen_tb_bans: set[str] = set()
        tb_injected = 0
        for k in cand_vars:
            if tb_injected >= target_k:
                break
            sh = tracett_core.Session(backend="lean", wit_policy=wit_policy, max_turns=64)
            for c in setup + tb_prefix:
                sh.step_str(c)
            if sh.focus != h_cur or sh.terminated:
                break
            r_ind = sh.step_str(f"IND ${k}")
            if not r_ind.startswith("OK [") or sh.focus is None:
                continue
            h_child = sh.focus
            # Try a failing tactic on the spawned child (`TRY refl` or `RW $k`) so BACK records a real FAIL!
            fail_cmd = None
            for fc in (f"TRY ?{h_child} := refl", f"RW ${k}", f"TRY ?{h_child} := $0"):
                r_fc = sh.step_str(fc)
                if r_fc.startswith("FAIL "):
                    fail_cmd = fc
                    break
            if fail_cmd is None:
                continue
            r_bk = sh.step_str(f"BACK ?{h_cur}")
            if r_bk.startswith("BAN") and r_bk not in seen_tb_bans and sh.focus == h_cur and not sh.terminated:
                seen_tb_bans.add(r_bk)
                tb_prefix.extend([f"IND ${k}", fail_cmd, f"BACK ?{h_cur}"])
                tb_injected += 1
        if tb_injected >= 1:
            return tb_prefix

        # (3b) Fallback for direct `refl`-unsolvable or `prop_logic` goals:
        #      emit 1 failing `TRY ?h := refl` / `TRY ?h := $0` so Zone 3 has an active `FAIL` to recover from
        for fc in (f"TRY ?{h_cur} := refl", f"TRY ?{h_cur} := $0"):
            sh = tracett_core.Session(backend="lean", wit_policy=wit_policy, max_turns=64)
            for c in setup + intros:
                sh.step_str(c)
            r_fc = sh.step_str(fc)
            if r_fc.startswith("FAIL ") and not sh.terminated:
                return intros + [fc]
        return []

    return []


class JointABGradualOODCurriculum:
    """Alternating 1:1 Joint Track-A + Track-B Gradual OOD Curriculum with optional forced-failure seeding.

    Odd steps sample Track-A (`backend="track_a"`, `GradualOODCurriculum`), even steps sample
    Track-B (`backend="lean"`, `TrackBGradualOODCurriculum`), maintaining independent AZR frontier
    buffers and 3-rung stage advancement for both domains while strictly excluding all frozen
    Track-A/B ID & OOD eval sets, all 9 Spec Worked Examples, and all 30 Lean Init transfer theorems.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        eval_exclude_keys: set[str] | None = None,
        forced_fail_prob: float = 0.0,
        max_forced_bans: int = 4,
        wit_policy: str = "latest_1",
    ) -> None:
        self.rng = random.Random(seed)
        self.forced_fail_prob = float(forced_fail_prob)
        self.max_forced_bans = max(1, int(max_forced_bans))
        self.wit_policy = str(wit_policy)
        excl = set(eval_exclude_keys or ())
        # Always exclude ALL 9 Spec Worked Examples, ALL 105 Lean extended theorems, and ALL 52 Souper targets!
        try:
            from tracett_lm.workbench import SPEC_WORKED_EXAMPLES
            for ex in SPEC_WORKED_EXAMPLES:
                excl.add("\n".join(ex["setup_cmds"]))
        except Exception:
            pass
        try:
            from tracett_lm.lean_bench_transfer import LEAN_EXTENDED_TRANSFER_BENCHMARK
            for row in LEAN_EXTENDED_TRANSFER_BENCHMARK:
                excl.add("\n".join(row["setup_cmds"]))
        except Exception:
            pass
        try:
            from tracett_lm.souper_transfer import SOUPER_TRANSFER_BENCHMARK
            for row in SOUPER_TRANSFER_BENCHMARK:
                excl.add("\n".join(row["setup_cmds"]))
        except Exception:
            pass

        self.track_a = GradualOODCurriculum(seed=seed, eval_exclude_keys=excl)
        self.track_b = TrackBGradualOODCurriculum(seed=seed + 1000, eval_exclude_keys=excl)
        self._last_backend: str = "track_a"

    @property
    def frontier_buffer(self) -> list[dict[str, Any]]:
        return self.track_a.frontier_buffer + self.track_b.frontier_buffer

    def active_backend_for_step(self, step: int) -> str:
        return "track_a" if (step % 2 == 1) else "lean"

    def sample_batch_for_step(self, step: int, batch_size: int) -> tuple[str, list[dict[str, Any]]]:
        backend = self.active_backend_for_step(step)
        self._last_backend = backend
        sub = self.track_a if backend == "track_a" else self.track_b
        raw_batch = sub.sample_batch(batch_size)
        out: list[dict[str, Any]] = []
        for prob in raw_batch:
            p_copy = dict(prob)
            if self.forced_fail_prob > 0.0 and not p_copy.get("forced_prefix_cmds"):
                if self.rng.random() < self.forced_fail_prob:
                    fpref = _build_forced_failure_prefix(
                        p_copy,
                        backend=backend,
                        rng=self.rng,
                        wit_policy=self.wit_policy,
                        max_forced_bans=self.max_forced_bans,
                    )
                    if fpref:
                        p_copy["forced_prefix_cmds"] = fpref
                        p_copy["seeded_forced_fail"] = True
            out.append(p_copy)
        return backend, out

    def update_frontier(
        self,
        problems: list[dict[str, Any]],
        groups: list[list[EpisodeRollout]],
        *,
        backend: str | None = None,
    ) -> None:
        b = backend or self._last_backend
        # Strip temporary forced_prefix_cmds before storing clean problem in frontier replay buffer
        clean_probs = [
            {k: v for k, v in p.items() if k not in ("forced_prefix_cmds", "seeded_forced_fail")}
            for p in problems
        ]
        if b == "track_a":
            self.track_a.update_frontier(clean_probs, groups)
        else:
            self.track_b.update_frontier(clean_probs, groups)


class AZRCurriculum:
    """AZR-style Proposer-Solver curriculum with frontier replay buffer (0 < pass_rate < 1)."""

    def __init__(
        self,
        *,
        seed: int = 42,
        hard_prob: float = 0.65,
        ood_prob: float = 0.0,
        replay_prob: float = 0.25,
        max_buffer: int = 256,
        eval_exclude_keys: set[str] | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.hard_prob = hard_prob
        self.ood_prob = ood_prob
        self.replay_prob = replay_prob
        self.max_buffer = max_buffer
        self.eval_exclude_keys = eval_exclude_keys or set()
        self.frontier_buffer: list[dict[str, Any]] = []
        self._counter = 0

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.frontier_buffer and self.rng.random() < self.replay_prob:
                out.append(self.rng.choice(self.frontier_buffer))
                continue
            for _attempt in range(32):
                self._counter += 1
                u = self.rng.random()
                if u < self.ood_prob:
                    spec = sample_ood_problem(self.rng)
                    prob = {
                        "id": f"cur_{spec.family}_{self._counter:05d}",
                        "family": spec.family,
                        "setup_cmds": list(spec.setup_cmds),
                    }
                elif u < self.ood_prob + self.hard_prob * 0.5:
                    prob = _propose_hard_hex_problem(self.rng, self._counter)
                elif u < self.ood_prob + self.hard_prob:
                    spec = sample_problem("unary_bithack", self.rng)
                    prob = {
                        "id": f"cur_unary_bithack_{self._counter:05d}",
                        "family": "unary_bithack",
                        "setup_cmds": list(spec.setup_cmds),
                    }
                else:
                    fam = self.rng.choice(["multi_arg_dag", "cross_width", "modular_cut"])
                    spec = sample_problem(fam, self.rng)
                    prob = {
                        "id": f"cur_{fam}_{self._counter:05d}",
                        "family": fam,
                        "setup_cmds": list(spec.setup_cmds),
                    }
                key = "\n".join(prob["setup_cmds"])
                if key not in self.eval_exclude_keys:
                    out.append(prob)
                    break
        return out

    def update_frontier(self, problems: list[dict[str, Any]], groups: list[list[EpisodeRollout]]) -> None:
        """Retain problems in the AZR learnability sweet spot (`0 < pass_rate < 1`)."""
        for prob, group in zip(problems, groups):
            solved = sum(1 for ep in group if ep.succeeded)
            if 0 < solved < len(group):
                if all(p["setup_cmds"] != prob["setup_cmds"] for p in self.frontier_buffer):
                    self.frontier_buffer.append(prob)
                    if len(self.frontier_buffer) > self.max_buffer:
                        self.frontier_buffer.pop(0)


def train_grpo(
    model: TraceTTLM,
    *,
    num_steps: int = 30,
    problems_per_step: int = 4,
    group_size: int = 4,
    lr: float = 3e-5,
    kl_beta: float = 0.02,
    entropy_coef: float = 0.0,
    clip_eps: float = 0.2,
    ppo_epochs: int = 1,
    temperature: float = 0.7,
    rollout_temperatures: list[float] | None = None,
    post_ban_temperature: float | None = None,
    top_p: float = 0.95,
    max_turns: int = 14,
    max_cmd_tokens: int = 140,
    rollback_mode: str = "sign_aware",
    curriculum_mode: str = "azr",
    strip_wit: bool = False,
    flat_cot: bool = False,
    hard_prob: float = 0.70,
    ood_prob: float = 0.0,
    eval_exclude_jsonl: str | Path | list[str | Path] | None = None,
    checkpoint_out: str | Path | None = None,
    device: str | torch.device = "cuda",
    seed: int = 42,
    smt_timeout_ms: int = 3000,
    backend: str = "track_a",
    wit_policy: str = "all",
    forced_fail_prob: float = 0.0,
    max_forced_bans: int = 4,
) -> dict[str, Any]:
    """Run Stage-2 Sign-Aware (or Naive) GRPO self-play starting from `model`."""
    device_obj = torch.device(device)
    model.to(device_obj)

    ref_model: TraceTTLM | None = None
    if kl_beta > 0.0:
        ref_model = copy.deepcopy(model).to(device_obj)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )

    exclude_keys: set[str] = set()
    excl_paths = (
        [eval_exclude_jsonl]
        if isinstance(eval_exclude_jsonl, (str, Path))
        else list(eval_exclude_jsonl or [])
    )
    for ep_path in excl_paths:
        p_obj = Path(ep_path)
        if p_obj.exists():
            with p_obj.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        row = json.loads(line)
                        exclude_keys.add("\n".join(row["setup_cmds"]))

    curriculum: AZRCurriculum | GradualOODCurriculum | TrackBGradualOODCurriculum | JointABGradualOODCurriculum
    if curriculum_mode == "joint_ab_ood":
        curriculum = JointABGradualOODCurriculum(
            seed=seed,
            eval_exclude_keys=exclude_keys,
            forced_fail_prob=forced_fail_prob,
            max_forced_bans=max_forced_bans,
            wit_policy=wit_policy,
        )
    elif curriculum_mode == "track_b_ood":
        curriculum = TrackBGradualOODCurriculum(seed=seed, eval_exclude_keys=exclude_keys)
    elif curriculum_mode == "gradual_ood":
        curriculum = GradualOODCurriculum(seed=seed, eval_exclude_keys=exclude_keys)
    elif curriculum_mode == "azr":
        curriculum = AZRCurriculum(
            seed=seed,
            hard_prob=hard_prob,
            ood_prob=ood_prob,
            eval_exclude_keys=exclude_keys,
        )
    else:
        raise ValueError(f"Unknown curriculum_mode: {curriculum_mode!r}")

    forced_rng = random.Random(seed + 7777)
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for step in range(1, num_steps + 1):
        step_t0 = time.time()
        if isinstance(curriculum, JointABGradualOODCurriculum):
            step_backend, batch_probs = curriculum.sample_batch_for_step(step, problems_per_step)
            step_max_turns = min(max_turns, 14) if step_backend == "track_a" else max(max_turns, 18)
            step_max_cmd_tokens = max_cmd_tokens if step_backend == "track_a" else min(max_cmd_tokens, 96)
        else:
            step_backend = backend
            step_max_turns = max_turns
            step_max_cmd_tokens = max_cmd_tokens
            raw_batch = curriculum.sample_batch(problems_per_step)
            batch_probs = []
            for prob in raw_batch:
                p_copy = dict(prob)
                if forced_fail_prob > 0.0 and not p_copy.get("forced_prefix_cmds"):
                    if forced_rng.random() < forced_fail_prob:
                        fpref = _build_forced_failure_prefix(
                            p_copy, backend=step_backend, rng=forced_rng, wit_policy=wit_policy
                        )
                        if fpref:
                            p_copy["forced_prefix_cmds"] = fpref
                            p_copy["seeded_forced_fail"] = True
                batch_probs.append(p_copy)

        seeded_fail_count = sum(1 for p in batch_probs if p.get("seeded_forced_fail"))
        groups = collect_batched_rollouts(
            model,
            batch_probs,
            group_size=group_size,
            device=device_obj,
            max_turns=step_max_turns,
            max_cmd_tokens=step_max_cmd_tokens,
            temperature=temperature,
            rollout_temperatures=rollout_temperatures,
            post_ban_temperature=post_ban_temperature,
            top_p=top_p,
            use_mask=True,
            strip_wit=strip_wit,
            flat_cot=flat_cot,
            seed=seed + step * 1009,
            smt_timeout_ms=smt_timeout_ms,
            backend=step_backend,
            wit_policy=wit_policy,
        )
        if isinstance(curriculum, JointABGradualOODCurriculum):
            curriculum.update_frontier(batch_probs, groups, backend=step_backend)
        else:
            clean_probs = [
                {k: v for k, v in p.items() if k not in ("forced_prefix_cmds", "seeded_forced_fail")}
                for p in batch_probs
            ]
            curriculum.update_frontier(clean_probs, groups)

        upd = grpo_update_step(
            model,
            ref_model,
            optimizer,
            groups,
            device=device_obj,
            temperature=temperature,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
            entropy_coef=entropy_coef,
            rollback_mode=rollback_mode,
            ppo_epochs=ppo_epochs,
        )

        flat_eps = [ep for g in groups for ep in g]
        n_ep = max(1, len(flat_eps))
        solve_rate = sum(1 for ep in flat_eps if ep.succeeded) / n_ep
        mean_reward = sum(ep.reward for ep in flat_eps) / n_ep
        back_eps = [ep for ep in flat_eps if ep.had_back]
        back_rec = (
            sum(1 for ep in back_eps if ep.recovered_after_back) / len(back_eps)
            if back_eps
            else 0.0
        )
        dup_bans = sum(ep.dup_ban_count for ep in flat_eps)
        e_terms = sum(ep.e_term_count for ep in flat_eps)
        vram_gb = (
            torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
        )

        rec: dict[str, Any] = {
            "step": step,
            "step_backend": step_backend,
            "seeded_forced_fail": seeded_fail_count,
            "solve_rate": solve_rate,
            "mean_reward": mean_reward,
            "back_episodes": len(back_eps),
            "back_recovery_rate": back_rec,
            "dup_bans": dup_bans,
            "e_terms": e_terms,
            "frontier_size": len(curriculum.frontier_buffer),
            "dt_s": round(time.time() - step_t0, 2),
            "vram_gb": round(vram_gb, 2),
            **upd,
        }
        stage_info = ""
        if isinstance(curriculum, JointABGradualOODCurriculum):
            sub_cur = curriculum.track_a if step_backend == "track_a" else curriculum.track_b
            rec["curriculum_stage"] = sub_cur.stage
            rec["rung_ema"] = {str(k): round(v, 3) for k, v in sub_cur.rung_ema.items()}
            tag = "A" if step_backend == "track_a" else "B"
            stage_info = (
                f" | [{tag}:stg{sub_cur.stage} "
                f"R1={sub_cur.rung_ema[1]*100:.0f}% R2={sub_cur.rung_ema[2]*100:.0f}% "
                f"R3={sub_cur.rung_ema[3]*100:.0f}% ff={seeded_fail_count}]"
            )
        elif isinstance(curriculum, (GradualOODCurriculum, TrackBGradualOODCurriculum)):
            rec["curriculum_stage"] = curriculum.stage
            rec["rung_ema"] = {str(k): round(v, 3) for k, v in curriculum.rung_ema.items()}
            stage_info = (
                f" | stg {curriculum.stage} "
                f"(R1={curriculum.rung_ema[1]*100:.0f}% R2={curriculum.rung_ema[2]*100:.0f}% "
                f"R3={curriculum.rung_ema[3]*100:.0f}%)"
            )
        history.append(rec)
        print(
            f"[GRPO {rollback_mode}] step {step:>3}/{num_steps} | solve {solve_rate*100:5.1f}% "
            f"| R {mean_reward:+.3f} | back_rec {back_rec*100:5.1f}% ({len(back_eps)} eps) "
            f"| dup_ban {dup_bans} | pg {upd['pg_loss']:+.4f} | kl {upd['kl']:.4f} "
            f"| gnorm {upd['grad_norm']:.2f}{stage_info} | {rec['dt_s']:.1f}s | vram {vram_gb:.2f}GB",
            flush=True,
        )

    saved_backend = "joint_ab" if curriculum_mode == "joint_ab_ood" else backend
    if checkpoint_out is not None:
        out_p = Path(checkpoint_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        raw_model = getattr(model, "_orig_mod", model)
        torch.save(
            {
                "model_config": dataclasses.asdict(raw_model.config),
                "model_state_dict": raw_model.state_dict(),
                "grpo_step": num_steps,
                "rollback_mode": rollback_mode,
                "backend": saved_backend,
                "wit_policy": wit_policy,
                "forced_fail_prob": forced_fail_prob,
                "strip_wit": strip_wit,
                "flat_cot": flat_cot,
                "history": history,
            },
            out_p,
        )

    return {
        "rollback_mode": rollback_mode,
        "backend": saved_backend,
        "wit_policy": wit_policy,
        "forced_fail_prob": forced_fail_prob,
        "strip_wit": strip_wit,
        "flat_cot": flat_cot,
        "num_steps": num_steps,
        "elapsed_s": round(time.time() - t0, 2),
        "final_solve_rate": history[-1]["solve_rate"] if history else 0.0,
        "mean_solve_rate": sum(h["solve_rate"] for h in history) / max(1, len(history)),
        "total_dup_bans": sum(h["dup_bans"] for h in history),
        "history": history,
        "checkpoint": str(checkpoint_out) if checkpoint_out else None,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-2 Sign-Aware GRPO for TraceTT-LM")
    p.add_argument("--sft-checkpoint", type=str, required=True, help="Starting Stage-1 SFT .pt checkpoint")
    p.add_argument("--out", type=str, required=True, help="Output GRPO .pt checkpoint path")
    p.add_argument("--eval-exclude", action="append", default=[], help="eval JSONL path(s) to exclude from curriculum")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--problems-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument(
        "--rollout-temps",
        type=str,
        default=None,
        help="Comma-separated per-rollout temperature ladder inside each group (e.g. '0.9,1.25').",
    )
    p.add_argument(
        "--post-ban-temp",
        type=float,
        default=None,
        help="Temperature floor applied on turns when a BAN tombstone is present in the prompt.",
    )
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-turns", type=int, default=14)
    p.add_argument("--max-cmd-tokens", type=int, default=140)
    p.add_argument("--rollback-mode", type=str, default="sign_aware", choices=["sign_aware", "naive"])
    p.add_argument("--curriculum", type=str, default="azr", choices=["azr", "gradual_ood", "track_b_ood", "joint_ab_ood"])
    p.add_argument("--backend", type=str, default="track_a", choices=["track_a", "lean", "joint_ab"])
    p.add_argument("--wit-policy", type=str, default="all")
    p.add_argument("--forced-fail-prob", type=float, default=0.0, help="Probability of pre-seeding 1..max_forced_bans forced failures per sampled problem.")
    p.add_argument("--max-forced-bans", type=int, default=4, help="Max consecutive Zone-2 BAN tombstones injected by forced-failure seeding.")
    p.add_argument("--strip-wit", action="store_true")
    p.add_argument("--flat-cot", action="store_true")
    p.add_argument("--hard-prob", type=float, default=0.70)
    p.add_argument("--ood-prob", type=float, default=0.0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default=None)
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    rollout_temps = (
        [float(x.strip()) for x in args.rollout_temps.split(",") if x.strip()]
        if args.rollout_temps
        else None
    )
    model, _ = load_checkpoint(args.sft_checkpoint, device=args.device)
    summary = train_grpo(
        model,
        num_steps=args.steps,
        problems_per_step=args.problems_per_step,
        group_size=args.group_size,
        lr=args.lr,
        kl_beta=args.kl_beta,
        entropy_coef=args.entropy_coef,
        clip_eps=args.clip_eps,
        ppo_epochs=args.ppo_epochs,
        temperature=args.temperature,
        rollout_temperatures=rollout_temps,
        post_ban_temperature=args.post_ban_temp,
        top_p=args.top_p,
        max_turns=args.max_turns,
        max_cmd_tokens=args.max_cmd_tokens,
        rollback_mode=args.rollback_mode,
        curriculum_mode=args.curriculum,
        strip_wit=args.strip_wit,
        flat_cot=args.flat_cot,
        hard_prob=args.hard_prob,
        ood_prob=args.ood_prob,
        eval_exclude_jsonl=args.eval_exclude or None,
        checkpoint_out=args.out,
        device=args.device,
        seed=args.seed,
        backend=args.backend,
        wit_policy=args.wit_policy,
        forced_fail_prob=args.forced_fail_prob,
        max_forced_bans=args.max_forced_bans,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
