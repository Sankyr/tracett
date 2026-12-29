"""Batched KV-cached logit-masked rollout collector & Zone-3 ActionRole tracker."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.data.segmenter import strip_wit_from_tokens
from tracett_lm.model import TraceTTLM
from tracett_lm.tokens import (
    ASSIGN_ID,
    BACK_ID,
    BAN_ID,
    BOS_ID,
    CALL_ID,
    EOS_ID,
    EVAL_ID,
    E_TERM_ID,
    FAIL_ID,
    FOCUS_ID,
    HOLE0_ID,
    HOLE_PLUS_ID,
    INTRO_ID,
    LBRACK_ID,
    LEARN_ID,
    NEWLINE_ID,
    OK_ID,
    O_FUZZ_ID,
    PAD_ID,
    QED_ID,
    RBRACK_ID,
    RES_ID,
    SLOT0_ID,
    SLOT_PLUS_ID,
    STEP_ID,
    TRY_ID,
    UNDERSCORE_ID,
    WIT_ID,
    Z2_ID,
    Z3_ID,
)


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


