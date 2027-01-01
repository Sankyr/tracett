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
from tracett_lm.model.decode import (
    batched_decode_one_turn,
    pack_bool_mask as _pack_bool_mask,
    sample_masked_token as _sample_from_masked_logits,
)
from tracett_lm.session import make_session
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
    is_diagnostic_cmd as _is_diagnostic_cmd,
    is_mid_branch_lemma_cmd as _is_mid_branch_learn,
    parse_addr_after as _parse_addr_after,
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

    def finalize(
        self,
        *,
        max_turns: int,
        backend: str = "track_a",
        dup_ban_penalty: float = 0.12,
    ) -> EpisodeRollout:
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
        ep.reward = compute_episode_reward(
            ep, max_turns=max_turns, backend=backend, dup_ban_penalty=dup_ban_penalty
        )
        return ep


def compute_episode_reward(
    ep: EpisodeRollout,
    *,
    max_turns: int = 24,
    backend: str = "track_a",
    dup_ban_penalty: float = 0.12,
) -> float:
    """Domain-aware verifiable reward (Spec Section 7).

    - Track A (`backend="track_a"`): Zero O_SMT penalty on opaque BV leaf goals (sole v1.0 prover).
    - Track B (`backend="lean"`): Zero O_SMT penalty on state-space invariant & Int-algebra families
      (`reach_invariants`, `ood_reach_*`, `tb_r1_reach_*`, `StateSpace.*`, `int_algebra_smt`,
      `miniF2F.Algebra`); heavy penalty on tracked `O_SMT` axioms in pure inductive/propositional
      families so the policy learns genuine `IND`/`RW`/`UNFOLD`/`TRY` Lean kernel proofs.
    - Clean solves always earn >= recovered solves (preventing fake-mistake hacking),
      while repeated identical BANs receive an explicit anti-repetition penalty (`dup_ban_penalty`).
    """
    dup_pen = max(0.0, float(dup_ban_penalty))
    if ep.succeeded:
        if backend == "lean" and ep.tracked_axiom_count > 0:
            fam_l = ep.family.lower()
            allow_smt = (
                ("reach" in fam_l)
                or ("statespace" in fam_l)
                or ("inv" in fam_l)
                or ("algebra" in fam_l)
                or ("int_smt" in fam_l)
                or ("minif2f" in fam_l)
            )
            if not allow_smt:
                return max(0.0, 0.15 - 0.10 * float(ep.tracked_axiom_count))
        brevity = 0.10 * max(0.0, 1.0 - max(0, len(ep.turns) - 4) / float(max(1, max_turns)))
        solve_dup_pen = min(0.15, (dup_pen / 3.0) * float(min(ep.dup_ban_count, 4)))
        return 1.0 + brevity - solve_dup_pen
    # Failed episode shaping: explicit penalty on repeating banned proposals & unforced rollbacks
    penalty = dup_pen * float(min(ep.dup_ban_count, 6)) + 0.02 * float(min(ep.unforced_back_count, 4))
    return -penalty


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
    dup_ban_penalty: float = 0.12,
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
) -> list[list[EpisodeRollout]]:
    """Collect `group_size` rollouts per problem using batched left-padded KV-cache decoding.

    Supports mixed-temperature exploration within each group (`rollout_temperatures`)
    and a `post_ban_temperature` boost on turns whose snapshot contains a `BAN` tombstone.
    Every `TurnRecord` stores the exact per-turn temperature used so on-policy log-prob
    evaluation matches strictly (`exp(new_lp - old_lp) == 1.0`).
    """
    device_obj = torch.device(device)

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
            sess = make_session(
                setup_cmds,
                max_turns=max(128, max_turns + len(setup_cmds) + len(forced_prefix_cmds) + 4),
                smt_timeout_ms=smt_timeout_ms,
                backend=backend,
                wit_policy=wit_policy,
                problem_id=prob["id"],
            )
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

    eff_disable_back = disable_back or (flat_cot and not allow_back_in_flat)

    try:
        while True:
            active_indices = [i for i, tr in enumerate(trackers) if not tr.done]
            if not active_indices:
                break
            active = [trackers[i] for i in active_indices]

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

            cmd_prefixes, cmd_logprobs, emitted_nl, cmd_masks = batched_decode_one_turn(
                raw_model,
                [tr.session for tr in active],
                prompts,
                turn_temps,
                top_p=top_p,
                max_cmd_tokens=max_cmd_tokens,
                device_obj=device_obj,
                cpu_gen=cpu_gen,
                use_mask=use_mask,
                disable_back=eff_disable_back,
                zone3_empties=zone3_empties,
                already_trimmed=True,
                return_packed_masks=True,
                num_loops=num_loops,
                kv_cache_mode=kv_cache_mode,
            )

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
            trackers[idx + g].finalize(
                max_turns=max_turns, backend=backend, dup_ban_penalty=dup_ban_penalty
            )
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


