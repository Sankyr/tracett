"""Unified evaluation runner: greedy/pass@k, forced-recovery, 0-axiom, EVAL/LEARN, and latency audits.

CLI entrypoint:
  python -m tracett_lm.eval.runner --checkpoint ... --eval-file ...
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_INIT_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
)
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES
from tracett_lm.eval.metrics import attach_wilson_cis
from tracett_lm.model import ModelConfig, TraceTTLM
from tracett_lm.model.checkpoint import load_checkpoint
from tracett_lm.tokens import (
    BACK_ID,
    BAN_ID,
    BOS_ID,
    E_TERM_ID,
    EVAL_ID,
    FAIL_ID,
    FOCUS_ID,
    LEARN_ID,
    NEWLINE_ID,
    Z3_ID,
)
from tracett_lm.train.curricula import RUNG1_TEMPLATES, sample_rung1_problem
from tracett_lm.train.grpo import train_grpo
from tracett_lm.train.rollouts import EpisodeRollout, collect_batched_rollouts
from tracett_lm.train.sft import train_sft


# ============================================================================
# Dataset Loading & Group Aggregation
# ============================================================================

def load_eval_problems(
    eval_jsonl_path: str | Path,
    *,
    family: str | None = None,
    max_problems: int | None = None,
) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    with Path(eval_jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if family is not None and row.get("family") != family:
                continue
            problems.append(row)
            if max_problems is not None and len(problems) >= max_problems:
                break
    return problems


def get_track_b_spec_problems() -> list[dict[str, Any]]:
    """Return the 5 Track-B Spec Worked Examples formatted for `evaluate_policy_batched`."""
    out: list[dict[str, Any]] = []
    for ex in SPEC_WORKED_EXAMPLES:
        if ex.get("backend") == "lean":
            out.append(
                {
                    "id": ex["id"],
                    "family": ex["id"],
                    "title": ex["title"],
                    "backend": "lean",
                    "setup_cmds": list(ex["setup_cmds"]),
                }
            )
    return out


def build_disjoint_rung1_eval(
    *,
    per_template: int = 20,
    exclude_keys: set[str] | None = None,
    seed: int = 202707,
) -> list[dict[str, Any]]:
    """Generate `per_template * len(RUNG1_TEMPLATES)` disjoint Rung-1 OOD problems."""
    seen = set(exclude_keys or ())
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    idx = 0
    for tmpl in RUNG1_TEMPLATES:
        got = 0
        while got < per_template:
            idx += 1
            p = sample_rung1_problem(rng, idx, tmpl)
            key = "\n".join(p["setup_cmds"])
            if key not in seen:
                seen.add(key)
                out.append(p)
                got += 1
    return out


def summarize_groups(groups: list[list[EpisodeRollout]]) -> dict[str, Any]:
    """Aggregate pass@1, pass@k, E_TERM, BACK recovery, dup BAN, & peak context length."""
    n_probs = len(groups)
    if n_probs == 0:
        return {
            "num_problems": 0,
            "pass@1": 0.0,
            "pass@k": 0.0,
            "e_term_rate": 0.0,
            "back_count": 0,
            "episodes_with_back": 0,
            "back_recovery_rate": 0.0,
            "dup_ban_count": 0,
            "avg_peak_prompt_tokens": 0.0,
            "avg_turns_solved": 0.0,
        }

    pass1_sum = 0.0
    passk_cnt = 0
    total_turns = 0
    total_e_term = 0
    total_back = 0
    back_eps = 0
    back_rec = 0
    dup_bans = 0
    peak_lens: list[int] = []
    solved_turns: list[int] = []

    for g in groups:
        k = max(1, len(g))
        solved = sum(1 for ep in g if ep.succeeded)
        pass1_sum += solved / float(k)
        if solved > 0:
            passk_cnt += 1
        for ep in g:
            total_turns += len(ep.turns)
            total_e_term += ep.e_term_count
            total_back += ep.back_count
            if ep.had_back:
                back_eps += 1
            if ep.recovered_after_back:
                back_rec += 1
            dup_bans += ep.dup_ban_count
            peak_lens.append(ep.peak_prompt_tokens)
            if ep.succeeded:
                solved_turns.append(len(ep.turns))

    return {
        "num_problems": n_probs,
        "pass@1": pass1_sum / float(n_probs),
        "pass@k": passk_cnt / float(n_probs),
        "e_term_rate": total_e_term / float(max(1, total_turns)),
        "back_count": total_back,
        "episodes_with_back": back_eps,
        "back_recovery_rate": back_rec / float(back_eps) if back_eps > 0 else 0.0,
        "dup_ban_count": dup_bans,
        "avg_peak_prompt_tokens": sum(peak_lens) / float(max(1, len(peak_lens))),
        "avg_turns_solved": sum(solved_turns) / float(len(solved_turns)) if solved_turns else 0.0,
    }


def evaluate_policy_batched(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    k: int = 1,
    temperature: float = 0.0,
    post_ban_temperature: float | None = None,
    top_p: float = 0.95,
    use_mask: bool = True,
    strip_wit: bool = False,
    flat_cot: bool = False,
    max_turns: int = 16,
    max_cmd_tokens: int = 140,
    batch_problems: int = 8,
    device: str | torch.device = "cuda",
    seed: int = 42,
    return_outcomes: bool = False,
    backend: str = "track_a",
    wit_policy: str = "all",
) -> dict[str, Any]:
    """Evaluate a policy across `problems` in GPU/CPU-batched chunks."""
    all_groups: list[list[EpisodeRollout]] = []
    by_family: dict[str, list[list[EpisodeRollout]]] = {}
    outcomes: list[dict[str, Any]] = []
    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=k,
            device=device,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            temperature=temperature,
            post_ban_temperature=post_ban_temperature,
            top_p=top_p,
            use_mask=use_mask,
            strip_wit=strip_wit,
            flat_cot=flat_cot,
            seed=seed + start,
            backend=backend,
            wit_policy=wit_policy,
        )
        for p, g in zip(chunk, groups):
            all_groups.append(g)
            by_family.setdefault(p["family"], []).append(g)
            if return_outcomes:
                ep0 = g[0]
                outcomes.append(
                    {
                        "id": p["id"],
                        "family": p["family"],
                        "passed": bool(any(ep.succeeded for ep in g)),
                        "pass_count": sum(1 for ep in g if ep.succeeded),
                        "k": len(g),
                        "e_term_count": sum(ep.e_term_count for ep in g),
                        "dup_ban_count": sum(ep.dup_ban_count for ep in g),
                        "had_back": bool(any(ep.had_back for ep in g)),
                        "peak_prompt_tokens": max(ep.peak_prompt_tokens for ep in g),
                        "turns_ep0": len(ep0.turns),
                    }
                )

    report = summarize_groups(all_groups)
    report["k"] = k
    report["strip_wit"] = strip_wit
    report["flat_cot"] = flat_cot
    report["per_family"] = {fam: summarize_groups(gs) for fam, gs in sorted(by_family.items())}
    if return_outcomes:
        report["problem_outcomes"] = outcomes
    return report


# ============================================================================
# Single-Episode Interactive Solver & JSONL Benchmark Evaluator
# ============================================================================

def _sample_next_token(
    logits: torch.Tensor,
    *,
    mask: list[bool] | None,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> int:
    """Apply optional boolean logit mask and decode one token (greedy or top-p)."""
    work = logits.float()
    if mask is not None:
        mask_t = torch.tensor(mask, dtype=torch.bool, device=work.device)
        work = work.masked_fill(~mask_t, float("-inf"))

    if temperature <= 0.0:
        return int(torch.argmax(work).item())

    scaled = work / float(temperature)
    probs = F.softmax(scaled, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum_probs - sorted_probs) < top_p
        keep[0] = True
        filtered = sorted_probs.masked_fill(~keep, 0.0)
        denom = filtered.sum()
        if float(denom.item()) > 0.0:
            filtered = filtered / denom
        sampled_pos = int(torch.multinomial(filtered, num_samples=1, generator=generator).item())
        return int(sorted_indices[sampled_pos].item())

    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@torch.inference_mode()
def solve_problem(
    model: TraceTTLM,
    setup_cmds: list[str],
    *,
    device: str | torch.device = "cpu",
    max_turns: int = 32,
    max_cmd_tokens: int = 160,
    temperature: float = 0.0,
    top_p: float = 1.0,
    use_mask: bool = True,
    seed: int = 0,
    smt_timeout_ms: int = 5000,
    backend: str = "track_a",
    wit_policy: str = "all",
) -> dict[str, Any]:
    """Run one interactive 3-zone rollout against ``tracett_core.Session``."""
    device_obj = torch.device(device)
    device_type = "cuda" if device_obj.type == "cuda" else "cpu"
    use_amp = device_type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32

    raw_model: TraceTTLM = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()

    max_seq_len = int(raw_model.config.max_seq_len)
    gen = torch.Generator(device=device_obj)
    gen.manual_seed(int(seed))

    session = tracett_core.Session(
        max_turns=max(128, max_turns + len(setup_cmds) + 4),
        smt_timeout_ms=smt_timeout_ms,
        backend=backend,
        wit_policy=wit_policy,
    )
    for cmd in setup_cmds:
        reply = session.step_str(cmd)
        if reply.startswith("FAIL"):
            raise ValueError(f"Setup command failed: {cmd!r} -> {reply!r}")

    turns = 0
    had_fail = False
    had_back = False
    back_count = 0
    e_term_count = 0

    try:
        while not session.terminated and turns < max_turns:
            prompt_ids = list(session.snapshot_tokens())
            zone3_empty = bool(prompt_ids and prompt_ids[-1] == Z3_ID)

            if max_seq_len <= 1:
                raise ValueError(f"Model max_seq_len must be >= 2, got {max_seq_len}")
            max_prompt_len = max(1, max_seq_len - min(max_cmd_tokens, max_seq_len - 1))
            if len(prompt_ids) > max_prompt_len:
                if max_prompt_len >= 2:
                    prompt_ids = [BOS_ID] + prompt_ids[-(max_prompt_len - 1) :]
                else:
                    prompt_ids = prompt_ids[-1:]

            step_budget = min(max_cmd_tokens, max_seq_len - len(prompt_ids))

            prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device_obj)
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                logits, kv_cache = raw_model(prompt_t, use_cache=True)
            next_logits = logits[0, -1, :].float()

            cmd_prefix: list[int] = []
            for step_idx in range(step_budget):
                mask: list[bool] | None = None
                if use_mask:
                    mask = session.logit_mask(cmd_prefix)
                    if not cmd_prefix:
                        if mask[FOCUS_ID] and not any(session.logit_mask([FOCUS_ID])):
                            mask[FOCUS_ID] = False
                        if mask[BACK_ID] and zone3_empty:
                            mask[BACK_ID] = False
                    if not any(mask):
                        break
                    if step_idx == step_budget - 1 and mask[NEWLINE_ID]:
                        break

                next_tok = _sample_next_token(
                    next_logits,
                    mask=mask,
                    temperature=temperature,
                    top_p=top_p,
                    generator=gen,
                )
                if next_tok == NEWLINE_ID:
                    break

                cmd_prefix.append(next_tok)
                if step_idx + 1 < step_budget:
                    tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device_obj)
                    with torch.amp.autocast(
                        device_type=device_type, dtype=amp_dtype, enabled=use_amp
                    ):
                        step_logits, kv_cache = raw_model(
                            tok_t, kv_cache=kv_cache, use_cache=True
                        )
                    next_logits = step_logits[0, -1, :].float()

            is_back_cmd = bool(cmd_prefix and cmd_prefix[0] == BACK_ID)
            rep_toks, rep_text = session.step_tokens(cmd_prefix)
            turns += 1

            rep_list = list(rep_toks)
            if rep_list and rep_list[0] == FAIL_ID:
                had_fail = True
                if len(rep_list) >= 2 and rep_list[1] == E_TERM_ID:
                    e_term_count += 1
            elif is_back_cmd and rep_list and rep_list[0] == BAN_ID:
                had_back = True
                back_count += 1
            elif rep_text.startswith("FAIL E_TERM"):
                had_fail = True
                e_term_count += 1
    finally:
        raw_model.train(was_training)

    succeeded = bool(session.succeeded)
    return {
        "succeeded": succeeded,
        "turns": turns,
        "had_fail": had_fail,
        "had_back": had_back,
        "back_count": back_count,
        "recovered_after_back": bool(succeeded and had_back),
        "e_term_count": e_term_count,
        "terminated": bool(session.terminated),
        "tracked_axiom_count": int(session.tracked_axiom_count),
        "final_snapshot": session.snapshot_text(),
    }


def _aggregate_family_metrics(
    problem_results: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute pass@1, pass@k, E_TERM rate, BACK recovery rate, and solved turns."""
    num_problems = len(problem_results)
    if num_problems == 0:
        return {
            "num_problems": 0,
            "pass@1": 0.0,
            "pass@k": 0.0,
            "e_term_rate": 0.0,
            "back_count": 0,
            "episodes_with_back": 0,
            "back_recovery_rate": 0.0,
            "avg_turns_solved": 0.0,
            "total_turns": 0,
            "total_e_term": 0,
        }

    pass1_sum = 0.0
    passk_count = 0
    total_turns = 0
    total_e_term = 0
    total_back_count = 0
    episodes_with_back = 0
    recovered_after_back = 0
    solved_turns: list[int] = []

    for attempts in problem_results:
        k = max(1, len(attempts))
        solved_in_prob = sum(1 for r in attempts if r["succeeded"])
        pass1_sum += solved_in_prob / float(k)
        if solved_in_prob > 0:
            passk_count += 1

        for r in attempts:
            total_turns += int(r["turns"])
            total_e_term += int(r["e_term_count"])
            total_back_count += int(r.get("back_count", 1 if r["had_back"] else 0))
            if r["had_back"]:
                episodes_with_back += 1
            if r["recovered_after_back"]:
                recovered_after_back += 1
            if r["succeeded"]:
                solved_turns.append(int(r["turns"]))

    return {
        "num_problems": num_problems,
        "pass@1": pass1_sum / float(num_problems),
        "pass@k": passk_count / float(num_problems),
        "e_term_rate": total_e_term / float(max(1, total_turns)),
        "back_count": total_back_count,
        "episodes_with_back": episodes_with_back,
        "back_recovery_rate": (
            recovered_after_back / float(episodes_with_back) if episodes_with_back > 0 else 0.0
        ),
        "avg_turns_solved": (
            sum(solved_turns) / float(len(solved_turns)) if solved_turns else 0.0
        ),
        "total_turns": total_turns,
        "total_e_term": total_e_term,
    }


def evaluate_benchmark(
    model: TraceTTLM,
    eval_jsonl_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    k: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    use_mask: bool = True,
    max_problems: int | None = None,
    max_turns: int = 32,
    max_cmd_tokens: int = 160,
    seed: int = 42,
    smt_timeout_ms: int = 5000,
) -> dict[str, Any]:
    """Evaluate ``model`` across problems in an ``eval_problems.jsonl`` file."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    problems = load_eval_problems(eval_jsonl_path, max_problems=max_problems)

    all_problem_results: list[list[dict[str, Any]]] = []
    by_family: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)

    for prob_idx, prob in enumerate(problems):
        setup_cmds: list[str] = list(prob["setup_cmds"])
        family = str(prob.get("family", "unknown"))

        attempts: list[dict[str, Any]] = []
        for attempt_idx in range(k):
            attempt_seed = int(seed) + prob_idx * 1009 + attempt_idx
            res = solve_problem(
                model,
                setup_cmds,
                device=device,
                max_turns=max_turns,
                max_cmd_tokens=max_cmd_tokens,
                temperature=temperature,
                top_p=top_p,
                use_mask=use_mask,
                seed=attempt_seed,
                smt_timeout_ms=smt_timeout_ms,
            )
            attempts.append(res)

        all_problem_results.append(attempts)
        by_family[family].append(attempts)

    overall = _aggregate_family_metrics(all_problem_results)
    overall["k"] = int(k)
    overall["per_family"] = {
        fam: _aggregate_family_metrics(fam_res) for fam, fam_res in sorted(by_family.items())
    }
    return overall


# ============================================================================
# Forced-Recovery Construction & Depth-Scaling Evaluation
# ============================================================================

_OP_SWAPS: tuple[tuple[str, str], ...] = (
    ("c_op ashr", "c_op lshr"),
    ("c_op lshr", "c_op ashr"),
    ("c_op band", "c_op bor"),
    ("c_op bor", "c_op band"),
    ("c_op add", "c_op sub"),
    ("c_op sub", "c_op add"),
    ("c_op bxor", "c_op bor"),
    ("c_op zext", "c_op sext"),
    ("c_op sext", "c_op zext"),
    ("c_op mul", "c_op add"),
    ("c_op mul", "c_op sub"),
    ("c_op mul", "c_op bxor"),
    ("c_op mul", "c_op band"),
    ("c_op mul", "c_op bor"),
    ("c_op add", "c_op bxor"),
    ("c_op add", "c_op band"),
    ("c_op add", "c_op bor"),
    ("c_op sub", "c_op bxor"),
    ("c_op sub", "c_op band"),
    ("c_op sub", "c_op bor"),
    ("c_op bor", "c_op bxor"),
    ("c_op bor", "c_op add"),
    ("c_op bor", "c_op sub"),
    ("c_op band", "c_op bxor"),
    ("c_op band", "c_op add"),
    ("c_op band", "c_op sub"),
    ("c_op bxor", "c_op band"),
    ("c_op bxor", "c_op add"),
    ("c_op bxor", "c_op sub"),
    ("c_op shl", "c_op lshr"),
    ("c_op shl", "c_op ashr"),
    ("c_op lshr", "c_op shl"),
    ("c_op ashr", "c_op shl"),
    ("c_op fst", "c_op snd"),
    ("c_op snd", "c_op fst"),
)

_BV_CONST_RE = re.compile(r"\(bv (BV(?:8|16|32|64)) (N\d+|<[0-9A-F]+>)\)")


def _parse_nat_tok(tok: str) -> int:
    if tok.startswith("N"):
        return int(tok[1:])
    return int(tok[1:-1], 16)


def _fmt_nat_tok(n: int) -> str:
    return f"N{n}" if n <= 15 else f"<{n:X}>"


def _generate_candidate_wrong_steps(gold_step_cmd: str) -> list[str]:
    """Produce realistic single-mutation variants of a gold `STEP` command (enough for depth up to 4+)."""
    cands: list[str] = []
    for src, dst in _OP_SWAPS:
        start = 0
        while True:
            pos = gold_step_cmd.find(src, start)
            if pos < 0:
                break
            mutated = gold_step_cmd[:pos] + dst + gold_step_cmd[pos + len(src) :]
            if mutated != gold_step_cmd and mutated not in cands:
                cands.append(mutated)
            start = pos + len(src)
    ext_matches = list(
        re.finditer(r"\(c_op extract (?:N\d+|<[0-9A-F]+>) (?:N\d+|<[0-9A-F]+>)", gold_step_cmd)
    )
    if len(ext_matches) >= 2:
        for i in range(len(ext_matches)):
            for j in range(len(ext_matches)):
                if i == j:
                    continue
                a, b = ext_matches[i].group(0), ext_matches[j].group(0)
                if a != b:
                    mutated = (
                        gold_step_cmd[: ext_matches[i].start()]
                        + b
                        + gold_step_cmd[ext_matches[i].end() :]
                    )
                    if mutated not in cands:
                        cands.append(mutated)
    bv_widths = {"BV8": 8, "BV16": 16, "BV32": 32, "BV64": 64}
    for m in _BV_CONST_RE.finditer(gold_step_cmd):
        bvt, ntok = m.group(1), m.group(2)
        w = bv_widths[bvt]
        mask = (1 << w) - 1
        val = _parse_nat_tok(ntok)
        for nv in (
            (val + 1) & mask,
            (val - 1) & mask,
            (val + 2) & mask,
            (val - 2) & mask,
            (val ^ 1) & mask,
            (val ^ 2) & mask,
            (val ^ 4) & mask,
            (val ^ 8) & mask,
            (val ^ 16) & mask,
            (val + 3) & mask,
            (val - 3) & mask,
        ):
            if nv != val:
                rep = f"(bv {bvt} {_fmt_nat_tok(nv)})"
                mutated = gold_step_cmd[: m.start()] + rep + gold_step_cmd[m.end() :]
                if mutated not in cands:
                    cands.append(mutated)
    return cands


def build_forced_recovery_problems(
    eval_jsonl_path: str | Path | None = None,
    *,
    problems_override: list[dict[str, Any]] | None = None,
    n_problems: int = 100,
    n_failures: int = 1,
    family_targets: dict[str, int] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build stratified forced-recovery benchmark items from `eval_problems.jsonl` or `problems_override`."""
    assert n_failures >= 1
    if problems_override is not None:
        all_rows = list(problems_override)
    elif eval_jsonl_path is not None:
        all_rows = load_eval_problems(eval_jsonl_path)
    else:
        raise ValueError("Must provide either eval_jsonl_path or problems_override")

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        by_fam.setdefault(row["family"], []).append(row)

    if family_targets is None:
        if problems_override is not None:
            family_targets = {fam: len(rows) for fam, rows in by_fam.items()}
        else:
            family_targets = {
                "unary_bithack": 40,
                "multi_arg_dag": 25,
                "cross_width": 25,
                "modular_cut": 10,
            }

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    fail_mode_idx = 0

    for fam, target_cnt in family_targets.items():
        pool = list(by_fam.get(fam, []))
        got = 0
        for row in pool:
            if got >= target_cnt:
                break
            setup = row["setup_cmds"]
            gold = row["gold_cmds"]

            if (
                len(gold) >= 3
                and gold[0].startswith("STEP @0")
                and ":= ?1" not in gold[0]
                and gold[1].startswith("TRY ?0")
            ):
                prefix_before: list[str] = []
                gold_step = gold[0]
                try_cmd = gold[1]
                back_cmd = "BACK @0"
            elif (
                len(gold) >= 4
                and gold[0].startswith("STEP @0")
                and gold[1].startswith("STEP @1")
                and gold[2].startswith("TRY ?0")
            ):
                prefix_before = [gold[0]]
                gold_step = gold[1]
                try_cmd = gold[2]
                back_cmd = "BACK @1"
            else:
                continue

            wrong_cands = _generate_candidate_wrong_steps(gold_step)
            rng.shuffle(wrong_cands)

            sess = tracett_core.Session(max_turns=128)
            setup_ok = True
            for c in setup + prefix_before:
                if sess.step_str(c).startswith("FAIL"):
                    setup_ok = False
                    break
            if not setup_ok:
                continue

            wrong_steps_picked: list[str] = []
            fail_kinds_picked: list[str] = []
            rounds_cmds: list[list[str]] = []
            seen_bans: set[str] = set()

            for w_step in wrong_cands:
                if len(wrong_steps_picked) >= n_failures:
                    break
                prefer_smt = ((fail_mode_idx + len(wrong_steps_picked)) % 2) == 1
                for use_smt in ([True, False] if prefer_smt else [False, True]):
                    fail_cmd = "CALL ?1 := O_SMT" if use_smt else "CALL _ := O_FUZZ ?1"
                    expected_err = "FAIL E_CONF" if use_smt else "FAIL E_TEST"
                    shadow = tracett_core.Session(max_turns=128)
                    ok = True
                    for c in setup + prefix_before:
                        shadow.step_str(c)
                    for prev_r in rounds_cmds:
                        for c in prev_r:
                            shadow.step_str(c)
                    if shadow.step_str(w_step).startswith("FAIL"):
                        ok = False
                    elif shadow.step_str(try_cmd).startswith("FAIL"):
                        ok = False
                    if not ok:
                        continue
                    rep = shadow.step_str(fail_cmd)
                    if rep.startswith(expected_err) and "WIT [" in rep:
                        ban_rep = shadow.step_str(back_cmd)
                        if ban_rep.startswith("BAN") and "WIT [" in ban_rep and ban_rep not in seen_bans:
                            seen_bans.add(ban_rep)
                            wrong_steps_picked.append(w_step)
                            fail_kinds_picked.append("E_CONF" if use_smt else "E_TEST")
                            rounds_cmds.append([w_step, try_cmd, fail_cmd, back_cmd])
                            break

            if len(wrong_steps_picked) == n_failures:
                post_back_cmds = list(prefix_before)
                for r in rounds_cmds:
                    post_back_cmds.extend(r)
                pre_back_cmds = list(prefix_before)
                for r in rounds_cmds[:-1]:
                    pre_back_cmds.extend(r)
                pre_back_cmds.extend(rounds_cmds[-1][:-1])

                items.append(
                    {
                        "id": row["id"],
                        "family": fam,
                        "setup_cmds": setup,
                        "wrong_step_cmd": wrong_steps_picked[0],
                        "wrong_step_cmds": wrong_steps_picked,
                        "gold_step_cmd": gold_step,
                        "back_cmd": back_cmd,
                        "n_failures": n_failures,
                        "fail_kind": fail_kinds_picked[0],
                        "fail_kinds": fail_kinds_picked,
                        "pre_back_cmds": pre_back_cmds,
                        "post_back_cmds": post_back_cmds,
                        "prefix_before": prefix_before,
                        "rounds_cmds": rounds_cmds,
                    }
                )
                fail_mode_idx += 1
                got += 1

    return items[:n_problems]


def slice_forced_recovery_depth(items: list[dict[str, Any]], k_fail: int) -> list[dict[str, Any]]:
    """Slice a max-depth forced-recovery item list to exact failure depth `k_fail >= 0`."""
    sliced: list[dict[str, Any]] = []
    for it in items:
        if k_fail == 0:
            sliced.append(
                {
                    **it,
                    "n_failures": 0,
                    "wrong_step_cmds": [],
                    "pre_back_cmds": [],
                    "post_back_cmds": [],
                }
            )
            continue
        rounds = it["rounds_cmds"][:k_fail]
        prefix_before = it.get("prefix_before", [])
        post_cmds = list(prefix_before)
        for r in rounds:
            post_cmds.extend(r)
        pre_cmds = list(prefix_before)
        for r in rounds[:-1]:
            pre_cmds.extend(r)
        pre_cmds.extend(rounds[-1][:-1])
        sliced.append(
            {
                **it,
                "n_failures": k_fail,
                "wrong_step_cmd": it["wrong_step_cmds"][0],
                "wrong_step_cmds": it["wrong_step_cmds"][:k_fail],
                "fail_kinds": it["fail_kinds"][:k_fail],
                "pre_back_cmds": pre_cmds,
                "post_back_cmds": post_cmds,
            }
        )
    return sliced


def evaluate_forced_recovery_condition(
    model: TraceTTLM,
    items: list[dict[str, Any]],
    *,
    entry: str,
    condition: str,
    k: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_turns: int = 14,
    max_cmd_tokens: int = 140,
    batch_problems: int = 10,
    device: str | torch.device = "cuda",
    seed: int = 42,
    return_outcomes: bool = False,
    backend: str = "track_a",
    wit_policy: str = "all",
) -> dict[str, Any]:
    """Run one (entry × condition) arm of Forced-Recovery Ablation."""
    assert entry in ("post_back", "pre_back")
    assert condition in ("three_zone_wit", "three_zone_no_wit", "three_zone_latest_1", "flat_cot")

    strip_wit = condition == "three_zone_no_wit"
    flat_cot = condition == "flat_cot"
    eff_wit_policy = wit_policy
    if condition == "three_zone_latest_1" and eff_wit_policy == "all":
        eff_wit_policy = "latest_1"
    elif condition == "three_zone_no_wit" and eff_wit_policy == "all":
        eff_wit_policy = "none"
    prefix_key = "post_back_cmds" if entry == "post_back" else "pre_back_cmds"

    probs = [
        {
            "id": it["id"],
            "family": it["family"],
            "setup_cmds": it["setup_cmds"],
            "forced_prefix_cmds": it.get(prefix_key, it.get("forced_prefix_cmds", [])),
        }
        for it in items
    ]

    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    t0 = time.time()

    all_groups: list[list[EpisodeRollout]] = []
    by_family: dict[str, list[list[EpisodeRollout]]] = {}
    reproposed_wrong_eps = 0
    emitted_back_eps = 0
    eval_eps = 0
    wit_eval_eps = 0
    eval_solved_eps = 0
    total_eps = 0
    outcomes: list[dict[str, Any]] = []

    for start in range(0, len(probs), batch_problems):
        chunk_p = probs[start : start + batch_problems]
        chunk_it = items[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk_p,
            group_size=k,
            device=device,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            temperature=temperature,
            top_p=top_p,
            use_mask=True,
            strip_wit=strip_wit,
            flat_cot=flat_cot,
            allow_back_in_flat=True,
            seed=seed + start,
            backend=backend,
            wit_policy=eff_wit_policy,
        )
        for it, g in zip(chunk_it, groups):
            all_groups.append(g)
            by_family.setdefault(it["family"], []).append(g)
            wrong_list = it.get("wrong_step_cmds")
            if wrong_list is None:
                wrong_list = [it["wrong_step_cmd"]] if it.get("wrong_step_cmd") else []
            wrong_norms = {
                tracett_core.py_detokenize(list(tracett_core.py_tokenize(ws))).strip()
                for ws in wrong_list
            }
            any_reproposed = False
            any_eval = False
            any_wit_eval = False
            for ep in g:
                total_eps += 1
                if ep.had_back:
                    emitted_back_eps += 1
                reproposed = False
                ep_eval = False
                ep_wit_eval = False
                for turn in ep.turns:
                    cmd_txt = tracett_core.py_detokenize(turn.cmd_tokens).strip()
                    if wrong_norms and cmd_txt in wrong_norms:
                        reproposed = True
                    if cmd_txt.startswith("EVAL "):
                        ep_eval = True
                        if cmd_txt.startswith("EVAL (L0") or cmd_txt.startswith("EVAL (run"):
                            ep_wit_eval = True
                if reproposed:
                    reproposed_wrong_eps += 1
                    any_reproposed = True
                if ep_eval:
                    eval_eps += 1
                    any_eval = True
                    if ep.succeeded:
                        eval_solved_eps += 1
                if ep_wit_eval:
                    wit_eval_eps += 1
                    any_wit_eval = True
            if return_outcomes:
                outcomes.append(
                    {
                        "id": it["id"],
                        "family": it["family"],
                        "passed": bool(any(ep.succeeded for ep in g)),
                        "pass_count": sum(1 for ep in g if ep.succeeded),
                        "k": len(g),
                        "e_term_count": sum(ep.e_term_count for ep in g),
                        "reproposed_wrong": any_reproposed,
                        "used_eval": any_eval,
                        "used_wit_eval": any_wit_eval,
                        "peak_prompt_tokens": max(ep.peak_prompt_tokens for ep in g),
                    }
                )

    elapsed_s = time.time() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device_obj) / 1e9 if device_obj.type == "cuda" else 0.0
    )

    report = summarize_groups(all_groups)
    report["entry"] = entry
    report["condition"] = condition
    report["k"] = k
    report["temperature"] = temperature
    report["total_episodes"] = total_eps
    report["reproposed_wrong_rate"] = reproposed_wrong_eps / float(max(1, total_eps))
    report["reproposed_wrong_eps"] = reproposed_wrong_eps
    report["emitted_back_rate"] = emitted_back_eps / float(max(1, total_eps))
    report["eval_eps"] = eval_eps
    report["eval_rate"] = eval_eps / float(max(1, total_eps))
    report["wit_eval_eps"] = wit_eval_eps
    report["wit_eval_rate"] = wit_eval_eps / float(max(1, total_eps))
    report["eval_solved_eps"] = eval_solved_eps
    report["elapsed_s"] = round(elapsed_s, 2)
    report["episodes_per_sec"] = round(total_eps / max(1e-6, elapsed_s), 2)
    report["peak_vram_gb"] = round(peak_vram_gb, 3)
    report["per_family"] = {fam: summarize_groups(gs) for fam, gs in sorted(by_family.items())}
    if return_outcomes:
        report["problem_outcomes"] = outcomes
    return report


# ============================================================================
# Core Ablation Wrappers
# ============================================================================

def run_ablation_3zone_vs_flat(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    k: int = 4,
    temperature: float = 0.6,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (a): 3-zone BACK/BAN/WIT vs. flat chronological CoT (no BACK)."""
    res_3zone = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, flat_cot=False, device=device, seed=seed
    )
    res_flat = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, flat_cot=True, device=device, seed=seed
    )
    return {"three_zone": res_3zone, "flat_cot": res_flat}


def run_ablation_wit(
    model: TraceTTLM,
    problems: list[dict[str, Any]],
    *,
    k: int = 4,
    temperature: float = 0.6,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (b): Counterexample WIT enabled vs. WIT stripped."""
    res_wit = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, strip_wit=False, device=device, seed=seed
    )
    res_no_wit = evaluate_policy_batched(
        model, problems, k=k, temperature=temperature, strip_wit=True, device=device, seed=seed
    )
    return {"wit_enabled": res_wit, "wit_stripped": res_no_wit}


def run_ablation_arch(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    max_steps: int = 100,
    batch_size: int = 8,
    grad_accum: int = 2,
    block_size: int = 512,
    device: str | torch.device = "cuda",
    use_compile: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (c): 12L/d_model=256 (~10.0M) vs. 8L/d_model=320 (~10.4M) SFT comparison."""
    from torch.utils.data import DataLoader
    from tracett_lm.train.sft import PackedSegmentDataset

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_ds = PackedSegmentDataset(Path(data_dir) / "train.pt", block_size=block_size)
    val_ds = PackedSegmentDataset(Path(data_dir) / "val.pt", block_size=block_size)

    results: dict[str, Any] = {}
    for preset in ("12l_256d", "8l_320d"):
        torch.manual_seed(seed)
        cfg = ModelConfig.preset(preset)
        model = TraceTTLM(cfg)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
        ckpt = out_path / f"ablation_{preset}.pt"
        summary = train_sft(
            model,
            train_loader,
            val_loader,
            epochs=max(1, (max_steps * grad_accum) // max(1, len(train_loader)) + 2),
            grad_accum_steps=grad_accum,
            warmup_steps=max(5, max_steps // 10),
            eval_interval=max(10, max_steps // 2),
            log_interval=max(10, max_steps // 4),
            max_steps=max_steps,
            checkpoint_path=ckpt,
            device=str(device),
            use_compile=use_compile,
        )
        results[preset] = {
            "params": model.count_parameters(),
            **summary,
        }
    return results


def run_ablation_grpo_sign_vs_naive(
    sft_checkpoint: str | Path,
    eval_problems: list[dict[str, Any]],
    out_dir: str | Path,
    *,
    grpo_steps: int = 20,
    problems_per_step: int = 4,
    group_size: int = 4,
    lr: float = 3e-5,
    kl_beta: float = 0.02,
    eval_k: int = 4,
    eval_temp: float = 0.6,
    eval_exclude_jsonl: str | Path | None = None,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (d): Sign-aware rollback GRPO vs. Naive rollback GRPO from the exact same SFT init."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_model, _ = load_checkpoint(sft_checkpoint, device=device)

    baseline_eval = evaluate_policy_batched(
        base_model, eval_problems, k=eval_k, temperature=eval_temp, device=device, seed=seed
    )
    results: dict[str, Any] = {"sft_baseline": baseline_eval}

    for mode in ("sign_aware", "naive"):
        policy = copy.deepcopy(base_model).to(device)
        ckpt = out_path / f"grpo_{mode}.pt"
        train_res = train_grpo(
            policy,
            num_steps=grpo_steps,
            problems_per_step=problems_per_step,
            group_size=group_size,
            lr=lr,
            kl_beta=kl_beta,
            rollback_mode=mode,
            eval_exclude_jsonl=eval_exclude_jsonl,
            checkpoint_out=ckpt,
            device=device,
            seed=seed,
        )
        eval_res = evaluate_policy_batched(
            policy, eval_problems, k=eval_k, temperature=eval_temp, device=device, seed=seed
        )
        results[mode] = {
            "train": {k: v for k, v in train_res.items() if k != "history"},
            "eval": eval_res,
        }
    return results


# ============================================================================
# Zero-Axiom, Mid-Branch LEARN, Witness-EVAL, & Latency/VRAM Audits
# ============================================================================

def audit_lean_init_zero_axioms(
    model: Any,
    *,
    device: str = "cuda",
    wit_policy: str = "latest_1",
    seed: int = 42,
) -> dict[str, Any]:
    """Audit `tracked_axiom_count` on every solved Lean 4 `Init.Core`/`Init.Data` theorem."""
    gs = collect_batched_rollouts(
        model,
        list(LEAN_INIT_TRANSFER_BENCHMARK),
        group_size=1,
        device=device,
        max_turns=18,
        max_cmd_tokens=96,
        temperature=0.0,
        use_mask=True,
        backend="lean",
        wit_policy=wit_policy,
        seed=seed,
    )
    pure_0ax = 0
    pure_via_smt = 0
    inv_ok = 0
    smt_violators: list[str] = []
    for prob, g in zip(LEAN_INIT_TRANSFER_BENCHMARK, gs):
        ep = g[0]
        if ep.succeeded:
            if prob["family"] == "StateSpace.Inv":
                inv_ok += 1
            elif ep.tracked_axiom_count == 0:
                pure_0ax += 1
            else:
                pure_via_smt += 1
                smt_violators.append(prob["id"])
    return {
        "pure_0ax": pure_0ax,
        "pure_total": 26,
        "pure_via_smt": pure_via_smt,
        "inv_ok": inv_ok,
        "inv_total": 4,
        "total_solved": pure_0ax + pure_via_smt + inv_ok,
        "smt_violators": smt_violators,
    }


def eval_lean_k1_with_audit(
    model: torch.nn.Module,
    problems: list[dict[str, Any]],
    *,
    device: str,
    wit_policy: str = "latest_1",
    max_turns: int = 24,
    batch_problems: int = 25,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Single batched greedy pass returning BOTH the standard report (with Wilson CIs + outcomes)
    AND the exact zero-axiom / mid-branch `LEARN` audit from the identical rollouts.
    """
    t0 = time.perf_counter()
    pure_0ax = 0
    pure_total = 0
    pure_via_smt = 0
    oracle_solved = 0
    oracle_total = 0
    total_solved = 0
    mid_branch_learn_eps = 0
    mid_branch_learn_solved = 0
    smt_violators: list[str] = []
    learn_solved_ids: list[str] = []
    per_thm: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    total_turns = 0
    total_e_term = 0
    total_back = 0
    eps_with_back = 0
    back_recovered = 0
    total_dup_ban = 0
    peak_toks_sum = 0.0
    solved_turns_sum = 0
    per_fam_acc: dict[str, dict[str, Any]] = {}

    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=1,
            device=device,
            max_turns=max_turns,
            temperature=0.0,
            use_mask=True,
            backend="lean",
            wit_policy=wit_policy,
            seed=seed + start,
        )
        for prob, grp in zip(chunk, groups):
            ep = grp[0]
            fam = str(prob["family"])
            is_pure = fam in PURE_LEAN_TRANSFER_FAMILIES
            if is_pure:
                pure_total += 1
            else:
                oracle_total += 1
            solved = bool(ep.succeeded)
            ax = int(ep.tracked_axiom_count)
            used_learn = any(bool(t.cmd_tokens) and t.cmd_tokens[0] == LEARN_ID for t in ep.turns)
            if used_learn:
                mid_branch_learn_eps += 1
                if solved:
                    mid_branch_learn_solved += 1
                    learn_solved_ids.append(prob["id"])
            if solved:
                total_solved += 1
                solved_turns_sum += len(ep.turns)
                if is_pure:
                    if ax == 0:
                        pure_0ax += 1
                    else:
                        pure_via_smt += 1
                        smt_violators.append(prob["id"])
                else:
                    oracle_solved += 1

            total_turns += len(ep.turns)
            total_e_term += int(ep.e_term_count)
            total_back += int(ep.back_count)
            if ep.had_back:
                eps_with_back += 1
                if solved:
                    back_recovered += 1
            total_dup_ban += int(ep.dup_ban_count)
            peak_toks_sum += float(ep.peak_prompt_tokens)

            fa = per_fam_acc.setdefault(fam, {"n": 0, "pass": 0, "turns": 0, "e_term": 0})
            fa["n"] += 1
            fa["pass"] += int(solved)
            fa["turns"] += len(ep.turns)
            fa["e_term"] += int(ep.e_term_count)

            outcomes.append(
                {
                    "id": prob["id"],
                    "family": fam,
                    "passed": solved,
                    "pass_count": int(solved),
                    "k": 1,
                    "e_term_count": int(ep.e_term_count),
                    "dup_ban_count": int(ep.dup_ban_count),
                    "had_back": bool(ep.had_back),
                    "peak_prompt_tokens": int(ep.peak_prompt_tokens),
                    "turns_ep0": len(ep.turns),
                    "tracked_axiom_count": ax,
                    "used_mid_branch_learn": used_learn,
                }
            )
            per_thm.append(
                {
                    "id": prob["id"],
                    "family": fam,
                    "solved": solved,
                    "tracked_axiom_count": ax,
                    "used_mid_branch_learn": used_learn,
                    "turns": len(ep.turns),
                }
            )

    n = len(problems)
    per_family: dict[str, Any] = {}
    for fam, fa in sorted(per_fam_acc.items()):
        fn = fa["n"]
        fp = fa["pass"]
        per_family[fam] = {
            "num_problems": fn,
            "pass@1": fp / float(max(1, fn)),
            "pass@k": fp / float(max(1, fn)),
            "e_term_rate": fa["e_term"] / float(max(1, fa["turns"])),
        }

    rep = attach_wilson_cis(
        {
            "num_problems": n,
            "pass@1": total_solved / float(max(1, n)),
            "pass@k": total_solved / float(max(1, n)),
            "e_term_rate": total_e_term / float(max(1, total_turns)),
            "back_count": total_back,
            "episodes_with_back": eps_with_back,
            "back_recovery_rate": back_recovered / float(max(1, eps_with_back)),
            "dup_ban_count": total_dup_ban,
            "avg_peak_prompt_tokens": peak_toks_sum / float(max(1, n)),
            "avg_turns_solved": solved_turns_sum / float(max(1, total_solved)),
            "k": 1,
            "per_family": per_family,
            "problem_outcomes": outcomes,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    )
    audit = {
        "pure_0ax": pure_0ax,
        "pure_total": pure_total,
        "pure_via_smt": pure_via_smt,
        "oracle_solved": oracle_solved,
        "oracle_total": oracle_total,
        "total_solved": total_solved,
        "mid_branch_learn_eps": mid_branch_learn_eps,
        "mid_branch_learn_solved": mid_branch_learn_solved,
        "learn_solved_ids": learn_solved_ids,
        "smt_violators": smt_violators,
        "per_theorem": per_thm,
    }
    return rep, audit


_eval_lean_k1_with_audit = eval_lean_k1_with_audit


def audit_track_a_wit_eval(
    model: torch.nn.Module,
    problems: list[dict[str, Any]],
    *,
    device: str,
    wit_policy: str = "latest_1",
    max_turns: int = 16,
    batch_problems: int = 25,
) -> dict[str, Any]:
    """Audit live `EVAL` (including witness-driven `EVAL (L0 ...)` after `WIT`) usage on Track-A problems."""
    eval_eps = 0
    eval_solved = 0
    wit_eval_eps = 0
    wit_eval_solved = 0
    total_solved = 0
    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        groups = collect_batched_rollouts(
            model,
            chunk,
            group_size=1,
            device=device,
            max_turns=max_turns,
            temperature=0.0,
            use_mask=True,
            backend="track_a",
            wit_policy=wit_policy,
            seed=42 + start,
        )
        for grp in groups:
            ep = grp[0]
            solved = bool(ep.succeeded)
            cmd_strs = [tracett_core.py_detokenize(t.cmd_tokens) for t in ep.turns if t.cmd_tokens]
            used_eval = any(bool(t.cmd_tokens) and t.cmd_tokens[0] == EVAL_ID for t in ep.turns)
            used_wit_probe = any(c.startswith("EVAL (L0 ") or c.startswith("EVAL (run ") for c in cmd_strs)
            if solved:
                total_solved += 1
            if used_eval:
                eval_eps += 1
                if solved:
                    eval_solved += 1
            if used_wit_probe:
                wit_eval_eps += 1
                if solved:
                    wit_eval_solved += 1
    return {
        "n": len(problems),
        "total_solved": total_solved,
        "eval_eps": eval_eps,
        "eval_solved": eval_solved,
        "wit_eval_eps": wit_eval_eps,
        "wit_eval_solved": wit_eval_solved,
    }


_audit_track_a_wit_eval = audit_track_a_wit_eval


def measure_rollout_latency_and_vram(
    model: torch.nn.Module,
    problems: list[dict[str, Any]],
    *,
    device: str = "cuda",
    wit_policy: str = "latest_1",
) -> dict[str, Any]:
    """Measure matched greedy KV-cached rollout latency (ms/token) and peak eval VRAM on 20 Track-A problems."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    _ = collect_batched_rollouts(
        model,
        problems[:2],
        group_size=1,
        device=device,
        max_turns=12,
        temperature=0.0,
        use_mask=True,
        backend="track_a",
        wit_policy=wit_policy,
        seed=42,
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    groups = collect_batched_rollouts(
        model,
        problems[:20],
        group_size=1,
        device=device,
        max_turns=14,
        temperature=0.0,
        use_mask=True,
        backend="track_a",
        wit_policy=wit_policy,
        seed=42,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_gb = torch.cuda.max_memory_allocated(dev) / 1e9
    else:
        peak_vram_gb = 0.0
    elapsed_s = time.perf_counter() - t0
    gen_tokens = sum(sum(len(t.cmd_tokens) for t in g[0].turns) for g in groups)
    return {
        "n_problems": len(problems[:20]),
        "total_gen_tokens": gen_tokens,
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_token": round(1000.0 * elapsed_s / max(1, gen_tokens), 3),
        "tokens_per_sec": round(gen_tokens / max(1e-6, elapsed_s), 2),
        "peak_eval_vram_gb": round(peak_vram_gb, 3),
    }


_measure_rollout_latency_and_vram = measure_rollout_latency_and_vram


# ============================================================================
# CLI Entrypoint (`python -m tracett_lm.eval.runner`)
# ============================================================================

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a TraceTT-LM checkpoint on JSONL benchmarks")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved .pt checkpoint")
    parser.add_argument("--eval-file", type=Path, required=True, help="Path to eval_problems.jsonl")
    parser.add_argument("--k", type=int, default=1, help="Number of attempts per problem (pass@k)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--no-mask", action="store_true", help="Disable LL(2) + scope logit mask")
    parser.add_argument("--max-problems", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-cmd-tokens", type=int, default=160)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smt-timeout-ms", type=int, default=5000)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    model, ckpt = load_checkpoint(args.checkpoint, device=args.device)
    print(
        f"Loaded checkpoint {args.checkpoint} (step={ckpt.get('step')}, "
        f"val_ppl={ckpt.get('val_ppl')}, params={model.count_parameters():,})",
        flush=True,
    )

    metrics = evaluate_benchmark(
        model,
        args.eval_file,
        device=args.device,
        k=args.k,
        temperature=args.temperature,
        top_p=args.top_p,
        use_mask=not args.no_mask,
        max_problems=args.max_problems,
        max_turns=args.max_turns,
        max_cmd_tokens=args.max_cmd_tokens,
        seed=args.seed,
        smt_timeout_ms=args.smt_timeout_ms,
    )

    print(json.dumps(metrics, indent=2), flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
