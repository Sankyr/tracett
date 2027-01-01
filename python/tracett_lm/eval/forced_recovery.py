"""Forced-recovery problem construction and multi-failure depth-scaling evaluation."""

from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
import tracett_core

from tracett_lm.model import TraceTTLM
from tracett_lm.session import make_session, replay_session
from tracett_lm.tokens import (
    fmt_nat_tok as _fmt_nat_tok,
    parse_nat_tok as _parse_nat_tok,
)
from tracett_lm.train.rollouts import EpisodeRollout, collect_batched_rollouts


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
        from tracett_lm.eval.runner import load_eval_problems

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

            try:
                make_session(setup + prefix_before, max_turns=128)
            except ValueError:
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
                    hist = [c for prev_r in rounds_cmds for c in prev_r]
                    shadow = replay_session(
                        setup + prefix_before, hist, max_turns=128, check_setup=False
                    )
                    ok = True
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

    from tracett_lm.eval.runner import summarize_groups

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


