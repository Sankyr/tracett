"""Reusable post-evaluation failing-trace auditor (Milestone 8 Standing Audit Gate).

Deterministically samples unsolved problems per family, captures/replays their
turn-by-turn `(cmd, reply)` transcripts, classifies root causes across the canonical
failure taxonomy, and renders both structured JSON and Markdown report summaries.
"""

from __future__ import annotations

import random
import re
from typing import Any, Callable, Sequence

import torch
import tracett_core

from tracett_lm.model.decode import default_kv_cache_mode
from tracett_lm.session import make_session
from tracett_lm.tokens import NEWLINE_ID

FAILURE_CATEGORIES: tuple[str, ...] = (
    "dup_ban_loop",
    "e_term",
    "cross_track_bleed",
    "non_mutating_cap",
    "elaborator_e_type",
    "unif_fail",
    "unsup_fail",
    "oracle_fail_e_test",
    "oracle_fail_e_conf",
    "turn_budget_exhausted",
)

# Priority order for assigning a single primary root cause to a failing trace.
_PRIMARY_PRIORITY: tuple[str, ...] = (
    "cross_track_bleed",
    "dup_ban_loop",
    "non_mutating_cap",
    "e_term",
    "elaborator_e_type",
    "unif_fail",
    "unsup_fail",
    "oracle_fail_e_conf",
    "oracle_fail_e_test",
    "turn_budget_exhausted",
)

_TRACK_A_BLEED_RE = re.compile(
    r"(?:^|\s|\()(?:c_var|c_const|c_let|c_op|c_app|Code|run|cost|O_FUZZ|BV8|BV16|BV32|BV64)\b"
    r"|^\s*(?:STEP\s+@|EVAL\b)"
)
_TRACK_B_BLEED_RE = re.compile(
    r"^\s*(?:IND|RW|UNFOLD|INTRO)\b"
    r"|(?:^|\s|\()(?:List|cons|nil|Reach|Inv|succ|Nat)\b"
)


def _is_cross_track_bleed(cmd: str, backend: str) -> bool:
    if backend == "lean":
        return bool(_TRACK_A_BLEED_RE.search(cmd))
    if backend == "track_a":
        return bool(_TRACK_B_BLEED_RE.search(cmd))
    return False


def _normalize_turns(turns: Sequence[Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in turns:
        if isinstance(item, dict):
            cmd = str(item.get("cmd", ""))
            rep = str(item.get("reply", ""))
            out.append((cmd, rep))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            out.append((str(item[0]), str(item[1])))
        elif hasattr(item, "cmd_tokens") and hasattr(item, "reply_text"):
            toks = list(item.cmd_tokens)
            if toks and toks[-1] == NEWLINE_ID:
                toks = toks[:-1]
            cmd = tracett_core.py_detokenize(toks) if toks else ""
            out.append((cmd, str(item.reply_text)))
    return out


def _is_non_mutating_turn(cmd: str, reply: str) -> bool:
    if reply.startswith("FAIL") or reply.startswith("RES"):
        return True
    if cmd.startswith("EVAL") or "O_FUZZ" in cmd:
        return True
    return False


def classify_trace_failure(
    turns: Sequence[Any],
    *,
    backend: str = "track_a",
    terminated: bool = False,
    succeeded: bool = False,
    dup_ban_count: int | None = None,
    non_mutating_cap: int = 8,
) -> dict[str, Any]:
    """Classify a failing trace's root causes across `FAILURE_CATEGORIES`.

    Returns a dictionary containing `primary_cause`, `tags`, and summary counters.
    """
    norm_turns = _normalize_turns(turns)
    tags_set: set[str] = set()

    seen_bans: set[str] = set()
    inferred_dup_bans = 0
    seen_failed_cmds: dict[str, int] = {}
    had_ban = False
    e_term_count = 0
    fail_count = 0
    ban_count = 0
    non_mut_streak = 0
    max_non_mut_streak = 0

    for cmd, reply in norm_turns:
        if _is_cross_track_bleed(cmd, backend):
            tags_set.add("cross_track_bleed")

        if reply.startswith("BAN"):
            ban_count += 1
            had_ban = True
            if reply in seen_bans:
                inferred_dup_bans += 1
            else:
                seen_bans.add(reply)
            non_mut_streak = 0
        elif reply.startswith("FAIL"):
            fail_count += 1
            seen_failed_cmds[cmd] = seen_failed_cmds.get(cmd, 0) + 1
            if had_ban and seen_failed_cmds[cmd] >= 2:
                inferred_dup_bans += 1

            if reply.startswith("FAIL E_TERM") or "E_TERM" in reply:
                e_term_count += 1
                tags_set.add("e_term")
            if reply.startswith("FAIL E_TYPE"):
                tags_set.add("elaborator_e_type")
            if reply.startswith("FAIL E_UNIF"):
                tags_set.add("unif_fail")
            if reply.startswith("FAIL E_UNSUP"):
                tags_set.add("unsup_fail")
            if reply.startswith("FAIL E_TEST"):
                tags_set.add("oracle_fail_e_test")
            if reply.startswith("FAIL E_CONF"):
                tags_set.add("oracle_fail_e_conf")
            if reply.startswith("FAIL E_FUEL") or "non_mutating" in reply.lower():
                tags_set.add("non_mutating_cap")

            non_mut_streak += 1
            max_non_mut_streak = max(max_non_mut_streak, non_mut_streak)
        elif _is_non_mutating_turn(cmd, reply):
            non_mut_streak += 1
            max_non_mut_streak = max(max_non_mut_streak, non_mut_streak)
        else:
            non_mut_streak = 0

    eff_dup_ban = max(int(dup_ban_count or 0), inferred_dup_bans)
    if eff_dup_ban > 0:
        tags_set.add("dup_ban_loop")

    if terminated and not succeeded and max_non_mut_streak >= non_mutating_cap:
        tags_set.add("non_mutating_cap")

    if not succeeded and (not terminated or not tags_set):
        tags_set.add("turn_budget_exhausted")

    primary = "turn_budget_exhausted"
    for cat in _PRIMARY_PRIORITY:
        if cat in tags_set:
            primary = cat
            break

    ordered_tags = [c for c in FAILURE_CATEGORIES if c in tags_set]
    return {
        "primary_cause": primary,
        "tags": ordered_tags,
        "num_turns": len(norm_turns),
        "dup_ban_count": eff_dup_ban,
        "e_term_count": e_term_count,
        "fail_count": fail_count,
        "ban_count": ban_count,
        "last_reply": norm_turns[-1][1] if norm_turns else "",
    }


def _replay_turns_for_problem(
    setup_cmds: Sequence[str],
    cmd_history: Sequence[str | Sequence[int]],
    *,
    backend: str,
    wit_policy: str,
    max_turns: int,
    smt_timeout_ms: int = 3000,
) -> dict[str, Any]:
    sess = make_session(
        setup_cmds,
        backend=backend,
        wit_policy=wit_policy,
        max_turns=max(max_turns, len(cmd_history) + 16),
        smt_timeout_ms=smt_timeout_ms,
    )
    turns: list[tuple[str, str]] = []
    for item in cmd_history:
        if isinstance(item, str):
            cmd_txt = item
            rep_txt = sess.step_str(item)
        else:
            toks = [int(t) for t in item if int(t) != NEWLINE_ID]
            cmd_txt = tracett_core.py_detokenize(toks) if toks else ""
            _, rep_txt = sess.step_tokens(toks)
        turns.append((cmd_txt, rep_txt))
        if sess.succeeded or sess.terminated:
            break
    return {
        "turns": turns,
        "succeeded": bool(sess.succeeded),
        "terminated": bool(sess.terminated),
        "tracked_axiom_count": int(sess.tracked_axiom_count),
    }


def _is_unsolved_outcome(outcome: dict[str, Any], *, strict_zero_axioms: bool) -> bool:
    if not outcome.get("passed", False):
        return True
    if strict_zero_axioms:
        ax = int(outcome.get("pure_tracked_axioms", outcome.get("tracked_axiom_count", 0)) or 0)
        if ax > 0:
            return True
    return False


def audit_failing_traces(
    *,
    unsolved_problems: Sequence[dict[str, Any]] | None = None,
    rollouts: Sequence[Any] | None = None,
    search_report: dict[str, Any] | None = None,
    problems: Sequence[dict[str, Any]] | None = None,
    model: Any | None = None,
    replay_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    backend: str = "track_a",
    wit_policy: str = "latest_1",
    per_family: int = 8,
    seed: int = 42,
    strict_zero_axioms: bool = False,
    max_turns: int = 16,
    max_cmd_tokens: int = 140,
    non_mutating_cap: int = 8,
    max_trace_turns: int = 20,
    device: str | torch.device = "cpu",
    num_loops: int | None = None,
    kv_cache_mode: str | None = None,
) -> dict[str, Any]:
    """Deterministically sample and classify unsolved traces across families.

    Accepts one of:
      1. `rollouts`: a sequence of `EpisodeRollout` objects (from `collect_batched_rollouts`),
      2. `search_report` + optional `problems`: extracts unsolved items from `problem_outcomes`,
      3. `unsolved_problems`: pre-filtered unsolved problem dicts (optionally carrying `turns` or
         `cmds`/`cmd_history`, or captured via `replay_fn` or `model`).

    Returns a JSON-serializable audit dict with overall counts, per-family counts, and
    compact sampled trace transcripts.
    """
    candidates: list[dict[str, Any]] = []

    if rollouts is not None:
        for ep in rollouts:
            failed = not bool(ep.succeeded) or (
                strict_zero_axioms and int(getattr(ep, "tracked_axiom_count", 0)) > 0
            )
            if not failed:
                continue
            candidates.append(
                {
                    "id": str(ep.problem_id),
                    "family": str(ep.family),
                    "turns": _normalize_turns(ep.turns),
                    "terminated": bool(ep.terminated),
                    "succeeded": bool(ep.succeeded),
                    "dup_ban_count": int(getattr(ep, "dup_ban_count", 0)),
                }
            )
    elif search_report is not None:
        prob_by_id: dict[str, dict[str, Any]] = {}
        if problems is not None:
            for p in problems:
                prob_by_id[str(p["id"])] = dict(p)
        for out in search_report.get("problem_outcomes", []):
            if not _is_unsolved_outcome(out, strict_zero_axioms=strict_zero_axioms):
                continue
            pid = str(out.get("id", ""))
            base = dict(prob_by_id.get(pid, {}))
            base.setdefault("id", pid)
            base.setdefault("family", str(out.get("family", "unknown")))
            if "turns" in out:
                base["turns"] = out["turns"]
            elif "cmds" in out:
                base["cmds"] = out["cmds"]
            base["dup_ban_count"] = int(out.get("dup_ban_count", base.get("dup_ban_count", 0)))
            candidates.append(base)
    elif unsolved_problems is not None:
        for row in unsolved_problems:
            item = dict(row)
            item.setdefault("id", "unknown")
            item.setdefault("family", "unknown")
            candidates.append(item)
    else:
        raise ValueError(
            "Provide one of `rollouts`, `search_report`, or `unsolved_problems` to `audit_failing_traces`."
        )

    # Group deterministically by family, sorted by problem id within each family
    by_family: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_family.setdefault(str(c["family"]), []).append(c)

    rng = random.Random(int(seed))
    sampled: list[dict[str, Any]] = []
    family_totals: dict[str, int] = {}
    for fam in sorted(by_family.keys()):
        fam_items = sorted(by_family[fam], key=lambda r: str(r.get("id", "")))
        family_totals[fam] = len(fam_items)
        if len(fam_items) > per_family:
            picked = rng.sample(fam_items, per_family)
            picked.sort(key=lambda r: str(r.get("id", "")))
        else:
            picked = fam_items
        sampled.extend(picked)

    # Batch-capture greedy rollouts if `model` is provided for items lacking pre-recorded turns
    need_model_indices = [
        i
        for i, row in enumerate(sampled)
        if "turns" not in row
        and "cmds" not in row
        and "cmd_history" not in row
        and replay_fn is None
        and model is not None
        and "setup_cmds" in row
    ]
    if need_model_indices and model is not None:
        from tracett_lm.train.rollouts import collect_batched_rollouts

        raw_model = getattr(model, "_orig_mod", model)
        eff_kv = (
            kv_cache_mode
            if kv_cache_mode is not None
            else default_kv_cache_mode(backend, is_looped=bool(getattr(raw_model, "is_looped", False)))
        )
        model_probs = [sampled[i] for i in need_model_indices]
        groups = collect_batched_rollouts(
            model,
            model_probs,
            group_size=1,
            device=device,
            max_turns=max_turns,
            max_cmd_tokens=max_cmd_tokens,
            temperature=0.0,
            use_mask=True,
            backend=backend,
            wit_policy=wit_policy,
            seed=seed,
            num_loops=num_loops if getattr(raw_model, "is_looped", False) else None,
            kv_cache_mode=eff_kv,
        )
        for idx, grp in zip(need_model_indices, groups):
            ep = grp[0]
            sampled[idx] = {
                **sampled[idx],
                "turns": _normalize_turns(ep.turns),
                "terminated": bool(ep.terminated),
                "succeeded": bool(ep.succeeded),
                "dup_ban_count": max(
                    int(sampled[idx].get("dup_ban_count", 0)),
                    int(ep.dup_ban_count),
                ),
            }

    overall_primary: dict[str, int] = {c: 0 for c in FAILURE_CATEGORIES}
    overall_tags: dict[str, int] = {c: 0 for c in FAILURE_CATEGORIES}
    per_family_stats: dict[str, dict[str, Any]] = {}
    traces_out: list[dict[str, Any]] = []

    for row in sampled:
        fam = str(row.get("family", "unknown"))
        if fam not in per_family_stats:
            per_family_stats[fam] = {
                "unsolved_total": family_totals.get(fam, 0),
                "sampled": 0,
                "primary_counts": {c: 0 for c in FAILURE_CATEGORIES},
                "tag_counts": {c: 0 for c in FAILURE_CATEGORIES},
            }

        if "turns" in row:
            turns = _normalize_turns(row["turns"])
            terminated = bool(row.get("terminated", False))
            succeeded = bool(row.get("succeeded", False))
            dup_ban = int(row.get("dup_ban_count", 0))
        elif ("cmds" in row or "cmd_history" in row) and "setup_cmds" in row:
            hist = row.get("cmds", row.get("cmd_history", ()))
            replayed = _replay_turns_for_problem(
                row["setup_cmds"],
                hist,
                backend=backend,
                wit_policy=wit_policy,
                max_turns=max_turns,
            )
            turns = replayed["turns"]
            terminated = bool(replayed["terminated"])
            succeeded = bool(replayed["succeeded"])
            dup_ban = int(row.get("dup_ban_count", 0))
        elif replay_fn is not None:
            cap = replay_fn(row)
            turns = _normalize_turns(cap.get("turns", ()))
            terminated = bool(cap.get("terminated", False))
            succeeded = bool(cap.get("succeeded", False))
            dup_ban = int(cap.get("dup_ban_count", row.get("dup_ban_count", 0)))
        else:
            turns = []
            terminated = bool(row.get("terminated", False))
            succeeded = bool(row.get("succeeded", False))
            dup_ban = int(row.get("dup_ban_count", 0))

        cls = classify_trace_failure(
            turns,
            backend=backend,
            terminated=terminated,
            succeeded=succeeded,
            dup_ban_count=dup_ban,
            non_mutating_cap=non_mutating_cap,
        )
        p_cause = cls["primary_cause"]
        overall_primary[p_cause] += 1
        per_family_stats[fam]["sampled"] += 1
        per_family_stats[fam]["primary_counts"][p_cause] += 1
        for tag in cls["tags"]:
            overall_tags[tag] += 1
            per_family_stats[fam]["tag_counts"][tag] += 1

        traces_out.append(
            {
                "id": str(row.get("id", "unknown")),
                "family": fam,
                "backend": backend,
                "primary_cause": p_cause,
                "tags": cls["tags"],
                "num_turns": cls["num_turns"],
                "dup_ban_count": cls["dup_ban_count"],
                "e_term_count": cls["e_term_count"],
                "fail_count": cls["fail_count"],
                "ban_count": cls["ban_count"],
                "terminated": terminated,
                "turns": [
                    {"cmd": c, "reply": r}
                    for c, r in turns[:max_trace_turns]
                ],
            }
        )

    return {
        "backend": backend,
        "wit_policy": wit_policy,
        "seed": int(seed),
        "per_family_cap": int(per_family),
        "total_unsolved": len(candidates),
        "sampled_count": len(traces_out),
        "overall_primary_counts": overall_primary,
        "overall_tag_counts": overall_tags,
        "per_family": per_family_stats,
        "traces": traces_out,
    }


def format_failure_audit_markdown(
    audit: dict[str, Any],
    *,
    title: str = "Failing-Trace Root-Cause Audit",
    max_sample_traces: int = 8,
) -> str:
    """Render a structured `audit_failing_traces` result into concise Markdown tables."""
    n = int(audit.get("sampled_count", 0))
    total_u = int(audit.get("total_unsolved", 0))
    lines: list[str] = [
        f"### {title}",
        "",
        (
            f"- **Backend:** `{audit.get('backend', 'unknown')}` | "
            f"**WitPolicy:** `{audit.get('wit_policy', 'unknown')}` | "
            f"**Unsolved:** `{total_u}` (audited `{n}` stratified, cap `{audit.get('per_family_cap')}`/family, seed `{audit.get('seed')}`)"
        ),
        "",
        "| Failure Category | Primary Count | Primary Share | Any-Turn Tag Count |",
        "| --- | ---: | ---: | ---: |",
    ]

    prim = audit.get("overall_primary_counts", {})
    tags = audit.get("overall_tag_counts", {})
    for cat in FAILURE_CATEGORIES:
        pc = int(prim.get(cat, 0))
        tc = int(tags.get(cat, 0))
        if pc == 0 and tc == 0:
            continue
        pct = (100.0 * pc / n) if n > 0 else 0.0
        lines.append(f"| `{cat}` | {pc} | {pct:.1f}% | {tc} |")

    if n == 0:
        lines.append("| *(none — 0 unsolved problems)* | 0 | 0.0% | 0 |")

    per_fam = audit.get("per_family", {})
    if per_fam:
        active_cats = [c for c in FAILURE_CATEGORIES if int(prim.get(c, 0)) > 0]
        if active_cats:
            lines.extend(["", "#### Per-Family Primary Breakdown", ""])
            header = "| Family | Unsolved | Sampled | " + " | ".join(f"`{c}`" for c in active_cats) + " |"
            sep = "| --- | ---: | ---: | " + " | ".join("---:" for _ in active_cats) + " |"
            lines.extend([header, sep])
            for fam in sorted(per_fam.keys()):
                fs = per_fam[fam]
                row_vals = [str(int(fs["primary_counts"].get(c, 0))) for c in active_cats]
                lines.append(
                    f"| `{fam}` | {fs['unsolved_total']} | {fs['sampled']} | " + " | ".join(row_vals) + " |"
                )

    traces = audit.get("traces", [])
    if traces and max_sample_traces > 0:
        lines.extend(["", "#### Sample Failing Traces", ""])
        for tr in traces[:max_sample_traces]:
            tag_str = ", ".join(f"`{t}`" for t in tr.get("tags", []))
            lines.append(
                f"- **`{tr['id']}`** (`{tr['family']}`): primary=`{tr['primary_cause']}` "
                f"(tags: {tag_str}; turns={tr['num_turns']}, dup_ban={tr['dup_ban_count']}, e_term={tr['e_term_count']})"
            )
            for idx, turn in enumerate(tr.get("turns", [])[:6], start=1):
                lines.append(f"  - T{idx}: `{turn['cmd']}` → `{turn['reply']}`")

    return "\n".join(lines) + "\n"
