"""Shared search report schema, budget aggregation, and surviving-`LEARN` accounting."""

from __future__ import annotations

from typing import Any, TypedDict

from tracett_lm.eval.metrics import outcomes_at_budget, wilson_ci


DEFAULT_BUDGETS: tuple[int, ...] = (16, 64, 256)
DEFAULT_K_LADDER: tuple[int, ...] = (1, 4, 16, 64)


class SearchReport(TypedDict, total=False):
    """Canonical report schema shared across Arms A/B/C/D and external baselines."""

    arm: str
    num_problems: int
    at_budget: dict[str, Any]
    at_k: dict[str, Any]
    per_family: dict[str, Any]
    total_kernel_steps: int
    avg_kernel_steps: float
    avg_steps_solved: float
    total_gen_tokens: int
    total_tracked_axioms: int
    pure_tracked_axioms: int
    pure_lean_total: int
    pure_lean_passed_0ax: int
    total_e_term_count: int
    e_term_rate: float
    eval_any_problems: int
    eval_any_rate: float
    total_eval_calls: int
    solved_with_eval: int
    solved_with_wit_probe: int
    learn_any_problems: int
    learn_any_rate: float
    total_learn_calls: int
    solved_with_learn: int
    total_dup_ban_count: int
    dup_ban_problems: int
    dup_ban_rate: float
    elapsed_s: float
    problems_per_sec: float
    steps_per_sec: float
    peak_vram_gb: float
    problem_outcomes: list[dict[str, Any]]


def has_surviving_zone2_learn(snapshot_text: str | None) -> bool:
    """Return True iff the final 3-zone snapshot contains a surviving post-GOAL Zone-2 `LEARN` lemma.

    Zone 1 (before `<Z2>`) holds problem-setup `LEARN` definitions; Zone 3 (after `<Z3>`) may hold
    failed/uncommitted `LEARN` turns (`FAIL E_TYPE`, etc.). Only committed post-`GOAL` `LEARN`
    lemmas enter Zone 2 (`<Z2> ... <Z3>`) and survive `BACK`.
    """
    if not snapshot_text:
        return False
    z2_idx = snapshot_text.find("<Z2>")
    if z2_idx < 0:
        return False
    rest = snapshot_text[z2_idx + len("<Z2>") :]
    z3_idx = rest.find("<Z3>")
    z2_body = rest[:z3_idx] if z3_idx >= 0 else rest
    for line in z2_body.splitlines():
        if line.strip().startswith("LEARN "):
            return True
    return False


def winning_cmd_flags(
    winning_cmds: list[str] | None,
    winning_snapshot: str | None = None,
) -> tuple[bool, bool, bool]:
    """Return `(used_eval, used_wit_probe, used_learn)` for a winning solution.

    When `winning_snapshot` is provided, `used_learn` is determined strictly from surviving
    post-`GOAL` Zone-2 `LEARN` lemmas so failed or rolled-back `LEARN` attempts are not
    miscounted as active lemma solves.
    """
    used_eval = False
    used_wit_probe = False
    cmd_had_learn = False
    if winning_cmds:
        for c in winning_cmds:
            cs = c.strip()
            if cs.startswith("EVAL "):
                used_eval = True
                if cs.startswith("EVAL (L0") or cs.startswith("EVAL (run"):
                    used_wit_probe = True
            elif cs.startswith("LEARN "):
                cmd_had_learn = True
    if winning_snapshot is not None:
        used_learn = has_surviving_zone2_learn(winning_snapshot)
    else:
        used_learn = cmd_had_learn
    return used_eval, used_wit_probe, used_learn


_winning_cmd_flags = winning_cmd_flags


def summarize_budget_outcomes(
    outcomes: list[dict[str, Any]],
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    elapsed_s: float = 0.0,
    peak_vram_gb: float = 0.0,
) -> dict[str, Any]:
    """Summarize exact solve rates, 95% Wilson CIs, and compute efficiency at every budget `B`."""
    n = len(outcomes)
    at_budget: dict[str, Any] = {}
    for B in budgets:
        k_pass = sum(
            1 for o in outcomes if o["passed"] and int(o["steps_to_solve"]) <= B
        )
        lo, hi = wilson_ci(k_pass, n)
        at_budget[str(B)] = {
            "budget": B,
            "pass_count": k_pass,
            "num_problems": n,
            "pass_rate": round(k_pass / max(1, n), 6),
            "wilson_95": [round(lo, 6), round(hi, 6)],
        }
    total_steps = sum(int(o["total_steps"]) for o in outcomes)
    total_gen_tokens = sum(int(o["total_gen_tokens"]) for o in outcomes)
    solved_steps = [int(o["steps_to_solve"]) for o in outcomes if o["passed"]]
    total_tracked_axioms = sum(int(o.get("tracked_axiom_count", o.get("pure_tracked_axioms", 0))) for o in outcomes if o["passed"])
    pure_axioms = sum(int(o.get("pure_tracked_axioms", 0)) for o in outcomes if o["passed"])
    total_e_term_count = sum(int(o.get("e_term_count", 0)) for o in outcomes)
    e_term_rate = round(total_e_term_count / float(max(1, total_steps)), 6)
    pure_total = sum(1 for o in outcomes if o.get("pure_lean", False))
    pure_passed_0ax = sum(
        1
        for o in outcomes
        if o.get("pure_lean", False) and o["passed"] and int(o.get("pure_tracked_axioms", 0)) == 0
    )

    eval_any_problems = sum(1 for o in outcomes if int(o.get("eval_calls", 0)) > 0)
    learn_any_problems = sum(1 for o in outcomes if int(o.get("learn_calls", 0)) > 0)
    total_eval_calls = sum(int(o.get("eval_calls", 0)) for o in outcomes)
    total_learn_calls = sum(int(o.get("learn_calls", 0)) for o in outcomes)
    total_dup_ban_count = sum(int(o.get("dup_ban_count", 0)) for o in outcomes)
    dup_ban_problems = sum(1 for o in outcomes if int(o.get("dup_ban_count", 0)) > 0)

    solved_with_eval = 0
    solved_with_wit_probe = 0
    solved_with_learn = 0
    for o in outcomes:
        if o["passed"]:
            ue, uwp, ul = winning_cmd_flags(
                o.get("winning_cmds"),
                winning_snapshot=o.get("winning_snapshot"),
            )
            o["solved_used_eval"] = ue
            o["solved_used_wit_probe"] = uwp
            o["solved_used_learn"] = ul
            if ue:
                solved_with_eval += 1
            if uwp:
                solved_with_wit_probe += 1
            if ul:
                solved_with_learn += 1
        else:
            o["solved_used_eval"] = False
            o["solved_used_wit_probe"] = False
            o["solved_used_learn"] = False

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for o in outcomes:
        by_fam.setdefault(o["family"], []).append(o)
    per_family: dict[str, Any] = {}
    for fam, rows in sorted(by_fam.items()):
        fn = len(rows)
        per_family[fam] = {
            str(B): sum(1 for r in rows if r["passed"] and int(r["steps_to_solve"]) <= B)
            for B in budgets
        }
        per_family[fam]["num_problems"] = fn

    return {
        "num_problems": n,
        "at_budget": at_budget,
        "per_family": per_family,
        "total_kernel_steps": total_steps,
        "avg_kernel_steps": round(total_steps / max(1, n), 2),
        "avg_steps_solved": round(sum(solved_steps) / max(1, len(solved_steps)), 2) if solved_steps else 0.0,
        "total_gen_tokens": total_gen_tokens,
        "total_tracked_axioms": total_tracked_axioms,
        "pure_tracked_axioms": pure_axioms,
        "pure_lean_total": pure_total,
        "pure_lean_passed_0ax": pure_passed_0ax,
        "total_e_term_count": total_e_term_count,
        "e_term_rate": e_term_rate,
        "eval_any_problems": eval_any_problems,
        "eval_any_rate": round(eval_any_problems / max(1, n), 6),
        "total_eval_calls": total_eval_calls,
        "solved_with_eval": solved_with_eval,
        "solved_with_wit_probe": solved_with_wit_probe,
        "learn_any_problems": learn_any_problems,
        "learn_any_rate": round(learn_any_problems / max(1, n), 6),
        "total_learn_calls": total_learn_calls,
        "solved_with_learn": solved_with_learn,
        "total_dup_ban_count": total_dup_ban_count,
        "dup_ban_problems": dup_ban_problems,
        "dup_ban_rate": round(dup_ban_problems / max(1, n), 6),
        "elapsed_s": round(elapsed_s, 2),
        "problems_per_sec": round(n / max(1e-6, elapsed_s), 3),
        "steps_per_sec": round(total_steps / max(1e-6, elapsed_s), 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "problem_outcomes": outcomes,
    }


_summarize_budget_outcomes = summarize_budget_outcomes
_outcomes_at_budget = outcomes_at_budget
