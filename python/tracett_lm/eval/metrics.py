"""Statistical metrics, paired significance tests, and JSON helpers for TraceTT evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact two-sided Wilson score confidence interval (default 95%, z=1.96)."""
    if n <= 0:
        return (0.0, 0.0)
    k_clamped = max(0, min(k, n))
    p = k_clamped / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    lo = 0.0 if k_clamped == 0 else max(0.0, center - half)
    hi = 1.0 if k_clamped == n else min(1.0, center + half)
    return (lo, hi)


def mcnemar_exact(outcomes_a: list[bool], outcomes_b: list[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar's test (binomial on discordant pairs b vs. c).

    `b` (`a_only`): A passed and B failed.
    `c` (`b_only`): A failed and B passed.
    """
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(f"Mismatched outcome lengths: {len(outcomes_a)} vs {len(outcomes_b)}")
    n = len(outcomes_a)
    both_pass = 0
    both_fail = 0
    b = 0  # A pass, B fail
    c = 0  # A fail, B pass
    for a, bb in zip(outcomes_a, outcomes_b):
        if a and bb:
            both_pass += 1
        elif a and not bb:
            b += 1
        elif not a and bb:
            c += 1
        else:
            both_fail += 1
    discordant = b + c
    if discordant == 0:
        p_val = 1.0
    else:
        lo = min(b, c)
        tail_num = sum(math.comb(discordant, i) for i in range(lo + 1))
        p_val = min(1.0, 2.0 * math.ldexp(float(tail_num), -discordant))
    rate_a = (both_pass + b) / float(n) if n > 0 else 0.0
    rate_b = (both_pass + c) / float(n) if n > 0 else 0.0
    return {
        "n": n,
        "a_pass": both_pass + b,
        "b_pass": both_pass + c,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "delta_a_minus_b": rate_a - rate_b,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "b": b,
        "c": c,
        "p_value": p_val,
    }


def attach_wilson_cis(report: dict[str, Any]) -> dict[str, Any]:
    """Attach exact 95% Wilson CIs to top-level and per-family greedy pass@1 metrics."""
    outcomes = report.get("problem_outcomes")
    if outcomes is not None:
        n = len(outcomes)
        k_pass = sum(1 for o in outcomes if o["passed"])
        lo, hi = wilson_ci(k_pass, n)
        report["pass_count"] = k_pass
        report["wilson_95"] = [round(lo, 6), round(hi, 6)]

        by_fam: dict[str, list[dict[str, Any]]] = {}
        for o in outcomes:
            by_fam.setdefault(o["family"], []).append(o)
        for fam, fam_rows in by_fam.items():
            if fam in report.get("per_family", {}):
                fn = len(fam_rows)
                fk = sum(1 for o in fam_rows if o["passed"])
                flo, fhi = wilson_ci(fk, fn)
                report["per_family"][fam]["pass_count"] = fk
                report["per_family"][fam]["wilson_95"] = [round(flo, 6), round(fhi, 6)]
    else:
        n = int(report.get("num_problems", 0))
        k_pass = round(float(report.get("pass@1", 0.0)) * n)
        lo, hi = wilson_ci(k_pass, n)
        report["pass_count"] = k_pass
        report["wilson_95"] = [round(lo, 6), round(hi, 6)]
    return report


_add_wilson_fields = attach_wilson_cis


def compare_outcomes_paired(
    outcomes_a: list[dict[str, Any]],
    outcomes_b: list[dict[str, Any]],
    *,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Run exact two-sided paired McNemar's test overall and per family (asserting exact ID alignment)."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(f"Outcome length mismatch: {len(outcomes_a)} vs {len(outcomes_b)}")
    for oa, ob in zip(outcomes_a, outcomes_b):
        if oa["id"] != ob["id"]:
            raise ValueError(f"Misaligned problem IDs: {oa['id']!r} vs {ob['id']!r}")

    overall = mcnemar_exact(
        [bool(o["passed"]) for o in outcomes_a],
        [bool(o["passed"]) for o in outcomes_b],
    )
    fams = sorted({o["family"] for o in outcomes_a})
    per_family: dict[str, Any] = {}
    for fam in fams:
        fa = [bool(o["passed"]) for o in outcomes_a if o["family"] == fam]
        fb = [bool(o["passed"]) for o in outcomes_b if o["family"] == fam]
        per_family[fam] = mcnemar_exact(fa, fb)
    return {
        "a": label_a,
        "b": label_b,
        "overall": overall,
        "per_family": per_family,
    }


def outcomes_at_budget(outcomes: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """Project search outcomes to binary pass/fail at a specific kernel-step budget `B`."""
    return [
        {
            "id": o["id"],
            "family": o["family"],
            "passed": bool(o["passed"] and o.get("steps_to_solve") is not None and int(o["steps_to_solve"]) <= budget),
        }
        for o in outcomes
    ]


_outcomes_at_budget = outcomes_at_budget


def compact_outcomes(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip outcomes down to `(id, family, passed)` for paired McNemar comparisons."""
    return [{"id": o["id"], "family": o["family"], "passed": bool(o["passed"])} for o in outcomes]


def compare_search_reports(
    rep_a: dict[str, Any],
    rep_b: dict[str, Any],
    budgets: tuple[int, ...] | list[int],
    *,
    strict_zero_axioms: bool = False,
) -> dict[str, Any]:
    """Compare two `SearchReport` dicts (`rep_a` treatment vs. `rep_b` baseline) across `budgets`.

    Returns per-budget Wilson 95% CIs, exact two-sided paired McNemar stats (`+b/-c, p`),
    and overall `dup_ban`, `e_term_rate`, wall-clock, throughput, and peak VRAM deltas.
    """
    outs_a = rep_a.get("problem_outcomes") or []
    outs_b = rep_b.get("problem_outcomes") or []
    ids = [o["id"] for o in outs_a]
    n = len(ids)

    def _flags(outcomes: list[dict[str, Any]], budget: int) -> dict[str, bool]:
        flags: dict[str, bool] = {}
        for o in outcomes:
            ok = bool(o["passed"]) and (o.get("steps_to_solve") is not None) and int(o["steps_to_solve"]) <= budget
            if ok and strict_zero_axioms:
                ax = int(o.get("tracked_axiom_count", o.get("pure_tracked_axioms", 0)))
                if ax > 0:
                    ok = False
            flags[o["id"]] = ok
        return flags

    by_b: dict[str, Any] = {}
    for B in budgets:
        fa = _flags(outs_a, int(B))
        fb = _flags(outs_b, int(B))
        va = [fa[i] for i in ids]
        vb = [fb[i] for i in ids]
        mc = mcnemar_exact(va, vb)
        ka, kb = sum(va), sum(vb)
        by_b[str(B)] = {
            "budget": int(B),
            "n": n,
            "a_solved": ka,
            "a_rate": round(ka / max(1, n), 4),
            "a_wilson_95": [round(x, 4) for x in wilson_ci(ka, n)],
            "b_solved": kb,
            "b_rate": round(kb / max(1, n), 4),
            "b_wilson_95": [round(x, 4) for x in wilson_ci(kb, n)],
            "delta_pp": round((ka - kb) / max(1, n) * 100.0, 2),
            "mcnemar_b_gained": mc["b"],
            "mcnemar_c_lost": mc["c"],
            "mcnemar_p": mc["p_value"],
        }

    return {
        "at_budget": by_b,
        "a_dup_ban": int(rep_a.get("total_dup_ban_count", 0)),
        "b_dup_ban": int(rep_b.get("total_dup_ban_count", 0)),
        "a_e_term_rate": float(rep_a.get("e_term_rate", 0.0)),
        "b_e_term_rate": float(rep_b.get("e_term_rate", 0.0)),
        "a_elapsed_s": float(rep_a.get("elapsed_s", 0.0)),
        "b_elapsed_s": float(rep_b.get("elapsed_s", 0.0)),
        "a_steps_per_sec": float(rep_a.get("steps_per_sec", 0.0)),
        "b_steps_per_sec": float(rep_b.get("steps_per_sec", 0.0)),
        "a_peak_vram_gb": float(rep_a.get("peak_vram_gb", 0.0)),
        "b_peak_vram_gb": float(rep_b.get("peak_vram_gb", 0.0)),
    }


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}
