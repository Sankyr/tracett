"""Track-A frozen OOD compositional problem templates and JSONL generator."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Sequence

from tracett_lm.data.segmenter import extract_sft_segments
from tracett_lm.data.track_a.families import (
    BV_WIDTHS,
    ProblemSpec,
    _make_goal,
    _mutate_const,
    _mutate_shift,
    _rand_const,
    _rand_shift,
    _sample_bv_input,
    _split_counts,
    build_gold_solver_cmds,
    bv_mask,
    c_const_bv,
    fmt_bv,
    fmt_bv_type,
)

OOD_TEMPLATES: tuple[str, ...] = (
    "ood_triple_const_fold",
    "ood_shift_add_const_fold",
    "ood_div_pow2_add_sub_fold",
    "ood_masked_xor_shift_fold",
    "ood_relu_plus_fold",
    "ood_bithack_mask_compose",
)


def sample_ood_problem(rng: random.Random, kind: str | None = None) -> ProblemSpec:
    """Sample a harder composed Track-A circuit NOT present in the 28 SFT templates."""
    w = rng.choice(BV_WIDTHS)
    bt = fmt_bv_type(w)
    mask = bv_mask(w)
    sample_in = _sample_bv_input(rng, w)
    if kind is None:
        kind = rng.choice(OOD_TEMPLATES)

    if kind == "ood_triple_const_fold":
        c1, c2, c3 = _rand_const(rng, w), _rand_const(rng, w), _rand_const(rng, w)
        while ((c1 - c2 + c3) & mask) == 0:
            c3 = _rand_const(rng, w)
        folded = (c1 - c2 + c3) & mask
        spec = f"(add (sub (add ^0 {fmt_bv(w, c1)}) {fmt_bv(w, c2)}) {fmt_bv(w, c3)})"
        gold = f"(c_op add (c_var N0) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (add (sub {fmt_bv(w, c1)} {fmt_bv(w, c2)}) {fmt_bv(w, c3)})"]
        bound = 2
    elif kind == "ood_shift_add_const_fold":
        k = _rand_shift(rng, w, 1, w - 1)
        c1, c2 = _rand_const(rng, w), _rand_const(rng, w)
        while ((c2 - c1) & mask) == 0:
            c2 = _rand_const(rng, w)
        folded = (c2 - c1) & mask
        spec = f"(add (sub (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op add (c_op shl (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c2)} {fmt_bv(w, c1)})"]
        bound = 3
    elif kind == "ood_div_pow2_add_sub_fold":
        k = _rand_shift(rng, w, 1, w - 1)
        c1, c2 = _rand_const(rng, w), _rand_const(rng, w)
        while ((c1 - c2) & mask) == 0:
            c2 = _rand_const(rng, w)
        folded = (c1 - c2) & mask
        spec = f"(sub (add (div ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op add (c_op lshr (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        bound = 3
    elif kind == "ood_masked_xor_shift_fold":
        k = _rand_shift(rng, w, 1, w - 1)
        c1, c2 = _rand_const(rng, w), _rand_const(rng, w)
        while (c1 ^ c2) == 0:
            c2 = _rand_const(rng, w)
        folded = c1 ^ c2
        spec = f"(bxor (bxor (lshr ^0 {fmt_bv(w, k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op bxor (c_op lshr (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (bxor {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        bound = 3
    elif kind == "ood_relu_plus_fold":
        c1, c2 = _rand_const(rng, w), _rand_const(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_const(rng, w)
        folded = (c1 + c2) & mask
        spec = f"(add (add (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} ^0) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = (
            f"(c_op add (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}))) "
            f"{c_const_bv(w, folded)})"
        )
        fold_eval_cmds = [f"EVAL (add {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        bound = 5
    else:  # ood_bithack_mask_compose
        k = _rand_shift(rng, w, 1, w - 1)
        m1, m2 = _rand_const(rng, w), _rand_const(rng, w)
        while (m1 & m2) == 0 or (m1 & m2) == (m1 | m2):
            m1, m2 = _rand_const(rng, w), _rand_const(rng, w)
        mf = m1 & m2
        spec = f"(band (band (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, m1)}) {fmt_bv(w, m2)})"
        gold = f"(c_op band (c_op shl (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, mf)})"
        fold_eval_cmds = [f"EVAL (band {fmt_bv(w, m1)} {fmt_bv(w, m2)})"]
        bound = 3

    learn_cmd = f"LEARN L0 : (-> {bt} {bt}) := (lam {bt} {spec})"
    goal_cmd = _make_goal(bt, bt, bound)
    return ProblemSpec(
        family=kind,
        template=kind,
        in_type=bt,
        out_type=bt,
        learn_cmd=learn_cmd,
        goal_cmd=goal_cmd,
        gold_code=gold,
        mistake_codes=[],
        eval_sample_input=sample_in,
        fold_eval_cmds=fold_eval_cmds,
    )


def _load_exclude_keys(paths: Sequence[str | Path] | None) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    if not paths:
        return keys
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sc = row.get("setup_cmds", [])
                if len(sc) >= 2:
                    keys.add((sc[0], sc[1]))
    return keys


def generate_ood_eval_problems(
    out_path: str | Path,
    n_problems: int,
    *,
    seed: int = 1042,
    exclude_keys: set[tuple[str, str]] | None = None,
) -> dict:
    """Write a verified OOD composed-circuit eval JSONL disjoint from `exclude_keys`."""
    rng = random.Random(seed)
    seen = set(exclude_keys or ())
    per_kind = _split_counts(n_problems, len(OOD_TEMPLATES))
    specs: list[ProblemSpec] = []
    for kind, count in zip(OOD_TEMPLATES, per_kind):
        got = 0
        attempts = 0
        while got < count:
            attempts += 1
            if attempts > max(1000, count * 50):
                raise RuntimeError(f"Could only sample {got}/{count} unique OOD problems for {kind}")
            spec = sample_ood_problem(rng, kind)
            if spec.problem_key in seen:
                continue
            seen.add(spec.problem_key)
            specs.append(spec)
            got += 1
    rng.shuffle(specs)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {k: 0 for k in OOD_TEMPLATES}
    with out_p.open("w", encoding="utf-8") as fh:
        for idx, spec in enumerate(specs):
            gold_cmds = list(spec.fold_eval_cmds) + build_gold_solver_cmds(spec, rng)
            extract_sft_segments(spec.setup_cmds + gold_cmds, rolled_back_weight=0.0)
            row = {
                "id": f"ood_{idx:04d}",
                "family": spec.family,
                "setup_cmds": spec.setup_cmds,
                "gold_cmds": gold_cmds,
            }
            fh.write(json.dumps(row) + "\n")
            counts[spec.family] += 1
    return {"num_problems": len(specs), "family_counts": counts, "path": str(out_p)}


