"""Procedural Track-B Dependent-Type Theorem Proving Generator & SFT Shard Builder (Milestone 5).

Generates canonical TraceTT v11 Track-B problems and kernel-verified Lean 4 `MetaM`
search/rollback traces across 4 problem families:
  1. `prop_logic`: Intuitionistic & classical `Prop` tautologies (`And`/`Or`/`Not`/`->`/`dne`),
     generalizing Spec Example 6.2.
  2. `nat_induction`: `Nat` structural induction, custom `L0` wrappers, `UNFOLD`/`RW`
     (both Example 6.6 rollback and Example 6.7 hypothesis unfolding), wrong-variable
     `IND` rollback, `Nat.succ` injectivity, and `noConfusion` discrimination.
  3. `list_induction`: `List T` (`Nat`/`Bool`/`Int`) `concat`/`len` structural induction,
     conditional induction + `Eq` `noConfusion` discrimination (Example 6.9), `cons`
     injectivity, and wrong-variable `IND` rollback.
  4. `reach_invariants`: `Int` state-machine `StepRel`/`Reach`/`Inv` proofs with `decide` +
     hybrid Rust Z3 `O_SMT` (Example 6.3), including live `FAIL E_TEST WIT [...]` →
     `BACK ?2` → invariant strengthening recovery traces!

Also generates a strictly disjoint 6-template OOD compositional benchmark (`ood_eval_problems.jsonl`)
and supports `three_zone`, `three_zone_no_wit`, `flat_cot`, and `wit_policy` (`all`, `latest_1`, `none`).

CLI entrypoint:
  python -m tracett_lm.datagen_track_b --out-dir data/track_b_v1 --n-train 12000 --n-val 600 --n-eval 500 --n-ood-eval 180
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Sequence

import torch
import tracett_core

from tracett_lm.data.segmenter import (
    TRACE_FORMATS,
    extract_sft_segments,
)
from tracett_lm.data.track_a import _split_counts
from tracett_lm.session import make_session, replay_session
from tracett_lm.tokens import fmt_nat_tok as fmt_nat

TRACK_B_FAMILIES: tuple[str, ...] = (
    "prop_logic",
    "nat_induction",
    "list_induction",
    "reach_invariants",
)

TRACK_B_V2_FAMILIES: tuple[str, ...] = TRACK_B_FAMILIES + (
    "nat_comm_via_lemma",
    "list_map_fold_rev",
)

TRACK_B_V3_FAMILIES: tuple[str, ...] = TRACK_B_V2_FAMILIES + (
    "int_algebra_smt",
)

TRACK_B_OOD_TEMPLATES: tuple[str, ...] = (
    "ood_double_unfold_nat",
    "ood_nat_nested_add_zero",
    "ood_list_len_concat_assoc",
    "ood_list_triple_concat_nil",
    "ood_prop_four_var_cases",
    "ood_reach_three_branch_inv",
)


def fmt_int(z: int) -> str:
    """Format a signed Python int as canonical TraceTT v11 `(int ...)`."""
    if z >= 0:
        return f"(int {fmt_nat(z)})"
    return f"(int <-{(-z):X}>)"


def _fmt_elem_lit(elem_ty: str, rng: random.Random) -> str:
    if elem_ty == "Nat":
        return fmt_nat(rng.randint(0, 255))
    if elem_ty == "Int":
        return fmt_int(rng.randint(-127, 127))
    return "true" if rng.random() < 0.5 else "false"


def _fmt_list_lit(elem_ty: str, elems: Sequence[str]) -> str:
    cur = f"(nil {elem_ty})"
    for x in reversed(elems):
        cur = f"(cons {x} {cur})"
    return cur


@dataclass
class TrackBProblemSpec:
    family: str
    template: str
    setup_cmds: list[str]
    gold_cmds: list[str]
    mistake_traces: list[list[str]] = field(default_factory=list)

    @property
    def problem_key(self) -> tuple[str, ...]:
        return tuple(self.setup_cmds)


# ============================================================================
# Helpers for De Bruijn Shifting inside Surface Strings
# ============================================================================

def _fmt_hole(h: int) -> str:
    return f"?{h}" if h < 16 else f"?+{fmt_nat(h)}"


def _fmt_ctx(c: int) -> str:
    return f"${c}" if c < 16 else f"$+{fmt_nat(c)}"


def _wrap_pi_props(n_props: int, body: str) -> str:
    cur = body
    for _ in range(n_props):
        cur = f"(pi Prop {cur})"
    return cur


def _wrap_arrows(premises: Sequence[str], concl: str) -> str:
    cur = concl
    for p in reversed(premises):
        cur = f"(-> {p} {cur})"
    return cur


# ============================================================================
# Family 1: `prop_logic` (Generalizing Spec Example 6.2)
# ============================================================================

def _gen_prop_logic(rng: random.Random) -> TrackBProblemSpec:
    kind = rng.choice([
        "or_comm_padded",
        "or_3way_comm",
        "and_or_distrib_l",
        "and_or_distrib_r",
        "or_cases_elim",
        "or_imp_map",
        "imp_chain_and",
        "contrapositive_chain",
        "or_not_elim",
        "dne_contrapositive",
        "prop_4var_cases",
        "and_elim_proj_clean",
    ])

    # Optionally build a compound Prop atom from extra quantified vars to guarantee huge uniqueness
    n_extra = rng.randint(1, 3)

    def _var(idx: int, total: int) -> str:
        # idx is 0-based outer-to-inner ($idx); convert to ^k inside `total` pi Prop binders
        return f"^{total - 1 - idx}"

    if kind == "or_comm_padded":
        # ∀ P0..P(m-1), [dummy premises] -> (Or A B) -> (Or B A)
        n_vars = rng.randint(2, 5)
        picks = rng.sample(range(n_vars), 2)
        p_idx, q_idx = picks[0], picks[1]
        a_expr = _var(p_idx, n_vars)
        b_expr = _var(q_idx, n_vars)
        if rng.random() < 0.45 and n_vars >= 3:
            r_idx = next(i for i in range(n_vars) if i not in (p_idx, q_idx))
            c_expr = _var(r_idx, n_vars)
            if rng.random() < 0.5:
                a_expr = f"(And {a_expr} {c_expr})"
            else:
                b_expr = f"(Not {b_expr})"
        # 0..2 extra distractor premises
        n_dum = rng.randint(0, 2)
        dum_prems = [_var(rng.randrange(n_vars), n_vars) for _ in range(n_dum)]
        or_pos = rng.randint(0, n_dum)
        prems = dum_prems[:or_pos] + [f"(Or {a_expr} {b_expr})"] + dum_prems[or_pos:]
        goal_body = _wrap_arrows(prems, f"(Or {b_expr} {a_expr})")
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, goal_body)}"

        n_intros = n_vars + len(prems)
        or_ctx = n_vars + or_pos
        h_after_intro = n_intros
        gold = ["INTRO"] * n_intros + [
            f"IND ${or_ctx}",
            f"TRY ?{h_after_intro + 1} := (inr ${n_intros})",
            f"TRY ?{h_after_intro + 2} := (inl ${n_intros})",
            "QED",
        ]
        # Realistic mistake: try wrong injection `inl` on left branch -> FAIL E_UNIF -> BACK -> fix
        mistake = ["INTRO"] * n_intros + [
            f"IND ${or_ctx}",
            f"TRY ?{h_after_intro + 1} := (inl ${n_intros})",
            f"BACK ?{h_after_intro}",
            f"IND ${or_ctx}",
            f"TRY ?{h_after_intro + 1} := (inr ${n_intros})",
            f"TRY ?{h_after_intro + 2} := (inl ${n_intros})",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [mistake])

    if kind == "or_3way_comm":
        # ∀ P0..P(m-1), [dummy] -> (Or (Or A B) C) -> (Or C (Or B A))
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = _var(a_i, n_vars), _var(b_i, n_vars), _var(c_i, n_vars)
        n_dum = rng.randint(0, 1)
        prems = ([_var(rng.randrange(n_vars), n_vars)] if n_dum else []) + [f"(Or (Or {a} {b}) {c})"]
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, f'(Or {c} (Or {b} {a}))'))}"
        n_intros = n_vars + len(prems)
        or_ctx = n_intros - 1
        h0 = n_intros
        # IND $or_ctx -> ?(h0+1) [$n: Or A B], ?(h0+2) [$n: C]
        # IND $n -> ?(h0+3) [$(n+1): A], ?(h0+4) [$(n+1): B]
        gold = ["INTRO"] * n_intros + [
            f"IND ${or_ctx}",
            f"IND ${n_intros}",
            f"TRY ?{h0 + 3} := (inr (inr ${n_intros + 1}))",
            f"TRY ?{h0 + 4} := (inr (inl ${n_intros + 1}))",
            f"TRY ?{h0 + 2} := (inl ${n_intros})",
            "QED",
        ]
        mistake = ["INTRO"] * n_intros + [
            f"IND ${or_ctx}",
            f"IND ${n_intros}",
            f"TRY ?{h0 + 3} := (inl ${n_intros + 1})",
            f"BACK ?{h0 + 1}",
            f"IND ${n_intros}",
            f"TRY ?{h0 + 3} := (inr (inr ${n_intros + 1}))",
            f"TRY ?{h0 + 4} := (inr (inl ${n_intros + 1}))",
            f"TRY ?{h0 + 2} := (inl ${n_intros})",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [mistake])

    if kind == "and_or_distrib_l":
        # ∀ P0..P(m-1), [dummy] -> (And A (Or B C)) -> (Or (And A B) (And A C))
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = _var(a_i, n_vars), _var(b_i, n_vars), _var(c_i, n_vars)
        n_dum = rng.randint(0, 1)
        prems = ([_var(rng.randrange(n_vars), n_vars)] if n_dum else []) + [f"(And {a} (Or {b} {c}))"]
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, f'(Or (And {a} {b}) (And {a} {c}))'))}"
        n_intros = n_vars + len(prems)
        and_ctx = n_intros - 1
        h0 = n_intros
        # IND $and_ctx -> ?(h0+1) [$n: A, $(n+1): Or B C]
        # IND $(n+1) -> ?(h0+2) [$(n+2): B], ?(h0+3) [$(n+2): C]
        gold = ["INTRO"] * n_intros + [
            f"IND ${and_ctx}",
            f"IND ${n_intros + 1}",
            f"TRY ?{h0 + 2} := (inl (pair ${n_intros} ${n_intros + 2}))",
            f"TRY ?{h0 + 3} := (inr (pair ${n_intros} ${n_intros + 2}))",
            "QED",
        ]
        mistake = ["INTRO"] * n_intros + [
            f"IND ${and_ctx}",
            f"IND ${n_intros + 1}",
            f"TRY ?{h0 + 2} := (inr (pair ${n_intros} ${n_intros + 2}))",
            f"BACK ?{h0 + 1}",
            f"IND ${n_intros + 1}",
            f"TRY ?{h0 + 2} := (inl (pair ${n_intros} ${n_intros + 2}))",
            f"TRY ?{h0 + 3} := (inr (pair ${n_intros} ${n_intros + 2}))",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [mistake])

    if kind == "and_or_distrib_r":
        # ∀ P0..P(m-1), (Or (And A B) (And A C)) -> (And A (Or B C))
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = _var(a_i, n_vars), _var(b_i, n_vars), _var(c_i, n_vars)
        n_dum = rng.randint(0, 1)
        prems = ([_var(rng.randrange(n_vars), n_vars)] if n_dum else []) + [f"(Or (And {a} {b}) (And {a} {c}))"]
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, f'(And {a} (Or {b} {c}))'))}"
        n_intros = n_vars + len(prems)
        or_ctx = n_intros - 1
        h0 = n_intros
        # IND $or_ctx -> ?(h0+1) [$n: And A B], ?(h0+2) [$n: And A C]
        # On ?(h0+1): IND $n -> ?(h0+3) [$(n+1): A, $(n+2): B] -> TRY ?(h0+3) := (pair $(n+1) (inl $(n+2)))
        # On ?(h0+2): IND $n -> ?(h0+4) [$(n+1): A, $(n+2): C] -> TRY ?(h0+4) := (pair $(n+1) (inr $(n+2)))
        gold = ["INTRO"] * n_intros + [
            f"IND ${or_ctx}",
            f"IND ${n_intros}",
            f"TRY ?{h0 + 3} := (pair ${n_intros + 1} (inl ${n_intros + 2}))",
            f"IND ${n_intros}",
            f"TRY ?{h0 + 4} := (pair ${n_intros + 1} (inr ${n_intros + 2}))",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])

    if kind == "or_cases_elim":
        # ∀ P0..P(m-1), permuted[(-> A C), (-> B C), (Or A B)] -> C
        n_vars = rng.randint(3, 5)
        a_i, b_i, c_i = rng.sample(range(n_vars), 3)
        a, b, c = _var(a_i, n_vars), _var(b_i, n_vars), _var(c_i, n_vars)
        tagged = [("fa", f"(-> {a} {c})"), ("fb", f"(-> {b} {c})"), ("or", f"(Or {a} {b})")]
        if rng.random() < 0.45:
            tagged.append(("dum", _var(rng.randrange(n_vars), n_vars)))
        rng.shuffle(tagged)
        pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([p for _, p in tagged], c))}"
        n_intros = n_vars + len(tagged)
        h0 = n_intros
        gold = ["INTRO"] * n_intros + [
            f"IND ${pos['or']}",
            f"TRY ?{h0 + 1} := (${pos['fa']} ${n_intros})",
            f"TRY ?{h0 + 2} := (${pos['fb']} ${n_intros})",
            "QED",
        ]
        mistake = ["INTRO"] * n_intros + [
            f"IND ${pos['or']}",
            f"TRY ?{h0 + 1} := (${pos['fb']} ${n_intros})",
            f"BACK ?{h0}",
            f"IND ${pos['or']}",
            f"TRY ?{h0 + 1} := (${pos['fa']} ${n_intros})",
            f"TRY ?{h0 + 2} := (${pos['fb']} ${n_intros})",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [mistake])

    if kind == "or_imp_map":
        # ∀ P0..P(m-1), permuted[(-> A B), (-> B C), (Or A D)] -> (Or C D)
        n_vars = rng.randint(4, 5)
        a_i, b_i, c_i, d_i = rng.sample(range(n_vars), 4)
        a, b, c, d = _var(a_i, n_vars), _var(b_i, n_vars), _var(c_i, n_vars), _var(d_i, n_vars)
        tagged = [("ab", f"(-> {a} {b})"), ("bc", f"(-> {b} {c})"), ("or", f"(Or {a} {d})")]
        rng.shuffle(tagged)
        pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([p for _, p in tagged], f'(Or {c} {d})'))}"
        n_intros = n_vars + 3
        h0 = n_intros
        gold = ["INTRO"] * n_intros + [
            f"IND ${pos['or']}",
            f"TRY ?{h0 + 1} := (inl (${pos['bc']} (${pos['ab']} ${n_intros})))",
            f"TRY ?{h0 + 2} := (inr ${n_intros})",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])

    if kind == "imp_chain_and":
        # ∀ P0..P(m-1), permuted[(-> A B), (-> B C), (And A D)] -> (And C D)
        n_vars = rng.randint(4, 5)
        a_i, b_i, c_i, d_i = rng.sample(range(n_vars), 4)
        a, b, c, d = _var(a_i, n_vars), _var(b_i, n_vars), _var(c_i, n_vars), _var(d_i, n_vars)
        tagged = [("ab", f"(-> {a} {b})"), ("bc", f"(-> {b} {c})"), ("and", f"(And {a} {d})")]
        rng.shuffle(tagged)
        pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([p for _, p in tagged], f'(And {c} {d})'))}"
        n_intros = n_vars + 3
        h0 = n_intros
        gold = ["INTRO"] * n_intros + [
            f"IND ${pos['and']}",
            f"TRY ?{h0 + 1} := (pair (${pos['bc']} (${pos['ab']} ${n_intros})) ${n_intros + 1})",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])

    if kind == "contrapositive_chain":
        # ∀ P0..P(m-1), permuted[(-> A B), (Not B)] -> (Not A)
        n_vars = rng.randint(2, 5)
        a_i, b_i = rng.sample(range(n_vars), 2)
        a, b = _var(a_i, n_vars), _var(b_i, n_vars)
        tagged = [("ab", f"(-> {a} {b})"), ("nb", f"(Not {b})")]
        if n_vars >= 3 and rng.random() < 0.5:
            c_i = next(i for i in range(n_vars) if i not in (a_i, b_i))
            tagged.append(("dum", _var(c_i, n_vars)))
        rng.shuffle(tagged)
        pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([p for _, p in tagged], f'(Not {a})'))}"
        # INTRO on Not A unfolds to A -> Bot, introducing $n_intros : A
        n_intros = n_vars + len(tagged) + 1
        a_ctx = n_intros - 1
        gold = ["INTRO"] * n_intros + [
            f"TRY ?{n_intros} := (${pos['nb']} (${pos['ab']} ${a_ctx}))",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])

    if kind == "or_not_elim":
        # ∀ P0..P(m-1), permuted[(Or A B), (Not A)] -> B
        n_vars = rng.randint(2, 5)
        a_i, b_i = rng.sample(range(n_vars), 2)
        a, b = _var(a_i, n_vars), _var(b_i, n_vars)
        tagged = [("or", f"(Or {a} {b})"), ("na", f"(Not {a})")]
        if n_vars >= 3 and rng.random() < 0.5:
            c_i = next(i for i in range(n_vars) if i not in (a_i, b_i))
            tagged.append(("dum", _var(c_i, n_vars)))
        rng.shuffle(tagged)
        pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([p for _, p in tagged], b))}"
        n_intros = n_vars + len(tagged)
        h0 = n_intros
        gold = ["INTRO"] * n_intros + [
            f"IND ${pos['or']}",
            f"TRY ?{h0 + 1} := (absurd _ (${pos['na']} ${n_intros}))",
            f"TRY ?{h0 + 2} := ${n_intros}",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])

    if kind == "prop_4var_cases":
        # 4-variable Prop case splits (distinct from frozen `ood_prop_four_var_cases`)
        if rng.random() < 0.50:
            # ∀ P0..P3, permuted[(-> A D), (-> B D), (-> C D), (Or (Or A B) C)] -> D
            n_vars = 4
            a_i, b_i, c_i, d_i = rng.sample(range(n_vars), 4)
            a, b, c, d = (_var(i, n_vars) for i in (a_i, b_i, c_i, d_i))
            tagged = [
                ("fa", f"(-> {a} {d})"),
                ("fb", f"(-> {b} {d})"),
                ("fc", f"(-> {c} {d})"),
                ("or3", f"(Or (Or {a} {b}) {c})"),
            ]
            rng.shuffle(tagged)
            pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
            goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([p for _, p in tagged], d))}"
            n_intros = n_vars + 4
            h0 = n_intros
            # IND $or3 -> ?(h0+1) [$n: Or A B], ?(h0+2) [$n: C]
            # IND $n on ?(h0+1) -> ?(h0+3) [$(n+1): A], ?(h0+4) [$(n+1): B]
            gold = ["INTRO"] * n_intros + [
                f"IND {_fmt_ctx(pos['or3'])}",
                f"IND {_fmt_ctx(n_intros)}",
                f"TRY {_fmt_hole(h0 + 3)} := ({_fmt_ctx(pos['fa'])} {_fmt_ctx(n_intros + 1)})",
                f"TRY {_fmt_hole(h0 + 4)} := ({_fmt_ctx(pos['fb'])} {_fmt_ctx(n_intros + 1)})",
                f"TRY {_fmt_hole(h0 + 2)} := ({_fmt_ctx(pos['fc'])} {_fmt_ctx(n_intros)})",
                "QED",
            ]
            return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])
        else:
            # ∀ P0..P(m-1), (And (Or A B) (Or C D)) -> (Or (And A C) (Or (And A D) (Or (And B C) (And B D))))
            n_vars = rng.randint(4, 5)
            a_i, b_i, c_i, d_i = rng.sample(range(n_vars), 4)
            a, b, c, d = (_var(i, n_vars) for i in (a_i, b_i, c_i, d_i))
            prems = [f"(And (Or {a} {b}) (Or {c} {d}))"]
            concl = f"(Or (And {a} {c}) (Or (And {a} {d}) (Or (And {b} {c}) (And {b} {d}))))"
            goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, concl))}"
            n_intros = n_vars + 1
            h0 = n_intros
            # IND $(n-1) -> ?(h0+1) [$n: Or A B, $(n+1): Or C D]
            # IND $n -> ?(h0+2) [$(n+2): A], ?(h0+3) [$(n+2): B]
            # On ?(h0+2): IND $(n+1) -> ?(h0+4) [$(n+3): C], ?(h0+5) [$(n+3): D]
            # On ?(h0+3): IND $(n+1) -> ?(h0+6) [$(n+3): C], ?(h0+7) [$(n+3): D]
            gold = ["INTRO"] * n_intros + [
                f"IND {_fmt_ctx(n_intros - 1)}",
                f"IND {_fmt_ctx(n_intros)}",
                f"IND {_fmt_ctx(n_intros + 1)}",
                f"TRY {_fmt_hole(h0 + 4)} := (inl (pair {_fmt_ctx(n_intros + 2)} {_fmt_ctx(n_intros + 3)}))",
                f"TRY {_fmt_hole(h0 + 5)} := (inr (inl (pair {_fmt_ctx(n_intros + 2)} {_fmt_ctx(n_intros + 3)})))",
                f"IND {_fmt_ctx(n_intros + 1)}",
                f"TRY {_fmt_hole(h0 + 6)} := (inr (inr (inl (pair {_fmt_ctx(n_intros + 2)} {_fmt_ctx(n_intros + 3)}))))",
                f"TRY {_fmt_hole(h0 + 7)} := (inr (inr (inr (pair {_fmt_ctx(n_intros + 2)} {_fmt_ctx(n_intros + 3)}))))",
                "QED",
            ]
            return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])

    if kind == "and_elim_proj_clean":
        # Safe `And` / `Iff` elimination via `IND` using introduced binders directly (no invalid `fst`/`snd` after `IND`!)
        sub = rng.choice(["and3_rev", "and_comm_pad", "iff_mp_ind", "iff_mpr_ind"])
        if sub == "and3_rev":
            n_vars = rng.randint(3, 5)
            a_i, b_i, c_i = rng.sample(range(n_vars), 3)
            a, b, c = _var(a_i, n_vars), _var(b_i, n_vars), _var(c_i, n_vars)
            n_dum = rng.randint(0, 1)
            prems = ([_var(rng.randrange(n_vars), n_vars)] if n_dum else []) + [f"(And (And {a} {b}) {c})"]
            goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, f'(And {c} (And {b} {a}))'))}"
            n_intros = n_vars + len(prems)
            h0 = n_intros
            # IND $(n-1) -> ?(h0+1) [$n: And A B, $(n+1): C]
            # IND $n -> ?(h0+2) [$(n+2): A, $(n+3): B]
            gold = ["INTRO"] * n_intros + [
                f"IND ${n_intros - 1}",
                f"IND ${n_intros}",
                f"TRY ?{h0 + 2} := (pair ${n_intros + 1} (pair ${n_intros + 3} ${n_intros + 2}))",
                "QED",
            ]
            return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])
        if sub == "and_comm_pad":
            n_vars = rng.randint(2, 5)
            a_i, b_i = rng.sample(range(n_vars), 2)
            a, b = _var(a_i, n_vars), _var(b_i, n_vars)
            n_dum = rng.randint(0, 2)
            dum = [_var(rng.randrange(n_vars), n_vars) for _ in range(n_dum)]
            pos_and = rng.randint(0, n_dum)
            prems = dum[:pos_and] + [f"(And {a} {b})"] + dum[pos_and:]
            goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, f'(And {b} {a})'))}"
            n_intros = n_vars + len(prems)
            and_ctx = n_vars + pos_and
            h0 = n_intros
            gold = ["INTRO"] * n_intros + [
                f"IND ${and_ctx}",
                f"TRY ?{h0 + 1} := (pair ${n_intros + 1} ${n_intros})",
                "QED",
            ]
            return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])
        # iff_mp_ind / iff_mpr_ind: `(Iff A B) -> A -> B` or `(Iff A B) -> B -> A` solved via `IND $iff_ctx`
        n_vars = rng.randint(2, 5)
        a_i, b_i = rng.sample(range(n_vars), 2)
        a, b = _var(a_i, n_vars), _var(b_i, n_vars)
        n_dum = rng.randint(0, 1)
        dum = [_var(rng.randrange(n_vars), n_vars) for _ in range(n_dum)]
        if sub == "iff_mp_ind":
            prems = dum + [f"(Iff {a} {b})", a]
            concl = b
            fn_offset = 0
        else:
            prems = dum + [f"(Iff {a} {b})", b]
            concl = a
            fn_offset = 1
        goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, concl))}"
        n_intros = n_vars + len(prems)
        iff_ctx = n_intros - 2
        arg_ctx = n_intros - 1
        h0 = n_intros
        gold = ["INTRO"] * n_intros + [
            f"IND ${iff_ctx}",
            f"TRY ?{h0 + 1} := (${n_intros + fn_offset} ${arg_ctx})",
            "QED",
        ]
        return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])

    # dne_contrapositive: ∀ P0..P(m-1), permuted[(-> (Not B) (Not A)), A] -> B (classical `dne`!)
    n_vars = rng.randint(2, 5)
    a_i, b_i = rng.sample(range(n_vars), 2)
    a, b = _var(a_i, n_vars), _var(b_i, n_vars)
    tagged = [("cp", f"(-> (Not {b}) (Not {a}))"), ("ha", a)]
    if n_vars >= 3 and rng.random() < 0.5:
        c_i = next(i for i in range(n_vars) if i not in (a_i, b_i))
        tagged.append(("dum", _var(c_i, n_vars)))
    rng.shuffle(tagged)
    pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
    goal_cmd = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([p for _, p in tagged], b))}"
    n_intros = n_vars + len(tagged)
    gold = ["INTRO"] * n_intros + [
        f"TRY ?{n_intros} := (dne (lam (Not ${b_i}) (${pos['cp']} ^0 ${pos['ha']})))",
        "QED",
    ]
    return TrackBProblemSpec("prop_logic", kind, [goal_cmd], gold, [])


# ============================================================================
# Family 2: `nat_induction` (Generalizing Spec Examples 6.6 & 6.7)
# ============================================================================

def _wrap_succ(expr: str, d: int) -> str:
    cur = expr
    for _ in range(d):
        cur = f"(succ {cur})"
    return cur


def _gen_nat_induction(rng: random.Random) -> TrackBProblemSpec:
    kind = rng.choice([
        "wrapped_add_zero",
        "wrapped_mul_one",
        "wrapped_mul_zero",
        "add_zero_ctx",
        "add_assoc_2var_const",
        "add_assoc_3var",
        "succ_injectivity",
        "nat_discrim_add",
        "not_eq_nat_discrim",
        "add_succ_right_direct",
    ])

    if kind == "wrapped_add_zero":
        # Generalizes Examples 6.6 & 6.7:
        # LEARN L0 : (-> Nat Nat) := (lam Nat (add (add ^0 N0) k))
        k = rng.randint(0, 255)
        ks = fmt_nat(k)
        mode = rng.choice(["plain", "prefix_add", "suffix_succ", "two_const"])
        if mode == "plain" and k == 0:
            l0 = "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))"
            goal = "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))"
            use_hyp_unfold = rng.random() < 0.35
            if use_hyp_unfold:
                gold = [
                    "INTRO", "IND $0", "TRY ?2 := refl",
                    "UNFOLD L0", "UNFOLD L0 $2", "RW $3", "TRY ?6 := refl", "QED",
                ]
            else:
                gold = [
                    "INTRO", "UNFOLD L0", "IND $0", "TRY ?3 := refl",
                    "RW $2", "TRY ?5 := refl", "QED",
                ]
            mistake = [
                "INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1",
                "UNFOLD L0", "IND $0", "TRY ?3 := refl", "RW $2", "TRY ?5 := refl", "QED",
            ]
            return TrackBProblemSpec("nat_induction", kind, [l0, goal], gold, [mistake])

        if mode == "prefix_add":
            l0 = "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))"
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add (L0 ^0) {ks}) (add ^0 {ks})))"
            gold = [
                "INTRO", "UNFOLD L0", "IND $0", "TRY ?3 := refl",
                "RW $2", "TRY ?5 := refl", "QED",
            ]
            mistake = [
                "INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1",
                "UNFOLD L0", "IND $0", "TRY ?3 := refl", "RW $2", "TRY ?5 := refl", "QED",
            ]
            return TrackBProblemSpec("nat_induction", kind, [l0, goal], gold, [mistake])

        if mode == "two_const":
            k1 = rng.randint(1, 31)
            k1s = fmt_nat(k1)
            k2 = rng.randint(1, 255)
            k2s = fmt_nat(k2)
            l0 = f"LEARN L0 : (-> Nat Nat) := (lam Nat (add (add ^0 N0) {k1s}))"
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add (L0 ^0) {k2s}) (add (add ^0 {k1s}) {k2s})))"
            gold = [
                "INTRO", "UNFOLD L0", "IND $0", "TRY ?3 := refl",
                "RW $2", "TRY ?5 := refl", "QED",
            ]
            mistake = [
                "INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1",
                "UNFOLD L0", "IND $0", "TRY ?3 := refl", "RW $2", "TRY ?5 := refl", "QED",
            ]
            return TrackBProblemSpec("nat_induction", kind, [l0, goal], gold, [mistake])

        # suffix_succ
        d = rng.randint(1, 3)
        l0 = f"LEARN L0 : (-> Nat Nat) := (lam Nat (add (add ^0 N0) {ks}))"
        goal = f"GOAL ?0 : (pi Nat (Eq _ {_wrap_succ('(L0 ^0)', d)} {_wrap_succ(f'(add ^0 {ks})', d)}))"
        gold = [
            "INTRO", "UNFOLD L0", "IND $0", "TRY ?3 := refl",
            "RW $2", "TRY ?5 := refl", "QED",
        ]
        mistake = [
            "INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1",
            "UNFOLD L0", "IND $0", "TRY ?3 := refl", "RW $2", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("nat_induction", kind, [l0, goal], gold, [mistake])

    if kind == "wrapped_mul_one":
        # L0(x) = add (mul x N1) k, goal: ∀ n, Eq _ (add (L0 n) k2) (add (add n k) k2)
        k2 = 0 if rng.random() < 0.25 else rng.randint(1, 255)
        k = rng.randint(0, 255) if k2 == 0 else rng.randint(0, 31)
        ks = fmt_nat(k)
        k2s = fmt_nat(k2)
        if k == 0 and k2 == 0:
            l0 = "LEARN L0 : (-> Nat Nat) := (lam Nat (mul ^0 N1))"
            goal = "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))"
        elif k2 == 0:
            l0 = f"LEARN L0 : (-> Nat Nat) := (lam Nat (add (mul ^0 N1) {ks}))"
            goal = f"GOAL ?0 : (pi Nat (Eq _ (L0 ^0) (add ^0 {ks})))"
        else:
            l0 = f"LEARN L0 : (-> Nat Nat) := (lam Nat (add (mul ^0 N1) {ks}))"
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add (L0 ^0) {k2s}) (add (add ^0 {ks}) {k2s})))"
        gold = [
            "INTRO", "UNFOLD L0", "IND $0", "TRY ?3 := refl",
            "RW $2", "TRY ?5 := refl", "QED",
        ]
        mistake = [
            "INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1",
            "UNFOLD L0", "IND $0", "TRY ?3 := refl", "RW $2", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("nat_induction", kind, [l0, goal], gold, [mistake])

    if kind == "wrapped_mul_zero":
        # L0(x) = add (mul x N0) k, goal: ∀ n, Eq _ (L0 n) k  [or (add (L0 n) k2) = (add k k2)]
        k2 = 0 if rng.random() < 0.25 else rng.randint(1, 255)
        k = rng.randint(0, 255) if k2 == 0 else rng.randint(0, 31)
        ks = fmt_nat(k)
        k2s = fmt_nat(k2)
        l0 = f"LEARN L0 : (-> Nat Nat) := (lam Nat (add (mul ^0 N0) {ks}))"
        if k2 == 0:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (L0 ^0) {ks}))"
        else:
            goal = f"GOAL ?0 : (pi Nat (Eq _ (add (L0 ^0) {k2s}) (add {ks} {k2s})))"
        gold = [
            "INTRO", "UNFOLD L0", "IND $0", "TRY ?3 := refl",
            "RW $2", "TRY ?5 := refl", "QED",
        ]
        mistake = [
            "INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1",
            "UNFOLD L0", "IND $0", "TRY ?3 := refl", "RW $2", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("nat_induction", kind, [l0, goal], gold, [mistake])

    if kind == "add_zero_ctx":
        # ∀ a b : Nat, Eq _ (add (add x N0) (add y k)) (add x (add y k))
        k = rng.randint(0, 255)
        ks = fmt_nat(k)
        x_first = rng.random() < 0.5
        if x_first:
            goal = f"GOAL ?0 : (pi Nat (pi Nat (Eq _ (add (add ^1 N0) (add ^0 {ks})) (add ^1 (add ^0 {ks})))))"
            right_v, wrong_v = 0, 1
        else:
            goal = f"GOAL ?0 : (pi Nat (pi Nat (Eq _ (add (add ^0 N0) (add ^1 {ks})) (add ^0 (add ^1 {ks})))))"
            right_v, wrong_v = 1, 0
        gold = [
            "INTRO", "INTRO", f"IND ${right_v}", "TRY ?3 := refl",
            "RW $3", "TRY ?5 := refl", "QED",
        ]
        mistake = [
            "INTRO", "INTRO", f"IND ${wrong_v}", "TRY ?3 := refl", "BACK ?2",
            f"IND ${right_v}", "TRY ?3 := refl", "RW $3", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("nat_induction", kind, [goal], gold, [mistake])

    if kind == "add_assoc_2var_const":
        # ∀ a b : Nat, Eq _ (add (add x k1) (add y k2)) (add x (add k1 (add y k2)))
        # Keep left-recursive k1 <= 31 so Peano unrolling stays tiny; k2 is right-side (0 unroll).
        k1 = rng.randint(1, 31)
        k2 = rng.randint(0, 255)
        k1s, k2s = fmt_nat(k1), fmt_nat(k2)
        x_first = rng.random() < 0.5
        x_b, y_b = ("^1", "^0") if x_first else ("^0", "^1")
        right_v, wrong_v = (0, 1) if x_first else (1, 0)
        tail = f"(add {y_b} {k2s})" if k2 > 0 else y_b
        goal = f"GOAL ?0 : (pi Nat (pi Nat (Eq _ (add (add {x_b} {k1s}) {tail}) (add {x_b} (add {k1s} {tail})))))"
        gold = [
            "INTRO", "INTRO", f"IND ${right_v}", "TRY ?3 := refl",
            "RW $3", "TRY ?5 := refl", "QED",
        ]
        mistake = [
            "INTRO", "INTRO", f"IND ${wrong_v}", "TRY ?3 := refl", "BACK ?2",
            f"IND ${right_v}", "TRY ?3 := refl", "RW $3", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("nat_induction", kind, [goal], gold, [mistake])

    if kind == "add_assoc_3var":
        # ∀ v0 v1 v2 : Nat, Eq _ (add (add x y) (add z k)) (add x (add y (add z k)))
        k = rng.randint(0, 255)
        ks = fmt_nat(k)
        perm = [0, 1, 2]
        rng.shuffle(perm)
        xi, yi, zi = perm[0], perm[1], perm[2]
        xb, yb, zb = f"^{2 - xi}", f"^{2 - yi}", f"^{2 - zi}"
        zt = f"(add {zb} {ks})" if k > 0 else zb
        goal = f"GOAL ?0 : (pi Nat (pi Nat (pi Nat (Eq _ (add (add {xb} {yb}) {zt}) (add {xb} (add {yb} {zt}))))))"
        gold = [
            "INTRO", "INTRO", "INTRO", f"IND ${xi}", "TRY ?4 := refl",
            "RW $4", "TRY ?6 := refl", "QED",
        ]
        mistake = [
            "INTRO", "INTRO", "INTRO", f"IND ${yi}", "TRY ?4 := refl", "BACK ?3",
            f"IND ${xi}", "TRY ?4 := refl", "RW $4", "TRY ?6 := refl", "QED",
        ]
        return TrackBProblemSpec("nat_induction", kind, [goal], gold, [mistake])

    if kind == "succ_injectivity":
        # ∀ a b : Nat, Eq _ (succ^d a) (succ^d b) -> Eq _ (add a k) (add b k)
        d = rng.randint(1, 3)
        k = rng.randint(0, 255)
        ks = fmt_nat(k)
        lhs_g = f"(add ^1 {ks})" if k > 0 else "^1"
        rhs_g = f"(add ^0 {ks})" if k > 0 else "^0"
        goal = f"GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ {_wrap_succ('^1', d)} {_wrap_succ('^0', d)}) (Eq _ {lhs_g} {rhs_g}))))"
        cmds = ["INTRO", "INTRO", "INTRO"]
        for i in range(d):
            cmds.append(f"IND ${2 + i}")
        eq_ctx = 2 + d
        h_after = 3 + d
        if k == 0:
            cmds.append(f"TRY ?{h_after} := ${eq_ctx}")
        else:
            cmds.append(f"RW ${eq_ctx}")
            cmds.append(f"TRY ?{h_after + 1} := refl")
        cmds.append("QED")
        return TrackBProblemSpec("nat_induction", kind, [goal], cmds, [])

    if kind == "not_eq_nat_discrim":
        # Phase 7.3: Peeling `Not (Eq ...)` via `INTRO` before `IND $h` (zero_ne_succ / succ_ne_zero class)
        n_extra = rng.randint(0, 2)
        d = rng.randint(1, 3)
        zero_left = rng.random() < 0.5
        k = rng.randint(0, 31)
        x_expr = "^0" if k == 0 else f"(add ^0 {fmt_nat(k)})"
        lhs = "N0" if zero_left else _wrap_succ(x_expr, d)
        rhs = _wrap_succ(x_expr, d) if zero_left else "N0"
        body = f"(Not (Eq _ {lhs} {rhs}))"
        # Wrap with 1 main Nat + n_extra outer Nat binders (e.g., extra context depth 1..3)
        cur = f"(pi Nat {body})"
        for _ in range(n_extra):
            cur = f"(pi Nat {cur})"
        goal = f"GOAL ?0 : {cur}"
        # Total INTROs = n_extra + 1 (Nat vars) + 1 (peel Not -> Eq _ lhs rhs)
        n_intros = n_extra + 2
        eq_ctx = n_intros - 1
        gold = ["INTRO"] * n_intros + [f"IND ${eq_ctx}", "QED"]
        return TrackBProblemSpec("nat_induction", kind, [goal], gold, [])

    if kind == "add_succ_right_direct":
        # Phase 7.3: Direct `IND` + `RW $ih` habit across varied context depths
        k = rng.randint(0, 63)
        ks = fmt_nat(k)
        n_extra = rng.randint(0, 1)
        # ∀ [dummy:Nat] a b : Nat, Eq _ (add (add a (succ b)) k) (add (succ (add a b)) k)  (or k=0 with d=1..2 succ wrap)
        if k == 0:
            d = rng.randint(1, 2)
            body = f"(Eq _ {_wrap_succ('(add ^1 (succ ^0))', d)} {_wrap_succ('(succ (add ^1 ^0))', d)})"
        else:
            body = f"(Eq _ (add (add ^1 (succ ^0)) {ks}) (add (succ (add ^1 ^0)) {ks}))"
        cur = f"(pi Nat (pi Nat {body}))"
        for _ in range(n_extra):
            cur = f"(pi Nat {cur})"
        goal = f"GOAL ?0 : {cur}"
        n_intros = n_extra + 2
        ind_v = n_extra  # the `a` variable
        ih_ctx = n_intros + 1  # after IND $ind_v on Nat: $n_intros is n', $(n_intros+1) is IH
        h_base = n_intros + 1
        h_after_rw = n_intros + 3
        gold = ["INTRO"] * n_intros + [
            f"IND ${ind_v}",
            f"TRY ?{h_base} := refl",
            f"RW ${ih_ctx}",
            f"TRY ?{h_after_rw} := refl",
            "QED",
        ]
        wrong_v = n_extra + 1
        mistake = ["INTRO"] * n_intros + [
            f"IND ${wrong_v}",
            f"TRY ?{h_base} := refl",
            f"BACK ?{n_intros}",
            f"IND ${ind_v}",
            f"TRY ?{h_base} := refl",
            f"RW ${ih_ctx}",
            f"TRY ?{h_after_rw} := refl",
            "QED",
        ]
        return TrackBProblemSpec("nat_induction", kind, [goal], gold, [mistake])

    # nat_discrim_add: ∀ a b : Nat, Eq _ (add (succ^d a) b) N0 -> Eq _ a k
    d = rng.randint(1, 3)
    k = rng.randint(0, 255)
    ks = fmt_nat(k)
    goal = f"GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (add {_wrap_succ('^1', d)} ^0) N0) (Eq _ ^1 {ks}))))"
    gold = ["INTRO", "INTRO", "INTRO", "IND $2", "QED"]
    return TrackBProblemSpec("nat_induction", kind, [goal], gold, [])


# ============================================================================
# Family 3: `list_induction` (Generalizing Spec Example 6.9)
# ============================================================================

def _gen_list_induction(rng: random.Random) -> TrackBProblemSpec:
    kind = rng.choice([
        "concat_nil_right",
        "concat_nil_wrapped",
        "concat_assoc_const",
        "concat_assoc_3list",
        "len_concat_add",
        "concat_eq_nil_left",
        "concat_eq_nil_right",
        "cons_injectivity",
        "cons_nil_discrim",
        "not_eq_list_discrim",
        "cons_inj_ctx_diverse",
    ])
    elem_ty = rng.choice(["Nat", "Int", "Bool"])
    list_ty = f"(List {elem_ty})"
    nil_e = f"(nil {elem_ty})"

    if kind == "concat_nil_right":
        # ∀ xs : List T, Eq _ (concat (concat xs nil) suf) (concat xs suf)
        c1 = _fmt_elem_lit(elem_ty, rng)
        suf = (
            f"(cons {c1} (cons {_fmt_elem_lit(elem_ty, rng)} {nil_e}))"
            if rng.random() < 0.5
            else f"(cons {c1} {nil_e})"
        )
        goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat (concat ^0 {nil_e}) {suf}) (concat ^0 {suf})))"
        gold = ["INTRO", "IND $0", "TRY ?2 := refl", "RW $3", "TRY ?4 := refl", "QED"]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [])

    if kind == "concat_nil_wrapped":
        c1 = _fmt_elem_lit(elem_ty, rng)
        suf = (
            f"(cons {c1} (cons {_fmt_elem_lit(elem_ty, rng)} {nil_e}))"
            if rng.random() < 0.5
            else f"(cons {c1} {nil_e})"
        )
        l0 = f"LEARN L0 : (-> {list_ty} {list_ty}) := (lam {list_ty} (concat ^0 {nil_e}))"
        goal = f"GOAL ?0 : (pi {list_ty} (Eq _ (concat (L0 ^0) {suf}) (concat ^0 {suf})))"
        gold = [
            "INTRO", "UNFOLD L0", "IND $0", "TRY ?3 := refl",
            "RW $3", "TRY ?5 := refl", "QED",
        ]
        mistake = [
            "INTRO", "IND $0", "TRY ?2 := refl", "RW $3", "BACK ?1",
            "UNFOLD L0", "IND $0", "TRY ?3 := refl", "RW $3", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("list_induction", kind, [l0, goal], gold, [mistake])

    if kind == "concat_assoc_const":
        # ∀ a b : List T, Eq _ (concat (concat xs [c1]) ys) (concat xs (cons c1 ys))
        c1 = _fmt_elem_lit(elem_ty, rng)
        mid = f"(cons {c1} {nil_e})"
        xs_first = rng.random() < 0.5
        xb, yb = ("^1", "^0") if xs_first else ("^0", "^1")
        right_v, wrong_v = (0, 1) if xs_first else (1, 0)
        goal = f"GOAL ?0 : (pi {list_ty} (pi {list_ty} (Eq _ (concat (concat {xb} {mid}) {yb}) (concat {xb} (cons {c1} {yb})))))"
        # 2 INTROs -> ?2 [$0, $1]; IND $right_v -> ?3 (base), ?4 (step: $2: T, $3: List T, $4: IH)
        gold = ["INTRO", "INTRO", f"IND ${right_v}", "TRY ?3 := refl", "RW $4", "TRY ?5 := refl", "QED"]
        mistake = [
            "INTRO", "INTRO", f"IND ${wrong_v}", "TRY ?3 := refl", "BACK ?2",
            f"IND ${right_v}", "TRY ?3 := refl", "RW $4", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [mistake])

    if kind == "concat_assoc_3list":
        # ∀ v0 v1 v2 : List T, Eq _ (concat (concat xs ys) (cons c1 zs)) (concat xs (concat ys (cons c1 zs)))
        c1 = _fmt_elem_lit(elem_ty, rng)
        perm = [0, 1, 2]
        rng.shuffle(perm)
        xi, yi, zi = perm[0], perm[1], perm[2]
        xb, yb, zb = f"^{2 - xi}", f"^{2 - yi}", f"^{2 - zi}"
        z_expr = f"(cons {c1} {zb})" if rng.random() < 0.7 else zb
        goal = (
            f"GOAL ?0 : (pi {list_ty} (pi {list_ty} (pi {list_ty} "
            f"(Eq _ (concat (concat {xb} {yb}) {z_expr}) (concat {xb} (concat {yb} {z_expr}))))))"
        )
        # 3 INTROs -> ?3 [$0, $1, $2]; IND $xi -> ?4 (base), ?5 (step: $3: T, $4: List T, $5: IH)
        gold = ["INTRO", "INTRO", "INTRO", f"IND ${xi}", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED"]
        mistake = [
            "INTRO", "INTRO", "INTRO", f"IND ${yi}", "TRY ?4 := refl", "BACK ?3",
            f"IND ${xi}", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED",
        ]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [mistake])

    if kind == "len_concat_add":
        # ∀ a b : List T, Eq _ (add (len (concat xs ys)) k) (add (add (len xs) (len ys)) k)
        # or `len (concat xs (cons c1 ys)) = add (len xs) (succ (len ys))`
        xs_first = rng.random() < 0.5
        xb, yb = ("^1", "^0") if xs_first else ("^0", "^1")
        right_v, wrong_v = (0, 1) if xs_first else (1, 0)
        if rng.random() < 0.5:
            k = rng.randint(0, 31)
            ks = fmt_nat(k)
            if k == 0:
                goal = f"GOAL ?0 : (pi {list_ty} (pi {list_ty} (Eq _ (len (concat {xb} {yb})) (add (len {xb}) (len {yb})))))"
            else:
                goal = (
                    f"GOAL ?0 : (pi {list_ty} (pi {list_ty} "
                    f"(Eq _ (add (len (concat {xb} {yb})) {ks}) (add (add (len {xb}) (len {yb})) {ks}))))"
                )
        else:
            c1 = _fmt_elem_lit(elem_ty, rng)
            goal = (
                f"GOAL ?0 : (pi {list_ty} (pi {list_ty} "
                f"(Eq _ (len (concat {xb} (cons {c1} {yb}))) (add (len {xb}) (succ (len {yb}))))))"
            )
        gold = ["INTRO", "INTRO", f"IND ${right_v}", "TRY ?3 := refl", "RW $4", "TRY ?5 := refl", "QED"]
        mistake = [
            "INTRO", "INTRO", f"IND ${wrong_v}", "TRY ?3 := refl", "BACK ?2",
            f"IND ${right_v}", "TRY ?3 := refl", "RW $4", "TRY ?5 := refl", "QED",
        ]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [mistake])

    if kind == "concat_eq_nil_left":
        # Generalizing Example 6.9!
        # ∀ a b : List T, Eq _ (concat xs ys) (nil T) -> Eq _ xs (nil T)
        # With optional prefix/elem constants or randomized binder order (xs at $0 or $1)!
        xs_first = rng.random() < 0.5
        use_extra = rng.random() < 0.6
        if use_extra:
            c1 = _fmt_elem_lit(elem_ty, rng)
            # ∀ xs ys : List T, Eq _ (concat xs (cons c1 ys)) nil -> Eq _ xs nil
            # Even better: when ys is (cons c1 ys), base case has $3 : Eq (concat nil (cons c1 ys)) nil -> refl still closes `nil = nil`!
            xb, yb = ("^1", "^0") if xs_first else ("^0", "^1")
            right_v = 0 if xs_first else 1
            y_wrap = f"(cons {c1} {yb})"
        else:
            xb, yb = ("^1", "^0") if xs_first else ("^0", "^1")
            right_v = 0 if xs_first else 1
            y_wrap = yb
        goal = (
            f"GOAL ?0 : (pi {list_ty} (pi {list_ty} "
            f"(-> (Eq _ (concat {xb} {y_wrap}) {nil_e}) (Eq _ {xb} {nil_e}))))"
        )
        # 3 INTROs -> ?3 [$0, $1, $2]; IND $right_v generalizes $2!
        # ?4 (nil): $3 : Eq (concat nil y_wrap) nil |- Eq nil nil -> TRY ?4 := refl
        # ?5 (cons): $3: T, $4: List T, $5: IH, $6: Eq (concat (cons $3 $4) y_wrap) nil |- Eq (cons $3 $4) nil -> IND $6!
        gold = ["INTRO", "INTRO", "INTRO", f"IND ${right_v}", "TRY ?4 := refl", "IND $6", "QED"]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [])

    if kind == "concat_eq_nil_right":
        # ∀ xs ys : List T, Eq _ (concat xs ys) nil -> Eq _ ys nil
        # (Optional extra dummy elem var $2 so uniqueness is huge)
        c_extra = rng.random() < 0.65
        if c_extra:
            c1 = _fmt_elem_lit(elem_ty, rng)
            goal = (
                f"GOAL ?0 : (pi {list_ty} (pi {list_ty} "
                f"(-> (Eq _ (concat ^1 ^0) {nil_e}) (Eq _ (cons {c1} ^0) (cons {c1} {nil_e})))))"
            )
            # Base ?4: $3 : Eq (concat nil $1) nil |- Eq (cons c1 $1) (cons c1 nil) -> RW $3 -> TRY ?6 := refl!
            # Step ?5: $6 : Eq (concat (cons $3 $4) $1) nil -> IND $6!
            gold = ["INTRO", "INTRO", "INTRO", "IND $0", "RW $3", "TRY ?6 := refl", "IND $6", "QED"]
        else:
            goal = (
                f"GOAL ?0 : (pi {list_ty} (pi {list_ty} "
                f"(-> (Eq _ (concat ^1 ^0) {nil_e}) (Eq _ ^0 {nil_e}))))"
            )
            gold = ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := $3", "IND $6", "QED"]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [])

    if kind == "cons_injectivity":
        # ∀ x1 x2 : T, ∀ t1 t2 : List T, Eq _ (cons x1 t1) (cons x2 t2) -> Eq _ (cons c t1) (cons c t2)  or  x1 = x2
        c1 = _fmt_elem_lit(elem_ty, rng)
        sub = rng.choice(["head", "tail", "tail_wrap"])
        if sub == "head":
            goal = (
                f"GOAL ?0 : (pi {elem_ty} (pi {elem_ty} (pi {list_ty} (pi {list_ty} "
                f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ (cons ^3 (cons {c1} {nil_e})) (cons ^2 (cons {c1} {nil_e}))))))))"
            )
            # 5 INTROs -> ?5 [$0:x1, $1:x2, $2:t1, $3:t2, $4:Eq]
            # IND $4 -> ?6 [$5: Eq $0 $1, $6: Eq $2 $3] -> RW $5 -> ?7 -> TRY ?7 := refl -> QED
            gold = ["INTRO"] * 5 + ["IND $4", "RW $5", "TRY ?7 := refl", "QED"]
        elif sub == "tail":
            goal = (
                f"GOAL ?0 : (pi {elem_ty} (pi {elem_ty} (pi {list_ty} (pi {list_ty} "
                f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ ^1 ^0))))))"
            )
            gold = ["INTRO"] * 5 + ["IND $4", "TRY ?6 := $6", "QED"]
        else:
            goal = (
                f"GOAL ?0 : (pi {elem_ty} (pi {elem_ty} (pi {list_ty} (pi {list_ty} "
                f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ (cons {c1} ^1) (cons {c1} ^0)))))))"
            )
            gold = ["INTRO"] * 5 + ["IND $4", "RW $6", "TRY ?7 := refl", "QED"]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [])

    if kind == "not_eq_list_discrim":
        # Phase 7.3: Peeling `Not (Eq ...)` for List (`nil != cons`) and Bool (`true != false`)
        if rng.random() < 0.30:
            # Bool discrimination with 0..2 extra context vars
            n_extra = rng.randint(0, 2)
            t_left = rng.random() < 0.5
            lhs, rhs = ("true", "false") if t_left else ("false", "true")
            cur = f"(Not (Eq _ {lhs} {rhs}))"
            for _ in range(n_extra):
                cur = f"(pi {rng.choice(['Bool', 'Nat'])} {cur})"
            goal = f"GOAL ?0 : {cur}"
            n_intros = n_extra + 1
            gold = ["INTRO"] * n_intros + [f"IND ${n_intros - 1}", "QED"]
            return TrackBProblemSpec("list_induction", kind, [goal], gold, [])
        n_extra = rng.randint(0, 1)
        nil_left = rng.random() < 0.5
        lhs = nil_e if nil_left else "(cons ^1 ^0)"
        rhs = "(cons ^1 ^0)" if nil_left else nil_e
        cur = f"(pi {elem_ty} (pi {list_ty} (Not (Eq _ {lhs} {rhs}))))"
        for _ in range(n_extra):
            cur = f"(pi {elem_ty} {cur})"
        goal = f"GOAL ?0 : {cur}"
        n_intros = n_extra + 3
        gold = ["INTRO"] * n_intros + [f"IND ${n_intros - 1}", "QED"]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [])

    if kind == "cons_inj_ctx_diverse":
        # Phase 7.3: Varied leading context depth + direct head/tail `cons` injectivity
        # Fixes off-by-one `$d-1` bias on `cons_inj_head` where `$h_head` is `$d-2` and `$h_tail` is `$d-1`!
        n_extra = rng.randint(0, 2)
        sub = rng.choice(["head_direct", "tail_direct", "both_and"])
        if sub == "head_direct":
            body = f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ ^3 ^2))"
        elif sub == "tail_direct":
            body = f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ ^1 ^0))"
        else:
            body = f"(-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (And (Eq _ ^3 ^2) (Eq _ ^1 ^0)))"
        cur = f"(pi {elem_ty} (pi {elem_ty} (pi {list_ty} (pi {list_ty} {body}))))"
        for _ in range(n_extra):
            cur = f"(pi {elem_ty} {cur})"
        goal = f"GOAL ?0 : {cur}"
        n_intros = n_extra + 5
        eq_ctx = n_intros - 1
        h_head = n_intros
        h_tail = n_intros + 1
        h_goal = n_intros + 1
        if sub == "head_direct":
            gold = ["INTRO"] * n_intros + [f"IND ${eq_ctx}", f"TRY ?{h_goal} := ${h_head}", "QED"]
        elif sub == "tail_direct":
            gold = ["INTRO"] * n_intros + [f"IND ${eq_ctx}", f"TRY ?{h_goal} := ${h_tail}", "QED"]
        else:
            gold = ["INTRO"] * n_intros + [f"IND ${eq_ctx}", f"TRY ?{h_goal} := (pair ${h_head} ${h_tail})", "QED"]
        return TrackBProblemSpec("list_induction", kind, [goal], gold, [])

    # cons_nil_discrim: ∀ x : T, ∀ xs ys : List T, Eq _ (concat (cons x xs) ys) nil -> Eq _ xs [c1]
    c1 = _fmt_elem_lit(elem_ty, rng)
    goal = (
        f"GOAL ?0 : (pi {elem_ty} (pi {list_ty} (pi {list_ty} "
        f"(-> (Eq _ (concat (cons ^2 ^1) ^0) {nil_e}) (Eq _ ^1 (cons {c1} {nil_e}))))))"
    )
    gold = ["INTRO", "INTRO", "INTRO", "INTRO", "IND $3", "QED"]
    return TrackBProblemSpec("list_induction", kind, [goal], gold, [])


# ============================================================================
# Family 4: `reach_invariants` (Generalizing Spec Example 6.3 + WIT Strengthening)
# ============================================================================

def _gen_reach_invariants(rng: random.Random) -> TrackBProblemSpec:
    kind = rng.choice([
        "up_counter_le",
        "down_counter_le",
        "up_counter_lt",
        "reset_counter_le",
        "two_state_range_inv",
    ])

    if kind == "up_counter_le":
        d = rng.randint(1, 25)
        bound = rng.randint(-25, 30)
        slack = rng.randint(0, 15)
        s0 = bound + slack
        l0 = f"LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (add ^1 {fmt_int(d)}))))"
        inv_good = f"(lam Int (Le {fmt_int(bound)} ^0))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv_good})"
        gold = [
            "INTRO",
            "INTRO",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        # Buggy invariant: too strong `Eq _ ^0 (int s0)` -> base `decide` passes, O_SMT returns FAIL E_TEST WIT!
        inv_bad = f"(lam Int (Eq _ ^0 {fmt_int(s0)}))"
        # Note: inv_bad only matches goal if we test via CALL _ := O_SMT OR if goal matches.
        # Even better: test buggy step with `CALL _ := O_SMT` (diagnostic FAIL E_TEST WIT!) before `TRY ?2`!
        bad_step_prop = (
            f"(pi Int (pi Int (-> (Eq _ ^1 {fmt_int(s0)}) (-> (L0 ^1 ^0) (Eq _ ^0 {fmt_int(s0)})))))"
        )
        mistake = [
            "INTRO",
            "INTRO",
            f"CALL _ := O_SMT {bad_step_prop}",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        return TrackBProblemSpec("reach_invariants", kind, [l0, goal], gold, [mistake])

    if kind == "down_counter_le":
        d = rng.randint(1, 20)
        s0 = rng.randint(-15, 30)
        slack = rng.randint(0, 15)
        bound = s0 + slack
        l0 = f"LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (sub ^1 {fmt_int(d)}))))"
        inv_good = f"(lam Int (Le ^0 {fmt_int(bound)}))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv_good})"
        gold = [
            "INTRO",
            "INTRO",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        # Flipped sign diagnostic check -> FAIL E_TEST WIT [ ^1 := ... ; ^0 := ... ; ]
        bad_step_prop = (
            f"(pi Int (pi Int (-> (Le {fmt_int(s0)} ^1) (-> (L0 ^1 ^0) (Le {fmt_int(s0)} ^0)))))"
        )
        mistake = [
            "INTRO",
            "INTRO",
            f"CALL _ := O_SMT {bad_step_prop}",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        return TrackBProblemSpec("reach_invariants", kind, [l0, goal], gold, [mistake])

    if kind == "up_counter_lt":
        d = rng.randint(1, 20)
        bound = rng.randint(-20, 25)
        s0 = bound + rng.randint(1, 15)
        l0 = f"LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (add ^1 {fmt_int(d)}))))"
        inv_good = f"(lam Int (Lt {fmt_int(bound)} ^0))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv_good})"
        gold = [
            "INTRO",
            "INTRO",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        bad_step_prop = (
            f"(pi Int (pi Int (-> (Eq _ ^1 {fmt_int(s0)}) (-> (L0 ^1 ^0) (Eq _ ^0 {fmt_int(s0)})))))"
        )
        mistake = [
            "INTRO",
            "INTRO",
            f"CALL _ := O_SMT {bad_step_prop}",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        return TrackBProblemSpec("reach_invariants", kind, [l0, goal], gold, [mistake])

    if kind == "reset_counter_le":
        # Genuine WIT-guided invariant strengthening!
        # L0(a, b) := b = a + d  OR  b = r, where bound <= r < s0.
        d = rng.randint(1, 15)
        bound = rng.randint(-20, 20)
        r = bound + rng.randint(0, 10)
        s0 = r + rng.randint(1, 15)
        l0 = (
            f"LEARN L0 : (StepRel Int) := "
            f"(lam Int (lam Int (Or (Eq _ ^0 (add ^1 {fmt_int(d)})) (Eq _ ^0 {fmt_int(r)}))))"
        )
        inv_good = f"(lam Int (Le {fmt_int(bound)} ^0))"
        goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv_good})"
        gold = [
            "INTRO",
            "INTRO",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        # Mistake: test too-tight threshold `s0 <= ^0` -> O_SMT refutes with WIT showing reset `^0 := r`!
        bad_step_prop = (
            f"(pi Int (pi Int (-> (Le {fmt_int(s0)} ^1) (-> (L0 ^1 ^0) (Le {fmt_int(s0)} ^0)))))"
        )
        mistake = [
            "INTRO",
            "INTRO",
            f"CALL _ := O_SMT {bad_step_prop}",
            f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ]
        return TrackBProblemSpec("reach_invariants", kind, [l0, goal], gold, [mistake])

    # two_state_range_inv: L0(a, b) := b = s0 OR b = s1, lo <= s0 < s1 <= hi
    lo = rng.randint(-20, 15)
    s0 = lo + rng.randint(0, 8)
    s1 = s0 + rng.randint(1, 12)
    hi = s1 + rng.randint(0, 8)
    l0 = (
        f"LEARN L0 : (StepRel Int) := "
        f"(lam Int (lam Int (Or (Eq _ ^0 {fmt_int(s0)}) (Eq _ ^0 {fmt_int(s1)}))))"
    )
    inv_good = f"(lam Int (And (Le {fmt_int(lo)} ^0) (Le ^0 {fmt_int(hi)})))"
    goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv_good})"
    gold = [
        "INTRO",
        "INTRO",
        f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
        "TRY ?3 := decide",
        "CALL ?4 := O_SMT",
        "QED",
    ]
    bad_step_prop = (
        f"(pi Int (pi Int (-> (And (Le {fmt_int(lo)} ^1) (Le ^1 {fmt_int(s0)})) "
        f"(-> (L0 ^1 ^0) (And (Le {fmt_int(lo)} ^0) (Le ^0 {fmt_int(s0)}))))))"
    )
    mistake = [
        "INTRO",
        "INTRO",
        f"CALL _ := O_SMT {bad_step_prop}",
        f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
        "TRY ?3 := decide",
        "CALL ?4 := O_SMT",
        "QED",
    ]
    return TrackBProblemSpec("reach_invariants", kind, [l0, goal], gold, [mistake])


# ============================================================================
# OOD Compositional Track-B Templates (6 Unseen Multi-Step Templates)
# ============================================================================

def sample_track_b_ood_problem(rng: random.Random, template: str | None = None) -> TrackBProblemSpec:
    kind = template or rng.choice(TRACK_B_OOD_TEMPLATES)

    if kind == "ood_double_unfold_nat":
        # Two chained LEARN lemmas L0 and L1: L0(x) = add x N0, L1(x) = add (L0 x) k
        k = rng.randint(1, 63)
        ks = fmt_nat(k)
        l0 = "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))"
        l1 = f"LEARN L1 : (-> Nat Nat) := (lam Nat (add (L0 ^0) {ks}))"
        goal = f"GOAL ?0 : (pi Nat (Eq _ (L1 ^0) (add ^0 {ks})))"
        gold = [
            "INTRO", "UNFOLD L1", "UNFOLD L0", "IND $0",
            "TRY ?4 := refl", "RW $2", "TRY ?6 := refl", "QED",
        ]
        return TrackBProblemSpec(kind, kind, [l0, l1, goal], gold, [])

    if kind == "ood_nat_nested_add_zero":
        # ∀ x y : Nat, Eq _ (add (add (add x N0) N0) (add y k)) (add x (add y k))
        # Note: add (succ x) 0 = succ (add x 0); add (succ (add x 0)) 0 = succ (add (add x 0) 0);
        #       add (succ (add (add x 0) 0)) (add y k) = succ (add (add (add x 0) 0) (add y k)) -> 1 RW $3!
        k = rng.randint(1, 63)
        ks = fmt_nat(k)
        goal = (
            f"GOAL ?0 : (pi Nat (pi Nat "
            f"(Eq _ (add (add (add ^1 N0) N0) (add ^0 {ks})) (add ^1 (add ^0 {ks})))))"
        )
        gold = ["INTRO", "INTRO", "IND $0", "TRY ?3 := refl", "RW $3", "TRY ?5 := refl", "QED"]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    if kind == "ood_list_len_concat_assoc":
        # ∀ xs ys zs : List T, Eq _ (len (concat (concat xs ys) (cons c1 zs))) (add (len xs) (len (concat ys (cons c1 zs))))
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        c1 = _fmt_elem_lit(elem_ty, rng)
        goal = (
            f"GOAL ?0 : (pi {list_ty} (pi {list_ty} (pi {list_ty} "
            f"(Eq _ (len (concat (concat ^2 ^1) (cons {c1} ^0))) "
            f"(add (len ^2) (len (concat ^1 (cons {c1} ^0))))))))"
        )
        gold = ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED"]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    if kind == "ood_list_triple_concat_nil":
        # ∀ xs ys zs : List T, Eq _ (concat (concat xs ys) (cons c1 zs)) nil -> Eq _ xs nil
        elem_ty = rng.choice(["Nat", "Int", "Bool"])
        list_ty = f"(List {elem_ty})"
        nil_e = f"(nil {elem_ty})"
        c1 = _fmt_elem_lit(elem_ty, rng)
        goal = (
            f"GOAL ?0 : (pi {list_ty} (pi {list_ty} (pi {list_ty} "
            f"(-> (Eq _ (concat (concat ^2 ^1) (cons {c1} ^0)) {nil_e}) (Eq _ ^2 {nil_e})))))"
        )
        # 4 INTROs -> ?4 [$0..$3]; IND $0 generalizes $3 -> ?5 (base: refl), ?6 (step: $4:T, $5:List T, $6:IH, $7:Eq)
        # IND $7 closes concat (concat (cons $4 $5) $1) ... = nil in 1 step!
        gold = ["INTRO", "INTRO", "INTRO", "INTRO", "IND $0", "TRY ?5 := refl", "IND $7", "QED"]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    if kind == "ood_prop_four_var_cases":
        # ∀ P Q R S, [perm] (Or P (Or Q R)) -> (P -> S) -> (Q -> S) -> (R -> S) -> S
        n_vars = rng.randint(4, 5)
        p_i, q_i, r_i, s_i = rng.sample(range(n_vars), 4)
        p, q, r, s = (f"^{n_vars - 1 - i}" for i in (p_i, q_i, r_i, s_i))
        tagged = [
            ("or", f"(Or {p} (Or {q} {r}))"),
            ("fp", f"(-> {p} {s})"),
            ("fq", f"(-> {q} {s})"),
            ("fr", f"(-> {r} {s})"),
        ]
        rng.shuffle(tagged)
        pos = {tag: n_vars + i for i, (tag, _) in enumerate(tagged)}
        goal = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows([x for _, x in tagged], s))}"
        n_intros = n_vars + 4
        h0 = n_intros
        # IND $or -> ?(h0+1) [$n: P], ?(h0+2) [$n: Or Q R]
        # TRY ?(h0+1) := ($fp $n) -> moves to ?(h0+2)
        # IND $n -> ?(h0+3) [$(n+1): Q], ?(h0+4) [$(n+1): R]
        gold = ["INTRO"] * n_intros + [
            f"IND ${pos['or']}",
            f"TRY ?{h0 + 1} := (${pos['fp']} ${n_intros})",
            f"IND ${n_intros}",
            f"TRY ?{h0 + 3} := (${pos['fq']} ${n_intros + 1})",
            f"TRY ?{h0 + 4} := (${pos['fr']} ${n_intros + 1})",
            "QED",
        ]
        return TrackBProblemSpec(kind, kind, [goal], gold, [])

    # ood_reach_three_branch_inv: 3-branch guarded Int machine
    d = rng.randint(1, 15)
    bound = rng.randint(-20, 20)
    r1 = bound + rng.randint(0, 8)
    r2 = r1 + rng.randint(1, 10)
    s0 = r2 + rng.randint(1, 12)
    l0 = (
        f"LEARN L0 : (StepRel Int) := "
        f"(lam Int (lam Int (Or (Eq _ ^0 (add ^1 {fmt_int(d)})) "
        f"(Or (Eq _ ^0 {fmt_int(r1)}) (Eq _ ^0 {fmt_int(r2)})))))"
    )
    inv_good = f"(lam Int (Le {fmt_int(bound)} ^0))"
    goal = f"GOAL ?0 : (Inv _ L0 {fmt_int(s0)} {inv_good})"
    gold = [
        "INTRO",
        "INTRO",
        f"TRY ?2 := ($1 {inv_good} ?3 ?4)",
        "TRY ?3 := decide",
        "CALL ?4 := O_SMT",
        "QED",
    ]
    return TrackBProblemSpec(kind, kind, [l0, goal], gold, [])


# ============================================================================
# Phase 6.3 v2 Families: `nat_comm_via_lemma` & `list_map_fold_rev`
# ============================================================================

_TB_ADD_ZERO_PF = (
    "(lam Nat (elim (lam Nat (Eq _ (add ^0 N0) ^0)) ^0 refl "
    "(lam Nat (lam (Eq _ (add ^0 N0) ^0) (cong (lam Nat (succ ^0)) ^0)))))"
)
_TB_ADD_SUCC_PF = (
    "(lam Nat (lam Nat (elim (lam Nat (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1)))) ^1 refl "
    "(lam Nat (lam (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1))) (cong (lam Nat (succ ^0)) ^0))))))"
)
_TB_ADD_ASSOC_PF = (
    "(lam Nat (lam Nat (lam Nat (elim (lam Nat (Eq _ (add (add ^0 ^2) ^1) (add ^0 (add ^2 ^1)))) ^2 refl "
    "(lam Nat (lam (Eq _ (add (add ^0 ^2) ^1) (add ^0 (add ^2 ^1))) (cong (lam Nat (succ ^0)) ^0)))))))"
)
_TB_REV_AUX_TY = "(-> (List Nat) (-> (List Nat) (List Nat)))"
_TB_REV_AUX_DEF = "(lam (List Nat) (lam (List Nat) (fold (lam (List Nat) (lam Nat (cons ^0 ^1))) ^0 ^1)))"
_TB_REV_REV_AUX_TY = "(pi (List Nat) (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1))))"
_TB_REV_REV_AUX_PF = (
    "(lam (List Nat) (elim (lam (List Nat) (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1)))) "
    "^0 (lam (List Nat) refl) (lam Nat (lam (List Nat) (lam (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1))) "
    "(lam (List Nat) (^1 (cons ^3 ^0))))))))"
)


def _gen_nat_comm_via_lemma(rng: random.Random) -> TrackBProblemSpec:
    """Phase 6.3 family teaching autonomous mid-branch `LEARN L0`/`L1`/`L2` helper lemmas
    and chained 2-lemma `UNFOLD L1` -> `UNFOLD L0` (strictly disjoint from `Init.Data.Nat.add_comm`,
    `Init.Data.Nat.right_distrib`, and `ood_double_unfold_nat`).
    """
    kind = rng.choice([
        "nat_add_comm_pad",
        "nat_add_comm_z1_bank",
        "nat_add_comm_wrapped_l0",
        "nat_two_lemma_chain_unfold",
        "nat_right_distrib_pad",
        "nat_right_distrib_z1_bank",
    ])

    if kind == "nat_add_comm_z1_bank":
        # Phase 7.3: Zone-1 retrieved lemma selection (randomized L0..L3 order with distractors)
        from tracett_lm.data.lemma_bank import CORE_SEED_LEMMAS

        k = rng.randint(1, 1023)
        ks = fmt_nat(k)
        lhs = f"(add (add ^1 ^0) {ks})"
        rhs = f"(add (add ^0 ^1) {ks})"
        by_name = {l.name: l for l in CORE_SEED_LEMMAS}
        needed = [by_name["nat_add_zero"], by_name["nat_add_succ"]]
        distractors = rng.sample(
            [by_name["nat_add_assoc"], by_name["nat_mul_zero"], by_name["nat_mul_one"], by_name["nat_zero_add"]],
            k=rng.randint(1, 2),
        )
        bank_slice = needed + distractors
        rng.shuffle(bank_slice)
        setup: list[str] = []
        lname_of: dict[str, str] = {}
        for idx, lem in enumerate(bank_slice):
            ln = f"L{idx}"
            lname_of[lem.name] = ln
            setup.append(f"LEARN {ln} : {lem.prop_type} := {lem.proof_term}")
        setup.append(f"GOAL ?0 : (pi Nat (pi Nat (Eq _ {lhs} {rhs})))")
        lz = lname_of["nat_add_zero"]
        ls = lname_of["nat_add_succ"]
        gold = [
            "INTRO", "INTRO", "IND $0",
            f"RW ({lz} $1)", "TRY ?5 := refl",
            "RW $3", f"RW ({ls} $1 $2)", "TRY ?7 := refl",
            "QED",
        ]
        mistake = [
            "INTRO", "INTRO", "IND $0", "TRY ?3 := refl", "BACK ?2",
            "IND $0",
            f"RW ({lz} $1)", "TRY ?5 := refl",
            "RW $3", f"RW ({ls} $1 $2)", "TRY ?7 := refl",
            "QED",
        ]
        return TrackBProblemSpec("nat_comm_via_lemma", kind, setup, gold, [mistake])

    if kind == "nat_right_distrib_z1_bank":
        from tracett_lm.data.lemma_bank import CORE_SEED_LEMMAS

        k = rng.randint(1, 1023)
        ks = fmt_nat(k)
        c_expr = f"(add ^0 {ks})"
        c_ctx = f"(add $2 {ks})"
        by_name = {l.name: l for l in CORE_SEED_LEMMAS}
        needed = [by_name["nat_add_assoc"]]
        distractors = rng.sample(
            [by_name["nat_add_zero"], by_name["nat_add_succ"], by_name["nat_mul_zero"], by_name["nat_mul_one"]],
            k=rng.randint(2, 3),
        )
        bank_slice = needed + distractors
        rng.shuffle(bank_slice)
        setup = []
        lname_of = {}
        for idx, lem in enumerate(bank_slice):
            ln = f"L{idx}"
            lname_of[lem.name] = ln
            setup.append(f"LEARN {ln} : {lem.prop_type} := {lem.proof_term}")
        setup.append(
            f"GOAL ?0 : (pi Nat (pi Nat (pi Nat "
            f"(Eq _ (mul (add ^2 ^1) {c_expr}) (add (mul ^2 {c_expr}) (mul ^1 {c_expr}))))))"
        )
        la = lname_of["nat_add_assoc"]
        gold = [
            "INTRO", "INTRO", "INTRO", "IND $0",
            "TRY ?4 := refl",
            "RW $4",
            f"RW ({la} {c_ctx} (mul $3 {c_ctx}) (mul $1 {c_ctx}))",
            "TRY ?7 := refl",
            "QED",
        ]
        return TrackBProblemSpec("nat_comm_via_lemma", kind, setup, gold, [])

    if kind == "nat_add_comm_pad":
        k = rng.randint(1, 1023)
        ks = fmt_nat(k)
        use_succ = rng.random() < 0.35
        if use_succ:
            d = rng.randint(1, 2)
            lhs = _wrap_succ(f"(add (add ^1 ^0) {ks})", d)
            rhs = _wrap_succ(f"(add (add ^0 ^1) {ks})", d)
        else:
            lhs = f"(add (add ^1 ^0) {ks})"
            rhs = f"(add (add ^0 ^1) {ks})"
        goal = f"GOAL ?0 : (pi Nat (pi Nat (Eq _ {lhs} {rhs})))"
        l0_cmd = f"LEARN L0 : (pi Nat (Eq _ (add ^0 N0) ^0)) := {_TB_ADD_ZERO_PF}"
        l1_cmd = f"LEARN L1 : (pi Nat (pi Nat (Eq _ (add ^1 (succ ^0)) (succ (add ^1 ^0))))) := {_TB_ADD_SUCC_PF}"
        gold = [
            "INTRO", "INTRO", "IND $0",
            l0_cmd, "RW (L0 $1)", "TRY ?5 := refl",
            "RW $3", l1_cmd, "RW (L1 $1 $2)", "TRY ?7 := refl",
            "QED",
        ]
        mistake = [
            "INTRO", "INTRO", "IND $0", "TRY ?3 := refl", "BACK ?2",
            l0_cmd, l1_cmd, "IND $0",
            "RW (L0 $1)", "TRY ?5 := refl",
            "RW $3", "RW (L1 $1 $2)", "TRY ?7 := refl",
            "QED",
        ]
        return TrackBProblemSpec("nat_comm_via_lemma", kind, [goal], gold, [mistake])

    if kind == "nat_add_comm_wrapped_l0":
        k = rng.randint(1, 1023)
        ks = fmt_nat(k)
        l0 = f"LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 {ks}))"
        goal = "GOAL ?0 : (pi Nat (pi Nat (Eq _ (L0 (add ^1 ^0)) (L0 (add ^0 ^1)))))"
        l1_cmd = f"LEARN L1 : (pi Nat (Eq _ (add ^0 N0) ^0)) := {_TB_ADD_ZERO_PF}"
        l2_cmd = f"LEARN L2 : (pi Nat (pi Nat (Eq _ (add ^1 (succ ^0)) (succ (add ^1 ^0))))) := {_TB_ADD_SUCC_PF}"
        gold = [
            "INTRO", "INTRO", "UNFOLD L0", "IND $0",
            l1_cmd, "RW (L1 $1)", "TRY ?6 := refl",
            "RW $3", l2_cmd, "RW (L2 $1 $2)", "TRY ?8 := refl",
            "QED",
        ]
        mistake = [
            "INTRO", "INTRO", "UNFOLD L0", "IND $0", "TRY ?4 := refl", "BACK ?3",
            l1_cmd, l2_cmd, "IND $0",
            "RW (L1 $1)", "TRY ?6 := refl",
            "RW $3", "RW (L2 $1 $2)", "TRY ?8 := refl",
            "QED",
        ]
        return TrackBProblemSpec("nat_comm_via_lemma", kind, [l0, goal], gold, [mistake])

    if kind == "nat_two_lemma_chain_unfold":
        # Strictly disjoint from `ood_double_unfold_nat` (which uses L0 := add ^0 N0, L1 := add (L0 ^0) k)
        submode = rng.choice(["mul_one_add", "mul_zero_add", "succ_add_zero"])
        k2 = rng.randint(1, 1023)
        k2s = fmt_nat(k2)
        if submode == "mul_one_add":
            l0 = "LEARN L0 : (-> Nat Nat) := (lam Nat (mul ^0 N1))"
            l1 = f"LEARN L1 : (-> Nat Nat) := (lam Nat (add (L0 ^0) {k2s}))"
            goal = f"GOAL ?0 : (pi Nat (Eq _ (L1 ^0) (add ^0 {k2s})))"
        elif submode == "mul_zero_add":
            k1 = rng.randint(1, 31)
            k1s = fmt_nat(k1)
            l0 = f"LEARN L0 : (-> Nat Nat) := (lam Nat (add (mul ^0 N0) {k1s}))"
            l1 = f"LEARN L1 : (-> Nat Nat) := (lam Nat (add (L0 ^0) {k2s}))"
            goal = f"GOAL ?0 : (pi Nat (Eq _ (L1 ^0) (add {k1s} {k2s})))"
        else:
            l0 = "LEARN L0 : (-> Nat Nat) := (lam Nat (succ (add ^0 N0)))"
            l1 = f"LEARN L1 : (-> Nat Nat) := (lam Nat (add (L0 ^0) {k2s}))"
            goal = f"GOAL ?0 : (pi Nat (Eq _ (L1 ^0) (succ (add ^0 {k2s}))))"
        gold = [
            "INTRO", "UNFOLD L1", "UNFOLD L0", "IND $0",
            "TRY ?4 := refl", "RW $2", "TRY ?6 := refl", "QED",
        ]
        mistake = [
            "INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "BACK ?1",
            "UNFOLD L1", "UNFOLD L0", "IND $0",
            "TRY ?4 := refl", "RW $2", "TRY ?6 := refl", "QED",
        ]
        return TrackBProblemSpec("nat_comm_via_lemma", kind, [l0, l1, goal], gold, [mistake])

    # nat_right_distrib_pad: k >= 1 inside 3rd arg (disjoint from Init.Data.Nat.right_distrib)
    k = rng.randint(1, 1023)
    ks = fmt_nat(k)
    c_expr = f"(add ^0 {ks})"
    c_ctx = f"(add $2 {ks})"
    goal = (
        f"GOAL ?0 : (pi Nat (pi Nat (pi Nat "
        f"(Eq _ (mul (add ^2 ^1) {c_expr}) (add (mul ^2 {c_expr}) (mul ^1 {c_expr}))))))"
    )
    l0_cmd = f"LEARN L0 : (pi Nat (pi Nat (pi Nat (Eq _ (add (add ^2 ^1) ^0) (add ^2 (add ^1 ^0)))))) := {_TB_ADD_ASSOC_PF}"
    gold = [
        "INTRO", "INTRO", "INTRO", "IND $0",
        "TRY ?4 := refl",
        "RW $4",
        l0_cmd,
        f"RW (L0 {c_ctx} (mul $3 {c_ctx}) (mul $1 {c_ctx}))",
        "TRY ?7 := refl",
        "QED",
    ]
    mistake = [
        "INTRO", "INTRO", "INTRO", "IND $1", "TRY ?4 := refl", "BACK ?3",
        "IND $0", "TRY ?4 := refl", "RW $4", l0_cmd,
        f"RW (L0 {c_ctx} (mul $3 {c_ctx}) (mul $1 {c_ctx}))", "TRY ?7 := refl", "QED",
    ]
    return TrackBProblemSpec("nat_comm_via_lemma", kind, [goal], gold, [mistake])


def _gen_list_map_fold_rev(rng: random.Random) -> TrackBProblemSpec:
    """Phase 6.3 family covering `map`, `fold`, `revAux` + mid-branch `LEARN L1`, and padded `Iff`/`Bool`
    (strictly disjoint from all 105 `LEAN_EXTENDED_TRANSFER_BENCHMARK` theorems).
    """
    kind = rng.choice([
        "list_len_map_pad",
        "list_map_concat_pad",
        "list_fold_concat_pad",
        "list_rev_rev_via_lemma",
        "list_z1_bank_compose",
        "prop_iff_bool_pad",
    ])

    if kind == "list_z1_bank_compose":
        # Phase 7.3: Zone-1 retrieved lemma composition on List/Nat/Bool with shuffled distractors
        from tracett_lm.data.lemma_bank import CORE_SEED_LEMMAS

        by_name = {l.name: l for l in CORE_SEED_LEMMAS}
        sub = rng.choice(["len_concat_comm_pad", "map_concat_len_pad", "bool_not_and_pad"])
        if sub == "len_concat_comm_pad":
            k = rng.randint(1, 511)
            ks = fmt_nat(k)
            needed = [by_name["list_len_concat"], by_name["nat_add_comm"]]
            distractors = rng.sample(
                [by_name["list_concat_nil"], by_name["list_concat_assoc"], by_name["list_len_map"]],
                k=2,
            )
            bank_slice = needed + distractors
            rng.shuffle(bank_slice)
            setup = []
            lname_of = {}
            for idx, lem in enumerate(bank_slice):
                ln = f"L{idx}"
                lname_of[lem.name] = ln
                setup.append(f"LEARN {ln} : {lem.prop_type} := {lem.proof_term}")
            setup.append(
                f"GOAL ?0 : (pi (List Nat) (pi (List Nat) "
                f"(Eq _ (add (len (concat ^1 ^0)) {ks}) (add (len (concat ^0 ^1)) {ks}))))"
            )
            llc = lname_of["list_len_concat"]
            nac = lname_of["nat_add_comm"]
            gold = [
                "INTRO", "INTRO",
                f"RW ({llc} $0 $1)",
                f"RW ({llc} $1 $0)",
                f"RW ({nac} (len $0) (len $1))",
                "TRY ?5 := refl",
                "QED",
            ]
            return TrackBProblemSpec("list_map_fold_rev", kind, setup, gold, [])
        if sub == "map_concat_len_pad":
            k = rng.randint(1, 511)
            ks = fmt_nat(k)
            needed = [by_name["list_len_map"], by_name["list_len_concat"]]
            distractors = rng.sample(
                [by_name["list_concat_nil"], by_name["list_concat_assoc"], by_name["list_map_concat"]],
                k=2,
            )
            bank_slice = needed + distractors
            rng.shuffle(bank_slice)
            setup = []
            lname_of = {}
            for idx, lem in enumerate(bank_slice):
                ln = f"L{idx}"
                lname_of[lem.name] = ln
                setup.append(f"LEARN {ln} : {lem.prop_type} := {lem.proof_term}")
            setup.append(
                f"GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (pi (List Nat) "
                f"(Eq _ (add (len (map ^2 (concat ^1 ^0))) {ks}) (add (add (len ^1) (len ^0)) {ks})))))"
            )
            llm = lname_of["list_len_map"]
            llc = lname_of["list_len_concat"]
            gold = [
                "INTRO", "INTRO", "INTRO",
                f"RW ({llm} $0 (concat $1 $2))",
                f"RW ({llc} $1 $2)",
                "TRY ?5 := refl",
                "QED",
            ]
            return TrackBProblemSpec("list_map_fold_rev", kind, setup, gold, [])
        # bool_not_and_pad
        k = rng.randint(1, 511)
        ks = fmt_nat(k)
        needed = [by_name["bool_not_not"], by_name["bool_and_true"]]
        distractors = [by_name["bool_or_false"], by_name["bool_or_true"]]
        bank_slice = needed + distractors
        rng.shuffle(bank_slice)
        setup = []
        lname_of = {}
        for idx, lem in enumerate(bank_slice):
            ln = f"L{idx}"
            lname_of[lem.name] = ln
            setup.append(f"LEARN {ln} : {lem.prop_type} := {lem.proof_term}")
        setup.append(
            f"GOAL ?0 : (pi Bool (Eq _ (ite (bnot (bnot (band ^0 true))) {ks} N0) (ite ^0 {ks} N0)))"
        )
        bnn = lname_of["bool_not_not"]
        bat = lname_of["bool_and_true"]
        gold = [
            "INTRO",
            f"RW ({bat} $0)",
            f"RW ({bnn} $0)",
            "TRY ?3 := refl",
            "QED",
        ]
        return TrackBProblemSpec("list_map_fold_rev", kind, setup, gold, [])

    if kind == "list_len_map_pad":
        k = rng.randint(1, 1023)
        ks = fmt_nat(k)
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (Eq _ (add (len (map ^1 ^0)) {ks}) (add (len ^0) {ks}))))"
        else:
            d = rng.randint(1, 2)
            goal = f"GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (Eq _ {_wrap_succ(f'(add (len (map ^1 ^0)) {ks})', d)} {_wrap_succ(f'(add (len ^0) {ks})', d)})))"
        gold = ["INTRO", "INTRO", "IND $1", "TRY ?3 := refl", "RW $4", "TRY ?5 := refl", "QED"]
        return TrackBProblemSpec("list_map_fold_rev", kind, [goal], gold, [])

    if kind == "list_map_concat_pad":
        c = rng.randint(0, 1023)
        cs = fmt_nat(c)
        goal = (
            f"GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (pi (List Nat) "
            f"(Eq _ (map ^2 (concat ^1 (cons {cs} ^0))) (concat (map ^2 ^1) (map ^2 (cons {cs} ^0)))))))"
        )
        gold = ["INTRO", "INTRO", "INTRO", "IND $1", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED"]
        mistake = [
            "INTRO", "INTRO", "INTRO", "IND $2", "TRY ?4 := refl", "BACK ?3",
            "IND $1", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED",
        ]
        return TrackBProblemSpec("list_map_fold_rev", kind, [goal], gold, [mistake])

    if kind == "list_fold_concat_pad":
        k = rng.randint(1, 1023)
        ks = fmt_nat(k)
        goal = (
            f"GOAL ?0 : (pi (-> Nat (-> Nat Nat)) (pi (List Nat) (pi (List Nat) (pi Nat "
            f"(Eq _ (add (fold ^3 ^0 (concat ^2 ^1)) {ks}) (add (fold ^3 (fold ^3 ^0 ^2) ^1) {ks}))))))"
        )
        gold = ["INTRO", "INTRO", "INTRO", "IND $1", "INTRO", "TRY ?6 := refl", "INTRO", "TRY ?7 := ($5 ($0 $6 $3))", "QED"]
        return TrackBProblemSpec("list_map_fold_rev", kind, [goal], gold, [])

    if kind == "list_rev_rev_via_lemma":
        c = rng.randint(0, 1023)
        cs = fmt_nat(c)
        l0 = f"LEARN L0 : {_TB_REV_AUX_TY} := {_TB_REV_AUX_DEF}"
        l1_cmd = f"LEARN L1 : {_TB_REV_REV_AUX_TY} := {_TB_REV_REV_AUX_PF}"
        if rng.random() < 0.5:
            goal = f"GOAL ?0 : (pi (List Nat) (Eq _ (cons {cs} (L0 (L0 ^0 (nil Nat)) (nil Nat))) (cons {cs} ^0)))"
        else:
            goal = (
                f"GOAL ?0 : (pi (List Nat) (Eq _ "
                f"(concat (L0 (L0 ^0 (nil Nat)) (nil Nat)) (cons {cs} (nil Nat))) "
                f"(concat ^0 (cons {cs} (nil Nat)))))"
            )
        gold = ["INTRO", l1_cmd, "RW (L1 $0 (nil Nat))", "TRY ?2 := refl", "QED"]
        mistake = [
            "INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "BACK ?1",
            l1_cmd, "RW (L1 $0 (nil Nat))", "TRY ?2 := refl", "QED",
        ]
        return TrackBProblemSpec("list_map_fold_rev", kind, [l0, goal], gold, [mistake])

    # prop_iff_bool_pad: padded Iff symmetry/transitivity or Bool 2-var identity with distractor
    if rng.random() < 0.55:
        n_vars = rng.randint(3, 5)
        a_i, b_i = rng.sample(range(n_vars), 2)
        c_i = next(i for i in range(n_vars) if i not in (a_i, b_i))
        a, b, c = f"^{n_vars - 1 - a_i}", f"^{n_vars - 1 - b_i}", f"^{n_vars - 1 - c_i}"
        prems = [c, f"(Iff {a} {b})"]
        goal = f"GOAL ?0 : {_wrap_pi_props(n_vars, _wrap_arrows(prems, f'(Iff {b} {a})'))}"
        n_intros = n_vars + 2
        iff_ctx = n_vars + 1
        gold = ["INTRO"] * n_intros + [f"TRY ?{n_intros} := (pair (snd ${iff_ctx}) (fst ${iff_ctx}))", "QED"]
        return TrackBProblemSpec("list_map_fold_rev", kind, [goal], gold, [])
    else:
        k = rng.randint(1, 1023)
        ks = fmt_nat(k)
        op = rng.choice(["band", "bor"])
        if op == "band":
            goal = f"GOAL ?0 : (pi Bool (Eq _ (ite (band ^0 true) {ks} N0) (ite ^0 {ks} N0)))"
        else:
            goal = f"GOAL ?0 : (pi Bool (Eq _ (ite (bor ^0 false) {ks} N0) (ite ^0 {ks} N0)))"
        gold = ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"]
        return TrackBProblemSpec("list_map_fold_rev", kind, [goal], gold, [])


def _gen_int_algebra_smt(rng: random.Random) -> TrackBProblemSpec:
    """Phase 7.3 family: pure `Int` linear / ring / inequality / discrimination goals solved via
    `INTRO* -> CALL ?h := O_SMT -> QED` (with optional diagnostic `FAIL E_TEST WIT` recovery),
    strictly distinct from `miniF2F.Algebra` via the canonical eval firewall.
    """
    kind = rng.choice([
        "int_linear_distrib",
        "int_add_sub_cancel",
        "int_le_trans_shift",
        "int_lt_add_mono",
        "int_not_eq_offset",
        "int_mul_comm_offset",
    ])

    if kind == "int_linear_distrib":
        c = rng.randint(2, 31)
        k = rng.randint(-30, 30)
        cs, ks = fmt_int(c), fmt_int(k)
        goal = (
            f"GOAL ?0 : (pi Int (pi Int (Eq _ "
            f"(add (mul {cs} (add ^1 ^0)) {ks}) "
            f"(add (add (mul {cs} ^1) (mul {cs} ^0)) {ks}))))"
        )
        gold = ["INTRO", "INTRO", "CALL ?2 := O_SMT", "QED"]
        bad_prop = (
            f"(pi Int (pi Int (Eq _ (add (mul {cs} (add ^1 ^0)) {ks}) "
            f"(add (add (mul {cs} ^1) ^0) {ks}))))"
        )
        mistake = ["INTRO", "INTRO", f"CALL _ := O_SMT {bad_prop}", "CALL ?2 := O_SMT", "QED"]
        return TrackBProblemSpec("int_algebra_smt", kind, [goal], gold, [mistake])

    if kind == "int_add_sub_cancel":
        c1 = rng.randint(1, 50)
        c2 = rng.randint(1, 50)
        diff = c1 - c2
        goal = (
            f"GOAL ?0 : (pi Int (pi Int (Eq _ "
            f"(sub (add (add ^1 ^0) {fmt_int(c1)}) (add ^0 {fmt_int(c2)})) "
            f"(add ^1 {fmt_int(diff)}))))"
        )
        gold = ["INTRO", "INTRO", "CALL ?2 := O_SMT", "QED"]
        bad_prop = f"(pi Int (pi Int (Eq _ (sub (add ^1 {fmt_int(c1)}) {fmt_int(c2)}) (add ^1 {fmt_int(c1 + c2)}))))"
        mistake = ["INTRO", "INTRO", f"CALL _ := O_SMT {bad_prop}", "CALL ?2 := O_SMT", "QED"]
        return TrackBProblemSpec("int_algebra_smt", kind, [goal], gold, [mistake])

    if kind == "int_le_trans_shift":
        k1 = rng.randint(-20, 20)
        k2 = k1 + rng.randint(0, 25)
        goal = (
            f"GOAL ?0 : (pi Int (pi Int (pi Int "
            f"(-> (Le ^2 ^1) (-> (Le ^1 ^0) (Le (add ^2 {fmt_int(k1)}) (add ^0 {fmt_int(k2)})))))))"
        )
        gold = ["INTRO", "INTRO", "INTRO", "INTRO", "INTRO", "CALL ?5 := O_SMT", "QED"]
        bad_prop = f"(pi Int (pi Int (-> (Le ^1 ^0) (Le (add ^1 {fmt_int(k2 + 1)}) (add ^0 {fmt_int(k1)})))))"
        mistake = ["INTRO", "INTRO", "INTRO", "INTRO", "INTRO", f"CALL _ := O_SMT {bad_prop}", "CALL ?5 := O_SMT", "QED"]
        return TrackBProblemSpec("int_algebra_smt", kind, [goal], gold, [mistake])

    if kind == "int_lt_add_mono":
        c = rng.randint(1, 25)
        d = rng.randint(1, 25)
        goal = (
            f"GOAL ?0 : (pi Int (pi Int "
            f"(-> (Lt ^1 ^0) (Lt (add ^1 {fmt_int(c)}) (add ^0 {fmt_int(c + d)})))))"
        )
        gold = ["INTRO", "INTRO", "INTRO", "CALL ?3 := O_SMT", "QED"]
        return TrackBProblemSpec("int_algebra_smt", kind, [goal], gold, [])

    if kind == "int_not_eq_offset":
        c1 = rng.randint(-30, 30)
        delta = rng.randint(1, 25)
        c2 = c1 + delta
        goal = (
            f"GOAL ?0 : (pi Int (Not (Eq _ (add ^0 {fmt_int(c1)}) (add ^0 {fmt_int(c2)}))))"
        )
        gold = ["INTRO", "INTRO", "CALL ?2 := O_SMT", "QED"]
        return TrackBProblemSpec("int_algebra_smt", kind, [goal], gold, [])

    # int_mul_comm_offset
    k = rng.randint(-40, 40)
    ks = fmt_int(k)
    goal = (
        f"GOAL ?0 : (pi Int (pi Int (Eq _ (add (mul ^1 ^0) {ks}) (add (mul ^0 ^1) {ks}))))"
    )
    gold = ["INTRO", "INTRO", "CALL ?2 := O_SMT", "QED"]
    return TrackBProblemSpec("int_algebra_smt", kind, [goal], gold, [])


def sample_track_b_problem(family: str, rng: random.Random) -> TrackBProblemSpec:
    if family == "prop_logic":
        return _gen_prop_logic(rng)
    if family == "nat_induction":
        return _gen_nat_induction(rng)
    if family == "list_induction":
        return _gen_list_induction(rng)
    if family == "reach_invariants":
        return _gen_reach_invariants(rng)
    if family == "nat_comm_via_lemma":
        return _gen_nat_comm_via_lemma(rng)
    if family == "list_map_fold_rev":
        return _gen_list_map_fold_rev(rng)
    if family == "int_algebra_smt":
        return _gen_int_algebra_smt(rng)
    raise ValueError(f"Unknown Track-B family: {family!r}")


def build_track_b_trace(
    spec: TrackBProblemSpec,
    rng: random.Random,
    *,
    with_mistake: bool = True,
) -> list[str]:
    if with_mistake and spec.mistake_traces:
        solver_cmds = list(rng.choice(spec.mistake_traces))
    else:
        solver_cmds = list(spec.gold_cmds)
    return list(spec.setup_cmds) + solver_cmds


# ============================================================================
# Disjoint Dataset & Shard Generation (Parallelized over Warm Lean Worker Pool)
# ============================================================================

def _weighted_split_counts(total: int, weights: Sequence[float]) -> list[int]:
    if total <= 0:
        return [0] * len(weights)
    w_sum = sum(weights)
    raw = [total * w / w_sum for w in weights]
    out = [int(x) for x in raw]
    rem = total - sum(out)
    order = sorted(range(len(weights)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in order[:rem]:
        out[i] += 1
    return out


def _sample_unique_track_b_specs(
    n_train: int,
    n_val: int,
    n_eval: int,
    rng: random.Random,
    *,
    families: Sequence[str] = TRACK_B_FAMILIES,
    family_weights: Sequence[float] | None = None,
    exclude_keys: set[tuple[str, ...]] | None = None,
) -> tuple[list[TrackBProblemSpec], list[TrackBProblemSpec], list[TrackBProblemSpec]]:
    if family_weights is not None:
        tr_counts = _weighted_split_counts(n_train, family_weights)
        va_counts = _weighted_split_counts(n_val, family_weights)
        ev_counts = _weighted_split_counts(n_eval, family_weights)
    else:
        tr_counts = _split_counts(n_train, len(families))
        va_counts = _split_counts(n_val, len(families))
        ev_counts = _split_counts(n_eval, len(families))

    seen: set[tuple[str, ...]] = set(exclude_keys or ())
    train_specs: list[TrackBProblemSpec] = []
    val_specs: list[TrackBProblemSpec] = []
    eval_specs: list[TrackBProblemSpec] = []

    for fam, n_tr, n_va, n_ev in zip(families, tr_counts, va_counts, ev_counts):
        needed = n_tr + n_va + n_ev
        fam_specs: list[TrackBProblemSpec] = []
        attempts = 0
        max_attempts = max(2000, needed * 60)
        while len(fam_specs) < needed:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Could only sample {len(fam_specs)}/{needed} unique Track-B problems for {fam!r}"
                )
            spec = sample_track_b_problem(fam, rng)
            if spec.problem_key in seen:
                continue
            seen.add(spec.problem_key)
            fam_specs.append(spec)
        rng.shuffle(fam_specs)
        train_specs.extend(fam_specs[:n_tr])
        val_specs.extend(fam_specs[n_tr : n_tr + n_va])
        eval_specs.extend(fam_specs[n_tr + n_va : needed])

    rng.shuffle(train_specs)
    rng.shuffle(val_specs)
    rng.shuffle(eval_specs)
    return train_specs, val_specs, eval_specs


def _write_track_b_shard(
    out_path: Path,
    split_name: str,
    specs: Sequence[TrackBProblemSpec],
    rng: random.Random,
    *,
    seed: int,
    mistake_prob: float,
    rolled_back_weight: float,
    trace_format: str = "three_zone",
    wit_policy: str = "all",
    workers: int = 4,
) -> dict[str, Any]:
    # Pre-sample trace command lists deterministically on main thread
    jobs: list[tuple[TrackBProblemSpec, list[str]]] = []
    for spec in specs:
        with_mistake = rng.random() < mistake_prob
        cmds = build_track_b_trace(spec, rng, with_mistake=with_mistake)
        jobs.append((spec, cmds))

    def _extract_one(item: tuple[TrackBProblemSpec, list[str]]) -> tuple[str, bool, list[tuple[list[int], list[float]]]]:
        spec, cmds = item
        segs = extract_sft_segments(
            cmds,
            rolled_back_weight=rolled_back_weight,
            trace_format=trace_format,
            backend="lean",
            wit_policy=wit_policy,
        )
        has_back_or_fail = any(c.startswith("BACK ") or c.startswith("CALL _ :=") for c in cmds)
        return spec.family, has_back_or_fail, segs

    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_extract_one, jobs))
    else:
        results = [_extract_one(j) for j in jobs]

    all_tokens: list[int] = []
    all_weights: list[float] = []
    offsets: list[int] = [0]
    family_counts: dict[str, int] = {}
    num_mistake_traces = 0

    for fam, has_mistake, segs in results:
        family_counts[fam] = family_counts.get(fam, 0) + 1
        if has_mistake:
            num_mistake_traces += 1
        for seg_toks, seg_wts in segs:
            all_tokens.extend(seg_toks)
            all_weights.extend(seg_wts)
            offsets.append(len(all_tokens))

    tok_t = torch.tensor(all_tokens, dtype=torch.uint8)
    wt_t = torch.tensor(all_weights, dtype=torch.float32)
    off_t = torch.tensor(offsets, dtype=torch.int64)
    meta = {
        "split": split_name,
        "backend": "lean",
        "trace_format": trace_format,
        "wit_policy": wit_policy,
        "num_problems": len(specs),
        "num_segments": len(offsets) - 1,
        "num_mistake_traces": num_mistake_traces,
        "num_tokens": len(all_tokens),
        "positive_weight_tokens": int((wt_t > 0.0).sum().item()),
        "seed": seed,
        "mistake_prob": mistake_prob,
        "rolled_back_weight": rolled_back_weight,
        "family_counts": family_counts,
        "vocab_size": tracett_core.VOCAB_SIZE,
        "used_vocab_size": tracett_core.USED_VOCAB_SIZE,
    }
    torch.save(
        {
            "tokens": tok_t,
            "weights": wt_t,
            "segment_offsets": off_t,
            "meta": meta,
        },
        out_path,
    )
    return meta


def generate_track_b_dataset(
    out_dir: str | Path,
    n_train: int,
    n_val: int,
    n_eval: int,
    *,
    n_ood_eval: int = 180,
    seed: int = 503,
    mistake_prob: float = 0.50,
    rolled_back_weight: float = 0.0,
    trace_format: str = "three_zone",
    wit_policy: str = "all",
    workers: int = 4,
    include_v2_families: bool = False,
    include_v3_families: bool = False,
    exclude_eval_paths: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Generate strictly disjoint Track-B `train.pt`, `val.pt`, `eval_problems.jsonl`, and `ood_eval_problems.jsonl`."""
    if trace_format not in TRACE_FORMATS:
        raise ValueError(f"Unknown trace_format: {trace_format!r}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys

    exclude_keys: set[tuple[str, ...]] = {
        tuple(k.split("\n"))
        for k in load_all_eval_exclusion_keys(
            extra_jsonl_paths=exclude_eval_paths,
            include_default_jsonls=False,
        )
    }

    if include_v3_families:
        families = TRACK_B_V3_FAMILIES
        fam_weights: tuple[float, ...] | None = (5.0, 5.0, 5.0, 4.0, 2.5, 2.5, 2.0)
    elif include_v2_families:
        families = TRACK_B_V2_FAMILIES
        fam_weights = (5.0, 5.0, 5.0, 5.0, 2.0, 2.0)
    else:
        families = TRACK_B_FAMILIES
        fam_weights = None
    train_specs, val_specs, eval_specs = _sample_unique_track_b_specs(
        n_train, n_val, n_eval, rng, families=families, family_weights=fam_weights, exclude_keys=exclude_keys
    )
    tr_keys = {s.problem_key for s in train_specs}
    va_keys = {s.problem_key for s in val_specs}
    ev_keys = {s.problem_key for s in eval_specs}
    assert tr_keys.isdisjoint(va_keys), "Track-B train/val overlap!"
    assert tr_keys.isdisjoint(ev_keys), "Track-B train/eval overlap!"
    assert va_keys.isdisjoint(ev_keys), "Track-B val/eval overlap!"
    assert tr_keys.isdisjoint(exclude_keys), "Track-B train/excluded overlap!"
    assert va_keys.isdisjoint(exclude_keys), "Track-B val/excluded overlap!"

    train_meta = _write_track_b_shard(
        out_path / "train.pt",
        "train",
        train_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        trace_format=trace_format,
        wit_policy=wit_policy,
        workers=workers,
    )
    val_meta = _write_track_b_shard(
        out_path / "val.pt",
        "val",
        val_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        trace_format=trace_format,
        wit_policy=wit_policy,
        workers=workers,
    )

    def _verify_spec(spec: TrackBProblemSpec) -> TrackBProblemSpec:
        extract_sft_segments(spec.setup_cmds + spec.gold_cmds, rolled_back_weight=0.0, backend="lean")
        return spec

    if workers > 1 and len(eval_specs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_verify_spec, eval_specs))
    else:
        for s in eval_specs:
            _verify_spec(s)

    eval_path = out_path / "eval_problems.jsonl"
    eval_counts: dict[str, int] = {f: 0 for f in families}
    with eval_path.open("w", encoding="utf-8") as fh:
        for idx, spec in enumerate(eval_specs):
            row = {
                "id": f"tb_eval_{idx:04d}",
                "family": spec.family,
                "template": spec.template,
                "backend": "lean",
                "setup_cmds": spec.setup_cmds,
                "gold_cmds": spec.gold_cmds,
            }
            fh.write(json.dumps(row) + "\n")
            eval_counts[spec.family] += 1

    result: dict[str, Any] = {
        "out_dir": str(out_path),
        "backend": "lean",
        "train": train_meta,
        "val": val_meta,
        "eval": {"num_problems": len(eval_specs), "family_counts": eval_counts, "path": str(eval_path)},
    }

    if n_ood_eval > 0:
        ood_rng = random.Random(seed + 1000)
        per_tpl = _split_counts(n_ood_eval, len(TRACK_B_OOD_TEMPLATES))
        used_keys = tr_keys | va_keys | ev_keys
        ood_specs: list[TrackBProblemSpec] = []
        for tpl, cnt in zip(TRACK_B_OOD_TEMPLATES, per_tpl):
            got = 0
            attempts = 0
            while got < cnt:
                attempts += 1
                if attempts > max(2000, cnt * 60):
                    raise RuntimeError(f"Could only sample {got}/{cnt} unique OOD problems for {tpl}")
                sp = sample_track_b_ood_problem(ood_rng, tpl)
                if sp.problem_key in used_keys:
                    continue
                used_keys.add(sp.problem_key)
                ood_specs.append(sp)
                got += 1
        ood_rng.shuffle(ood_specs)
        if workers > 1 and len(ood_specs) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_verify_spec, ood_specs))
        else:
            for s in ood_specs:
                _verify_spec(s)

        ood_path = out_path / "ood_eval_problems.jsonl"
        ood_counts: dict[str, int] = {k: 0 for k in TRACK_B_OOD_TEMPLATES}
        with ood_path.open("w", encoding="utf-8") as fh:
            for idx, spec in enumerate(ood_specs):
                row = {
                    "id": f"tb_ood_{idx:04d}",
                    "family": spec.family,
                    "template": spec.template,
                    "backend": "lean",
                    "setup_cmds": spec.setup_cmds,
                    "gold_cmds": spec.gold_cmds,
                }
                fh.write(json.dumps(row) + "\n")
                ood_counts[spec.family] += 1
        result["ood_eval"] = {
            "num_problems": len(ood_specs),
            "family_counts": ood_counts,
            "path": str(ood_path),
        }

    return result


# ============================================================================
# Track-B Forced Multi-Failure Recovery Builder (for Hybrid WIT & Depth Ablation)
# ============================================================================

def build_track_b_forced_recovery_problems(
    eval_problems: Sequence[dict[str, Any]],
    *,
    n_failures: int = 1,
    max_per_family: int = 25,
) -> list[dict[str, Any]]:
    """Build Track-B problems pre-loaded with `n_failures` distinct kernel-verified failed
    attempts + `BACK` (or diagnostic `FAIL E_TEST WIT` cycles on `reach_invariants`) so we can
    measure `WitPolicy` (`all` vs. `latest_1` vs. `none`) and depth scaling cleanly.
    """
    out: list[dict[str, Any]] = []
    fam_counts: dict[str, int] = {}

    for prob in eval_problems:
        fam = prob["family"]
        if fam_counts.get(fam, 0) >= max_per_family:
            continue
        setup = list(prob["setup_cmds"])
        gold = list(prob["gold_cmds"])

        # Build `n_failures` kernel-verified mistake cycles appropriate for this problem
        prefix: list[str] = []
        try:
            sess = make_session(setup, backend="lean", max_turns=128)
        except ValueError:
            continue

        # Advance leading INTROs to reach the decision hole
        intro_count = 0
        for c in gold:
            if c == "INTRO":
                if sess.step_str(c).startswith("FAIL"):
                    break
                prefix.append(c)
                intro_count += 1
            else:
                break
        if sess.focus is None:
            continue
        decision_hole = sess.focus

        # Generate up to `n_failures` distinct failing attempts that produce real BAN/WITs
        injected = 0
        if fam == "reach_invariants":
            # Distinct buggy inductive-step SMT checks (each produces FAIL E_TEST WIT [...])
            # plus distinct `BACK`-able wrong `TRY`s? In reach_invariants, `CALL _ := O_SMT <bad>`
            # directly emits `FAIL E_TEST WIT [ ^1 := ... ; ^0 := ... ; ]`!
            # Use `n_failures` distinct wrong lower bounds to accumulate `WIT`s in Zone 3.
            for k_idx in range(n_failures):
                bad_b = 50 + k_idx * 7
                bad_prop = (
                    f"(pi Int (pi Int (-> (Eq _ ^1 {fmt_int(bad_b)}) "
                    f"(-> (L0 ^1 ^0) (Eq _ ^0 {fmt_int(bad_b)})))))"
                )
                cmd = f"CALL _ := O_SMT {bad_prop}"
                rep = sess.step_str(cmd)
                if rep.startswith("FAIL E_TEST WIT"):
                    prefix.append(cmd)
                    injected += 1
        elif fam in ("nat_induction", "list_induction"):
            # Try distinct wrong tactic moves that commit then fail -> BACK ?decision_hole
            # Candidate 1: premature `IND $0` before `UNFOLD L0` (if L0 present), or wrong `$j` IND!
            cand_rounds: list[list[str]] = []
            if any(c.startswith("UNFOLD L0") for c in gold):
                cand_rounds.append(["IND $0", f"TRY ?{decision_hole + 1} := refl", "RW $2", f"BACK ?{decision_hole}"])
            # Wrong-variable IND rounds (any `$j` in `0..intro_count-1` not matching gold IND)
            gold_ind = next((c for c in gold if c.startswith("IND $")), None)
            for j in range(intro_count):
                ind_cmd = f"IND ${j}"
                if ind_cmd != gold_ind:
                    cand_rounds.append([ind_cmd, f"TRY ?{decision_hole + 1} := refl", f"BACK ?{decision_hole}"])
            # Also try `UNFOLD L0` twice or `IND` followed by bad `RW` if we need more depth
            for r_cmds in cand_rounds:
                if injected >= n_failures:
                    break
                # Test round on shadow session
                sh = replay_session(setup, prefix, backend="lean", max_turns=128, check_setup=False)
                r_ok = True
                saw_fail = False
                saw_ban = False
                for rc in r_cmds:
                    rep = sh.step_str(rc)
                    if rep.startswith("FAIL"):
                        saw_fail = True
                    elif rep.startswith("BAN"):
                        saw_ban = True
                    elif not rep.startswith("OK"):
                        r_ok = False
                        break
                if r_ok and saw_fail and saw_ban and sh.focus == decision_hole:
                    for rc in r_cmds:
                        sess.step_str(rc)
                    prefix.extend(r_cmds)
                    injected += 1
        else:
            # prop_logic: try wrong branch injection or wrong `IND` then `BACK ?decision_hole`
            gold_ind = next((c for c in gold if c.startswith("IND $")), None)
            if gold_ind is not None:
                # Commit IND, fail TRY on first child with wrong atom, BACK ?decision_hole
                sh = replay_session(setup, prefix, backend="lean", max_turns=128, check_setup=False)
                if sh.step_str(gold_ind).startswith("OK") and sh.focus is not None:
                    h_ch = sh.focus
                    for bad_try in (f"TRY ?{h_ch} := (inl $0)", f"TRY ?{h_ch} := (inr $0)", f"TRY ?{h_ch} := refl"):
                        if injected >= n_failures:
                            break
                        sh2 = replay_session(setup, prefix, backend="lean", max_turns=128, check_setup=False)
                        r1 = sh2.step_str(gold_ind)
                        r2 = sh2.step_str(bad_try)
                        r3 = sh2.step_str(f"BACK ?{decision_hole}")
                        if r1.startswith("OK") and r2.startswith("FAIL") and r3.startswith("BAN") and sh2.focus == decision_hole:
                            for rc in (gold_ind, bad_try, f"BACK ?{decision_hole}"):
                                sess.step_str(rc)
                            prefix.extend([gold_ind, bad_try, f"BACK ?{decision_hole}"])
                            injected += 1

        if injected == n_failures and not sess.terminated:
            out.append({
                "id": f"{prob['id']}_k{n_failures}",
                "family": fam,
                "backend": "lean",
                "setup_cmds": setup,
                "forced_prefix_cmds": prefix,
                "gold_cmds": gold,
                "n_failures": n_failures,
            })
            fam_counts[fam] = fam_counts.get(fam, 0) + 1

    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Generate TraceTT Milestone 5 Track-B (Lean 4) SFT shards & held-out ID/OOD eval sets."
    )
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--n-train", type=int, default=12000)
    p.add_argument("--n-val", type=int, default=600)
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--n-ood-eval", type=int, default=180)
    p.add_argument("--seed", type=int, default=503)
    p.add_argument("--mistake-prob", type=float, default=0.50)
    p.add_argument("--rolled-back-weight", type=float, default=0.0)
    p.add_argument("--trace-format", type=str, default="three_zone", choices=list(TRACE_FORMATS))
    p.add_argument("--wit-policy", type=str, default="all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--include-v2-families", action="store_true")
    p.add_argument("--include-v3-families", action="store_true")
    p.add_argument("--exclude-eval", action="append", default=[])
    args = p.parse_args(argv)
    summary = generate_track_b_dataset(
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_eval=args.n_eval,
        n_ood_eval=args.n_ood_eval,
        seed=args.seed,
        mistake_prob=args.mistake_prob,
        rolled_back_weight=args.rolled_back_weight,
        trace_format=args.trace_format,
        wit_policy=args.wit_policy,
        workers=args.workers,
        include_v2_families=args.include_v2_families,
        include_v3_families=args.include_v3_families,
        exclude_eval_paths=args.exclude_eval or None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
