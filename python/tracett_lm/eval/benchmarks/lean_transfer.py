"""Curated Real Lean 4 `Init.Core` / `Init.Data.Nat` / `Init.Data.List` & Invariant Transfer Benchmark.

Translates 30 canonical named theorems from Lean 4's core standard library
(`Init.Core`, `Init.Data.Nat`, `Init.Data.List`, plus guarded `StepRel`/`Inv` safety
theorems) faithfully into TraceTT v11 syntax, each verified end-to-end by
`tracett_core.Session(backend="lean")`.

Used in Milestone 5 Phase 5.4 (Experiment 10) to measure real-world theorem-proving
transfer head-to-head between Stage-1 SFT (`sft_track_b_plain_12l_256d.pt`) and
Stage-2 Sign-Aware GRPO (`grpo_track_b_plain_12l_256d.pt`).
"""

from __future__ import annotations

from typing import Any
import tracett_core

from tracett_lm.session import make_session
from tracett_lm.tokens import NEWLINE_ID

LEAN_INIT_TRANSFER_BENCHMARK: list[dict[str, Any]] = [
    # ------------------------------------------------------------------
    # 1. Init.Core Propositional Logic (10 named Lean 4 core theorems)
    # ------------------------------------------------------------------
    {
        "id": "Init.Core.Or.comm",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "TRY ?4 := (inr $3)", "TRY ?5 := (inl $3)", "QED"],
    },
    {
        "id": "Init.Core.And.comm",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (And ^1 ^0) (And ^0 ^1))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "TRY ?4 := (pair $4 $3)", "QED"],
    },
    {
        "id": "Init.Core.Or.assoc_lr",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (-> (Or (Or ^2 ^1) ^0) (Or ^2 (Or ^1 ^0))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $3", "IND $4",
            "TRY ?7 := (inl $5)",
            "TRY ?8 := (inr (inl $5))",
            "TRY ?6 := (inr (inr $4))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.Or.assoc_rl",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (-> (Or ^2 (Or ^1 ^0)) (Or (Or ^2 ^1) ^0)))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $3",
            "TRY ?5 := (inl (inl $4))",
            "IND $4",
            "TRY ?7 := (inl (inr $5))",
            "TRY ?8 := (inr $5)",
            "QED",
        ],
    },
    {
        "id": "Init.Core.And.assoc_lr",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (-> (And (And ^2 ^1) ^0) (And ^2 (And ^1 ^0))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $3", "IND $4",
            "TRY ?6 := (pair $6 (pair $7 $5))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.And.left_distrib_or",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (-> (And ^2 (Or ^1 ^0)) (Or (And ^2 ^1) (And ^2 ^0))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $3", "IND $5",
            "TRY ?6 := (inl (pair $4 $6))",
            "TRY ?7 := (inr (pair $4 $6))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.Or.left_distrib_and",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (-> (Or (And ^2 ^1) (And ^2 ^0)) (And ^2 (Or ^1 ^0))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $3",
            "IND $4", "TRY ?7 := (pair $5 (inl $6))",
            "IND $4", "TRY ?8 := (pair $5 (inr $6))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.Or.resolve_left",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (-> (Not ^1) ^0))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $2",
            "TRY ?5 := (absurd _ ($3 $4))",
            "TRY ?6 := $4",
            "QED",
        ],
    },
    {
        "id": "Init.Core.mt_contrapositive",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (-> ^1 ^0) (-> (Not ^0) (Not ^1)))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO", "INTRO",
            "TRY ?5 := ($3 ($2 $4))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.Classical.contrapositive",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (-> (Not ^0) (Not ^1)) (-> ^1 ^0))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "TRY ?4 := (dne (lam (Not $1) ($2 ^0 $3)))",
            "QED",
        ],
    },
    # ------------------------------------------------------------------
    # 2. Init.Data.Nat (8 named Lean 4 Nat theorems)
    # ------------------------------------------------------------------
    {
        "id": "Init.Data.Nat.zero_add",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (add N0 ^0) ^0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.add_zero",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (add ^0 N0) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "TRY ?4 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.add_assoc",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (pi Nat (Eq _ (add (add ^2 ^1) ^0) (add ^2 (add ^1 ^0))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := refl", "RW $4", "TRY ?6 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.zero_mul",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (mul N0 ^0) N0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.mul_zero",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (mul ^0 N0) N0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "TRY ?4 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.mul_one",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (mul ^0 N1) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "TRY ?4 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.succ_inj",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (succ ^1) (succ ^0)) (Eq _ ^1 ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "TRY ?4 := $3", "QED"],
    },
    {
        "id": "Init.Data.Nat.succ_add_ne_zero",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (add (succ ^1) ^0) N0) (Eq _ ^1 N0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "QED"],
    },
    # ------------------------------------------------------------------
    # 3. Init.Data.List (8 named Lean 4 List theorems)
    # ------------------------------------------------------------------
    {
        "id": "Init.Data.List.nil_append",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (Eq _ (concat (nil Nat) ^0) ^0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.append_nil",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (Eq _ (concat ^0 (nil Nat)) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $3", "TRY ?4 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.append_assoc",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (pi (List Nat) (pi (List Nat) (Eq _ (concat (concat ^2 ^1) ^0) (concat ^2 (concat ^1 ^0))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.length_append",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (pi (List Nat) (Eq _ (len (concat ^1 ^0)) (add (len ^1) (len ^0)))))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $0", "TRY ?3 := refl", "RW $4", "TRY ?5 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.append_eq_nil_left",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (pi (List Nat) (-> (Eq _ (concat ^1 ^0) (nil Nat)) (Eq _ ^1 (nil Nat)))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := refl", "IND $6", "QED"],
    },
    {
        "id": "Init.Data.List.append_eq_nil_right",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (pi (List Nat) (-> (Eq _ (concat ^1 ^0) (nil Nat)) (Eq _ ^0 (nil Nat)))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := $3", "IND $6", "QED"],
    },
    {
        "id": "Init.Data.List.cons_inj_head",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (pi (List Nat) (pi (List Nat) (-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ ^3 ^2))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "INTRO", "INTRO", "IND $4", "TRY ?6 := $5", "QED"],
    },
    {
        "id": "Init.Data.List.cons_ne_nil",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi (List Nat) (-> (Eq _ (cons ^1 ^0) (nil Nat)) (Eq _ ^0 (nil Nat)))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "QED"],
    },
    # ------------------------------------------------------------------
    # 4. State-Space Safety Invariants (4 classic transition-system proofs)
    # ------------------------------------------------------------------
    {
        "id": "StateSpace.Counter.nonneg_inc_reset",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (Eq _ ^0 (add ^1 (int N1))) (Eq _ ^0 (int N0)))))",
            "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
    {
        "id": "StateSpace.Counter.bounded_dec_clamp",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (And (Lt (int N0) ^1) (Eq _ ^0 (sub ^1 (int N1)))) (Eq _ ^0 (int N5)))))",
            "GOAL ?0 : (Inv _ L0 (int N5) (lam Int (And (Le (int N0) ^0) (Le ^0 (int N5)))))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (And (Le (int N0) ^0) (Le ^0 (int N5)))) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
    {
        "id": "StateSpace.Counter.upper_bound_dec",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (Eq _ ^0 (sub ^1 (int N2))) (Eq _ ^0 (int N4)))))",
            "GOAL ?0 : (Inv _ L0 (int N4) (lam Int (Le ^0 (int N6))))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (Le ^0 (int N6))) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
    {
        "id": "StateSpace.Toggle.three_mode_range",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (Eq _ ^0 (int N0)) (Or (Eq _ ^0 (int N1)) (Eq _ ^0 (int N2))))))",
            "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (And (Le (int N0) ^0) (Le ^0 (int N2)))))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (And (Le (int N0) ^0) (Le ^0 (int N2)))) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
]


def verify_lean_transfer_benchmark() -> dict[str, int]:
    """Replay every theorem's gold proof in Lean 4, asserting 100% mask legality & kernel QED."""
    counts: dict[str, int] = {}
    for item in LEAN_INIT_TRANSFER_BENCHMARK:
        sess = make_session(backend="lean", max_turns=64)
        for cmd in item["setup_cmds"] + item["gold_cmds"]:
            toks = list(tracett_core.py_tokenize(cmd))
            prefix: list[int] = []
            for t in toks:
                m = sess.logit_mask(prefix)
                assert m[t], f"{item['id']}: mask blocked token {t} in {cmd!r}"
                prefix.append(t)
            assert sess.logit_mask(prefix)[NEWLINE_ID], f"{item['id']}: mask blocked NL in {cmd!r}"
            rep = sess.step_str(cmd)
            assert not rep.startswith("FAIL"), f"{item['id']}: {cmd!r} failed -> {rep!r}"
        assert sess.succeeded, f"{item['id']}: did not reach QED"
        if item["family"] != "StateSpace.Inv":
            assert sess.tracked_axiom_count == 0, f"{item['id']}: non-zero tracked axioms"
        counts[item["family"]] = counts.get(item["family"], 0) + 1
    return counts


# ============================================================================
# Phase 6.3 Expanded External Benchmark (`105` Real Lean 4 + miniF2F Theorems)
# ============================================================================

_ADD_ZERO_PF = (
    "(lam Nat (elim (lam Nat (Eq _ (add ^0 N0) ^0)) ^0 refl "
    "(lam Nat (lam (Eq _ (add ^0 N0) ^0) (cong (lam Nat (succ ^0)) ^0)))))"
)
_ADD_SUCC_PF = (
    "(lam Nat (lam Nat (elim (lam Nat (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1)))) ^1 refl "
    "(lam Nat (lam (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1))) (cong (lam Nat (succ ^0)) ^0))))))"
)
_ADD_ASSOC_PF = (
    "(lam Nat (lam Nat (lam Nat (elim (lam Nat (Eq _ (add (add ^0 ^2) ^1) (add ^0 (add ^2 ^1)))) ^2 refl "
    "(lam Nat (lam (Eq _ (add (add ^0 ^2) ^1) (add ^0 (add ^2 ^1))) (cong (lam Nat (succ ^0)) ^0)))))))"
)
_REV_AUX_TY = "(-> (List Nat) (-> (List Nat) (List Nat)))"
_REV_AUX_DEF = "(lam (List Nat) (lam (List Nat) (fold (lam (List Nat) (lam Nat (cons ^0 ^1))) ^0 ^1)))"
_REV_REV_AUX_TY = "(pi (List Nat) (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1))))"
_REV_REV_AUX_PF = (
    "(lam (List Nat) (elim (lam (List Nat) (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1)))) "
    "^0 (lam (List Nat) refl) (lam Nat (lam (List Nat) (lam (pi (List Nat) (Eq _ (L0 (L0 ^1 ^0) (nil Nat)) (L0 ^0 ^1))) "
    "(lam (List Nat) (^1 (cons ^3 ^0))))))))"
)

_EXTRA_LEAN_TRANSFER_THEOREMS: list[dict[str, Any]] = [
    # ------------------------------------------------------------------
    # 1b. Init.Core.Prop & Iff (+18 theorems -> 28 total)
    # ------------------------------------------------------------------
    {
        "id": "Init.Core.Iff.refl",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (Iff ^0 ^0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := (pair (lam $0 ^0) (lam $0 ^0))", "QED"],
    },
    {
        "id": "Init.Core.Iff.symm",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Iff ^1 ^0) (Iff ^0 ^1))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "TRY ?3 := (pair (snd $2) (fst $2))", "QED"],
    },
    {
        "id": "Init.Core.Iff.trans",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (-> (Iff ^2 ^1) (-> (Iff ^1 ^0) (Iff ^2 ^0))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO", "INTRO",
            "TRY ?5 := (pair (lam $0 ((fst $4) ((fst $3) ^0))) (lam $2 ((snd $3) ((snd $4) ^0))))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.Iff.mp",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Iff ^1 ^0) (-> ^1 ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "INTRO", "TRY ?4 := ((fst $2) $3)", "QED"],
    },
    {
        "id": "Init.Core.Iff.mpr",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Iff ^1 ^0) (-> ^0 ^1))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "INTRO", "TRY ?4 := ((snd $2) $3)", "QED"],
    },
    {
        "id": "Init.Core.And.comm_iff",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (Iff (And ^1 ^0) (And ^0 ^1))))"],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := (pair (lam (And $0 $1) (pair (snd ^0) (fst ^0))) (lam (And $1 $0) (pair (snd ^0) (fst ^0))))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.And.assoc_rl",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (-> (And ^2 (And ^1 ^0)) (And (And ^2 ^1) ^0)))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $3", "IND $5",
            "TRY ?6 := (pair (pair $4 $6) $7)",
            "QED",
        ],
    },
    {
        "id": "Init.Core.And.left",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (And ^1 ^0) ^1)))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "TRY ?3 := (fst $2)", "QED"],
    },
    {
        "id": "Init.Core.And.right",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (And ^1 ^0) ^0)))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "TRY ?3 := (snd $2)", "QED"],
    },
    {
        "id": "Init.Core.Or.resolve_right",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (-> (Not ^0) ^1))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $2", "TRY ?5 := $4", "TRY ?6 := (absurd _ ($3 $4))", "QED",
        ],
    },
    {
        "id": "Init.Core.Or.imp",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (pi Prop (-> (-> ^3 ^1) (-> (-> ^2 ^0) (-> (Or ^3 ^2) (Or ^1 ^0))))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $6", "TRY ?8 := (inl ($4 $7))", "TRY ?9 := (inr ($5 $7))", "QED",
        ],
    },
    {
        "id": "Init.Core.And.imp",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (pi Prop (pi Prop (-> (-> ^3 ^1) (-> (-> ^2 ^0) (-> (And ^3 ^2) (And ^1 ^0))))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO", "INTRO", "INTRO", "INTRO",
            "TRY ?7 := (pair ($4 (fst $6)) ($5 (snd $6)))", "QED",
        ],
    },
    {
        "id": "Init.Core.Not.not_not_intro",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (-> ^0 (Not (Not ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "TRY ?3 := ($2 $1)", "QED"],
    },
    {
        "id": "Init.Core.Classical.not_not",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (-> (Not (Not ^0)) ^0))"],
        "gold_cmds": ["INTRO", "INTRO", "TRY ?2 := (dne $1)", "QED"],
    },
    {
        "id": "Init.Core.Classical.em",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (Or ^0 (Not ^0)))"],
        "gold_cmds": [
            "INTRO",
            "TRY ?1 := (dne (lam (Not (Or $0 (Not $0))) (^0 (inr (lam $0 (^1 (inl ^0)))))))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.DeMorgan.not_or_to_and_not",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (Not (Or ^1 ^0)) (And (Not ^1) (Not ^0)))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO",
            "TRY ?3 := (pair (lam $0 ($2 (inl ^0))) (lam $1 ($2 (inr ^0))))",
            "QED",
        ],
    },
    {
        "id": "Init.Core.DeMorgan.and_not_to_not_or",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (pi Prop (-> (And (Not ^1) (Not ^0)) (Not (Or ^1 ^0)))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $3", "TRY ?5 := ((fst $2) $4)", "TRY ?6 := ((snd $2) $4)", "QED",
        ],
    },
    {
        "id": "Init.Core.Or.elim_id",
        "family": "Init.Core.Prop",
        "setup_cmds": ["GOAL ?0 : (pi Prop (-> (Or ^0 ^0) ^0))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $1", "TRY ?3 := $2", "TRY ?4 := $2", "QED"],
    },
    # ------------------------------------------------------------------
    # 2b. Init.Data.Nat (+16 theorems -> 24 total, incl. mid-branch LEARN!)
    # ------------------------------------------------------------------
    {
        "id": "Init.Data.Nat.add_succ",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Eq _ (add ^1 (succ ^0)) (succ (add ^1 ^0)))))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $0", "TRY ?3 := refl", "RW $3", "TRY ?5 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.succ_add",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Eq _ (add (succ ^1) ^0) (succ (add ^1 ^0)))))"],
        "gold_cmds": ["INTRO", "INTRO", "TRY ?2 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.add_comm",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Eq _ (add ^1 ^0) (add ^0 ^1))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "IND $0",
            f"LEARN L0 : (pi Nat (Eq _ (add ^0 N0) ^0)) := {_ADD_ZERO_PF}",
            "RW (L0 $1)", "TRY ?5 := refl",
            "RW $3",
            f"LEARN L1 : (pi Nat (pi Nat (Eq _ (add ^1 (succ ^0)) (succ (add ^1 ^0))))) := {_ADD_SUCC_PF}",
            "RW (L1 $1 $2)", "TRY ?7 := refl",
            "QED",
        ],
    },
    {
        "id": "Init.Data.Nat.one_mul",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (mul N1 ^0) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $2", "TRY ?4 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.two_mul",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (mul N2 ^0) (add ^0 ^0)))"],
        "gold_cmds": [
            "INTRO",
            f"LEARN L0 : (pi Nat (Eq _ (add ^0 N0) ^0)) := {_ADD_ZERO_PF}",
            "RW (L0 $0)", "TRY ?2 := refl", "QED",
        ],
    },
    {
        "id": "Init.Data.Nat.add_left_cancel",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (pi Nat (-> (Eq _ (add ^2 ^1) (add ^2 ^0)) (Eq _ ^1 ^0)))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "INTRO",
            "IND $0",
            "TRY ?5 := $4",
            "IND $6",
            "TRY ?7 := ($5 $7)",
            "QED",
        ],
    },
    {
        "id": "Init.Data.Nat.sub_zero",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (sub ^0 N0) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.zero_sub",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (sub N0 ^0) N0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.sub_self",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (sub ^0 ^0) N0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := $2", "QED"],
    },
    {
        "id": "Init.Data.Nat.succ_sub_succ",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Eq _ (sub (succ ^1) (succ ^0)) (sub ^1 ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "TRY ?2 := refl", "QED"],
    },
    {
        "id": "Init.Data.Nat.zero_ne_succ",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Not (Eq _ N0 (succ ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $1", "QED"],
    },
    {
        "id": "Init.Data.Nat.succ_ne_zero",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Not (Eq _ (succ ^0) N0)))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $1", "QED"],
    },
    {
        "id": "Init.Data.Nat.eq_zero_of_add_eq_zero_left",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (add ^1 ^0) N0) (Eq _ ^1 N0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := refl", "IND $5", "QED"],
    },
    {
        "id": "Init.Data.Nat.eq_zero_of_add_eq_zero_right",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (add ^1 ^0) N0) (Eq _ ^0 N0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $0", "TRY ?4 := $3", "IND $5", "QED"],
    },
    {
        "id": "Init.Data.Nat.right_distrib",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (pi Nat (Eq _ (mul (add ^2 ^1) ^0) (add (mul ^2 ^0) (mul ^1 ^0))))))"],
        "gold_cmds": [
            "INTRO", "INTRO", "INTRO", "IND $0",
            "TRY ?4 := refl",
            "RW $4",
            f"LEARN L0 : (pi Nat (pi Nat (pi Nat (Eq _ (add (add ^2 ^1) ^0) (add ^2 (add ^1 ^0)))))) := {_ADD_ASSOC_PF}",
            "RW (L0 $2 (mul $3 $2) (mul $1 $2))",
            "TRY ?7 := refl",
            "QED",
        ],
    },
    {
        "id": "Init.Data.Nat.eqb_refl",
        "family": "Init.Data.Nat",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (eqb ^0 ^0) true))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := $2", "QED"],
    },
    # ------------------------------------------------------------------
    # 3b. Init.Data.List (+15 theorems -> 23 total, incl. map/fold/reverse!)
    # ------------------------------------------------------------------
    {
        "id": "Init.Data.List.cons_inj_tail",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (pi (List Nat) (pi (List Nat) (-> (Eq _ (cons ^3 ^1) (cons ^2 ^0)) (Eq _ ^1 ^0))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "INTRO", "INTRO", "IND $4", "TRY ?6 := $6", "QED"],
    },
    {
        "id": "Init.Data.List.nil_ne_cons",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi (List Nat) (Not (Eq _ (nil Nat) (cons ^1 ^0)))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "QED"],
    },
    {
        "id": "Init.Data.List.length_nil",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (Eq _ (len (nil Nat)) N0)"],
        "gold_cmds": ["TRY ?0 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.length_cons",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi (List Nat) (Eq _ (len (cons ^1 ^0)) (succ (len ^0)))))"],
        "gold_cmds": ["INTRO", "INTRO", "TRY ?2 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.length_singleton",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi Nat (Eq _ (len (cons ^0 (nil Nat))) N1))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.length_append_nil",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (Eq _ (len (concat ^0 (nil Nat))) (len ^0)))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $3", "TRY ?4 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.map_nil",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (-> Nat Nat) (Eq _ (map ^0 (nil Nat)) (nil Nat)))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.map_cons",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (-> Nat Nat) (pi Nat (pi (List Nat) (Eq _ (map ^2 (cons ^1 ^0)) (cons (^2 ^1) (map ^2 ^0))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "TRY ?3 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.length_map",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (Eq _ (len (map ^1 ^0)) (len ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $1", "TRY ?3 := refl", "RW $4", "TRY ?5 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.map_id",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (List Nat) (Eq _ (map (lam Nat ^0) ^0) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "RW $3", "TRY ?4 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.map_append",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (pi (List Nat) (Eq _ (map ^2 (concat ^1 ^0)) (concat (map ^2 ^1) (map ^2 ^0))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $1", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.map_comp",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (-> Nat Nat) (pi (-> Nat Nat) (pi (List Nat) (Eq _ (map (lam Nat (^3 (^2 ^0))) ^0) (map ^2 (map ^1 ^0))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "TRY ?4 := refl", "RW $5", "TRY ?6 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.fold_nil",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (-> Nat (-> Nat Nat)) (pi Nat (Eq _ (fold ^1 ^0 (nil Nat)) ^0)))"],
        "gold_cmds": ["INTRO", "INTRO", "TRY ?2 := refl", "QED"],
    },
    {
        "id": "Init.Data.List.fold_append",
        "family": "Init.Data.List",
        "setup_cmds": ["GOAL ?0 : (pi (-> Nat (-> Nat Nat)) (pi (List Nat) (pi (List Nat) (pi Nat (Eq _ (fold ^3 ^0 (concat ^2 ^1)) (fold ^3 (fold ^3 ^0 ^2) ^1))))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $1", "INTRO", "TRY ?6 := refl", "INTRO", "TRY ?7 := ($5 ($0 $6 $3))", "QED"],
    },
    {
        "id": "Init.Data.List.reverse_reverse",
        "family": "Init.Data.List",
        "setup_cmds": [
            f"LEARN L0 : {_REV_AUX_TY} := {_REV_AUX_DEF}",
            "GOAL ?0 : (pi (List Nat) (Eq _ (L0 (L0 ^0 (nil Nat)) (nil Nat)) ^0))",
        ],
        "gold_cmds": [
            "INTRO",
            f"LEARN L1 : {_REV_REV_AUX_TY} := {_REV_REV_AUX_PF}",
            "TRY ?1 := (L1 $0 (nil Nat))",
            "QED",
        ],
    },
    # ------------------------------------------------------------------
    # 4. Init.Data.Bool (10 theorems, pure kernel)
    # ------------------------------------------------------------------
    {
        "id": "Init.Data.Bool.not_not",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (bnot (bnot ^0)) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.true_and",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (band true ^0) ^0))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.and_true",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (band ^0 true) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.false_and",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (band false ^0) false))"],
        "gold_cmds": ["INTRO", "TRY ?1 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.and_false",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (band ^0 false) false))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.or_true",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (bor ^0 true) true))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.or_false",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (bor ^0 false) ^0))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.and_comm",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (pi Bool (Eq _ (band ^1 ^0) (band ^0 ^1))))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $0", "IND $1", "TRY ?5 := refl", "TRY ?6 := refl", "IND $1", "TRY ?7 := refl", "TRY ?8 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.or_comm",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (pi Bool (Eq _ (bor ^1 ^0) (bor ^0 ^1))))"],
        "gold_cmds": ["INTRO", "INTRO", "IND $0", "IND $1", "TRY ?5 := refl", "TRY ?6 := refl", "IND $1", "TRY ?7 := refl", "TRY ?8 := refl", "QED"],
    },
    {
        "id": "Init.Data.Bool.xor_self",
        "family": "Init.Data.Bool",
        "setup_cmds": ["GOAL ?0 : (pi Bool (Eq _ (bxor ^0 ^0) false))"],
        "gold_cmds": ["INTRO", "IND $0", "TRY ?2 := refl", "TRY ?3 := refl", "QED"],
    },
    # ------------------------------------------------------------------
    # 5. Init.Data.Int (pure kernel, 0 axioms: 4 theorems)
    # ------------------------------------------------------------------
    {
        "id": "Init.Data.Int.ofNat_inj",
        "family": "Init.Data.Int",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (ipos ^1) (ipos ^0)) (Eq _ ^1 ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "TRY ?4 := $3", "QED"],
    },
    {
        "id": "Init.Data.Int.negSucc_inj",
        "family": "Init.Data.Int",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (-> (Eq _ (ineg ^1) (ineg ^0)) (Eq _ ^1 ^0))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "TRY ?4 := $3", "QED"],
    },
    {
        "id": "Init.Data.Int.ofNat_ne_negSucc",
        "family": "Init.Data.Int",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Not (Eq _ (ipos ^1) (ineg ^0)))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "QED"],
    },
    {
        "id": "Init.Data.Int.negSucc_ne_ofNat",
        "family": "Init.Data.Int",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Not (Eq _ (ineg ^1) (ipos ^0)))))"],
        "gold_cmds": ["INTRO", "INTRO", "INTRO", "IND $2", "QED"],
    },
    # ------------------------------------------------------------------
    # 6. miniF2F.Algebra (8 algebra/inequality theorems solved via O_SMT)
    # ------------------------------------------------------------------
    {
        "id": "miniF2F.int_add_comm",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Int (pi Int (Eq _ (add ^1 ^0) (add ^0 ^1))))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    {
        "id": "miniF2F.int_mul_add_distrib",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Int (pi Int (pi Int (Eq _ (mul ^2 (add ^1 ^0)) (add (mul ^2 ^1) (mul ^2 ^0))))))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    {
        "id": "miniF2F.int_sub_add_cancel",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Int (pi Int (Eq _ (add (sub ^1 ^0) ^0) ^1)))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    {
        "id": "miniF2F.int_add_le_add",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Int (pi Int (pi Int (pi Int (-> (Le ^3 ^2) (-> (Le ^1 ^0) (Le (add ^3 ^1) (add ^2 ^0))))))))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    {
        "id": "miniF2F.int_square_nonneg",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Int (Le (int N0) (mul ^0 ^0)))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    {
        "id": "miniF2F.int_am_gm_2xy",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Int (pi Int (Le (mul (int N2) (mul ^1 ^0)) (add (mul ^1 ^1) (mul ^0 ^0)))))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    {
        "id": "miniF2F.int_triangle_trans",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Int (pi Int (pi Int (-> (Le ^2 ^1) (-> (Lt ^1 ^0) (Lt ^2 ^0))))))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    {
        "id": "miniF2F.nat_div_mod_identity",
        "family": "miniF2F.Algebra",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (-> (Lt N0 ^0) (Eq _ (add (mul ^0 (div ^1 ^0)) (mod ^1 ^0)) ^1))))"],
        "gold_cmds": ["CALL ?0 := O_SMT", "QED"],
    },
    # ------------------------------------------------------------------
    # 7. StateSpace.Inv (+4 theorems -> 8 total)
    # ------------------------------------------------------------------
    {
        "id": "StateSpace.Accumulator.step3_nonneg",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (Eq _ ^0 (add ^1 (int N3))) (Eq _ ^0 (int N2)))))",
            "GOAL ?0 : (Inv _ L0 (int N2) (lam Int (Le (int N2) ^0)))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (Le (int N2) ^0)) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
    {
        "id": "StateSpace.Window.bounded_inc_reset",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (And (Lt ^1 (int N8)) (Eq _ ^0 (add ^1 (int N1)))) (Eq _ ^0 (int N0)))))",
            "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (And (Le (int N0) ^0) (Le ^0 (int N8)))))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (And (Le (int N0) ^0) (Le ^0 (int N8)))) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
    {
        "id": "StateSpace.Bidirectional.clamped_pm1",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (And (Lt ^1 (int N4)) (Eq _ ^0 (add ^1 (int N1)))) (And (Lt (int <-4>) ^1) (Eq _ ^0 (sub ^1 (int N1)))))))",
            "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (And (Le (int <-4>) ^0) (Le ^0 (int N4)))))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (And (Le (int <-4>) ^0) (Le ^0 (int N4)))) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
    {
        "id": "StateSpace.Cycle.four_state_range",
        "family": "StateSpace.Inv",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Or (Eq _ ^0 (int N1)) (Or (Eq _ ^0 (int N2)) (Or (Eq _ ^0 (int N3)) (Eq _ ^0 (int N4)))))))",
            "GOAL ?0 : (Inv _ L0 (int N1) (lam Int (And (Le (int N1) ^0) (Le ^0 (int N4)))))",
        ],
        "gold_cmds": [
            "INTRO", "INTRO",
            "TRY ?2 := ($1 (lam Int (And (Le (int N1) ^0) (Le ^0 (int N4)))) ?3 ?4)",
            "TRY ?3 := decide",
            "CALL ?4 := O_SMT",
            "QED",
        ],
    },
]

LEAN_EXTENDED_TRANSFER_BENCHMARK: list[dict[str, Any]] = (
    LEAN_INIT_TRANSFER_BENCHMARK + _EXTRA_LEAN_TRANSFER_THEOREMS
)

PURE_LEAN_TRANSFER_FAMILIES = frozenset(
    {"Init.Core.Prop", "Init.Data.Nat", "Init.Data.List", "Init.Data.Bool", "Init.Data.Int"}
)


def verify_lean_extended_benchmark() -> dict[str, int]:
    """Replay every theorem's gold proof in `LEAN_EXTENDED_TRANSFER_BENCHMARK` (105 theorems),
    asserting unique IDs, unique setup keys, 100% LL(2) mask legality, kernel QED, and 0 tracked
    axioms on all pure `Init.*` families.
    """
    counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    seen_setups: set[str] = set()
    for item in LEAN_EXTENDED_TRANSFER_BENCHMARK:
        assert item["id"] not in seen_ids, f"Duplicate ID: {item['id']}"
        seen_ids.add(item["id"])
        key = "\n".join(item["setup_cmds"])
        assert key not in seen_setups, f"Duplicate setup_cmds: {item['id']}"
        seen_setups.add(key)

        sess = make_session(backend="lean", max_turns=64)
        for cmd in item["setup_cmds"] + item["gold_cmds"]:
            toks = list(tracett_core.py_tokenize(cmd))
            prefix: list[int] = []
            for t in toks:
                m = sess.logit_mask(prefix)
                assert m[t], f"{item['id']}: mask blocked token {t} in {cmd!r}"
                prefix.append(t)
            assert sess.logit_mask(prefix)[NEWLINE_ID], f"{item['id']}: mask blocked NL in {cmd!r}"
            rep = sess.step_str(cmd)
            assert not rep.startswith("FAIL"), f"{item['id']}: {cmd!r} failed -> {rep!r}"
        assert sess.succeeded, f"{item['id']}: did not reach QED"
        if item["family"] in PURE_LEAN_TRANSFER_FAMILIES:
            assert sess.tracked_axiom_count == 0, f"{item['id']}: non-zero tracked axioms"
        counts[item["family"]] = counts.get(item["family"], 0) + 1
    return counts
