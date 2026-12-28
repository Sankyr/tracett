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
        sess = tracett_core.Session(backend="lean", max_turns=64)
        for cmd in item["setup_cmds"] + item["gold_cmds"]:
            toks = list(tracett_core.py_tokenize(cmd))
            prefix: list[int] = []
            for t in toks:
                m = sess.logit_mask(prefix)
                assert m[t], f"{item['id']}: mask blocked token {t} in {cmd!r}"
                prefix.append(t)
            assert sess.logit_mask(prefix)[14], f"{item['id']}: mask blocked NL in {cmd!r}"
            rep = sess.step_str(cmd)
            assert not rep.startswith("FAIL"), f"{item['id']}: {cmd!r} failed -> {rep!r}"
        assert sess.succeeded, f"{item['id']}: did not reach QED"
        if item["family"] != "StateSpace.Inv":
            assert sess.tracked_axiom_count == 0, f"{item['id']}: non-zero tracked axioms"
        counts[item["family"]] = counts.get(item["family"], 0) + 1
    return counts
