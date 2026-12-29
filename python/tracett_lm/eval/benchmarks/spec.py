"""All 9 TraceTT v11 Specification Worked Examples (Track A: 6.1, 6.4, 6.5, 6.8; Track B Lean 4: 6.2, 6.3, 6.6, 6.7, 6.9).

Moved out of ``workbench.py`` so lower-layer generators, curricula, and evaluation
benchmarks never import from the web workbench.
"""

from __future__ import annotations

from typing import Any

SPEC_WORKED_EXAMPLES: list[dict[str, Any]] = [
    {
        "id": "spec_6_1",
        "title": "Example 6.1 — Branchless ReLU (BV32)",
        "family": "unary_bithack",
        "backend": "track_a",
        "description": "Synthesize branchless ReLU with cost < 4. Demonstrates O_FUZZ refuting lshr at INT_MIN (0x80000000), transactional BACK @0 → Zone-2 BAN, and fixing with ashr + O_SMT + decide.",
        "setup_cmds": [
            "LEARN L0 : (-> BV32 BV32) := (lam BV32 (ite (sltb ^0 (bv BV32 N0)) (bv BV32 N0) ^0))",
            "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N4)))",
        ],
        "walkthrough": [
            {
                "cmd": "STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) (c_const (bv BV32 <1F>)))))",
                "hint": "Propose a buggy candidate using logical shift (lshr) instead of arithmetic shift (ashr).",
            },
            {
                "cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "hint": "Split ?0 into ?1 (functional equivalence) and ?2 (cost < 4).",
            },
            {
                "cmd": "CALL _ := O_FUZZ ?1",
                "hint": "Run O_FUZZ on ?1 — instantly catches the INT_MIN (0x80000000) counterexample!",
            },
            {
                "cmd": "BACK @0",
                "hint": "Transactional rollback: wipes Zone 3 and records the BAN + WIT tombstone in Zone 2.",
            },
            {
                "cmd": "STEP @0 : (Code BV32 BV32) := (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) (c_const (bv BV32 <1F>)))))",
                "hint": "Fix the bug: replace lshr with arithmetic sign-extending shift ashr.",
            },
            {
                "cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "hint": "Split ?0 into equivalence (?1) and cost (?2).",
            },
            {
                "cmd": "CALL ?1 := O_SMT",
                "hint": "Prove ∀x:BV32 equivalence via in-process Z3 O_SMT.",
            },
            {
                "cmd": "TRY ?2 := decide",
                "hint": "Prove cost(@0) = 3 < 4 via kernel NbE decide.",
            },
            {
                "cmd": "QED",
                "hint": "Seal and verify the completed synthesis proof!",
            },
        ],
    },
    {
        "id": "spec_6_4",
        "title": "Example 6.4 — Multi-Arg c_let DAG (BV32)",
        "family": "multi_arg_dag",
        "backend": "track_a",
        "description": "Compute (x + y)² with cost < 3 by sharing (x + y) via c_let (De Bruijn level c_var N1).",
        "setup_cmds": [
            "LEARN L0 : (-> (sig BV32 BV32) BV32) := (lam (sig BV32 BV32) (mul (add (fst ^0) (snd ^0)) (add (fst ^0) (snd ^0))))",
            "GOAL ?0 : (sig (Code (sig BV32 BV32) BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
        ],
        "walkthrough": [
            {
                "cmd": "STEP @0 : (Code (sig BV32 BV32) BV32) := (c_let (c_op add (c_op fst (c_var N0)) (c_op snd (c_var N0))) (c_op mul (c_var N1) (c_var N1)))",
                "hint": "Share t0 = x.0 + x.1 via c_let, then multiply t0 * t0 (cost = 2 < 3!).",
            },
            {
                "cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "hint": "Split ?0 into equivalence (?1) and cost (?2).",
            },
            {
                "cmd": "CALL ?1 := O_SMT",
                "hint": "Prove DAG equivalence with Z3 (sharing-preserving SMT let).",
            },
            {
                "cmd": "TRY ?2 := decide",
                "hint": "Verify cost = 2 < 3.",
            },
            {
                "cmd": "QED",
                "hint": "Seal proof!",
            },
        ],
    },
    {
        "id": "spec_6_5",
        "title": "Example 6.5 — Local Cut & Modular c_app (BV32)",
        "family": "modular_cut",
        "backend": "track_a",
        "description": "Synthesize 2x + 1 with cost < 3. Demonstrates aborting a false local cut via BACK ?1, then decomposing via a cut hole ?1 and c_app ?2.",
        "setup_cmds": [
            "LEARN L0 : (-> BV32 BV32) := (lam BV32 (add (mul ^0 (bv BV32 N2)) (bv BV32 N1)))",
            "GOAL ?0 : (sig (Code BV32 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N3)))",
        ],
        "walkthrough": [
            {
                "cmd": "STEP @0 : (pi BV32 (Eq _ (L0 ^0) (bv BV32 N0))) := ?1",
                "hint": "Open a bogus local cut claiming ∀x. L0(x) == 0.",
            },
            {
                "cmd": "CALL _ := O_FUZZ ?1",
                "hint": "O_FUZZ refutes ?1 immediately at x = 0 (since L0(0) = 1 != 0).",
            },
            {
                "cmd": "BACK ?1",
                "hint": "Abort the local cut ?1 — empties Zone 3 and records the BAN in Zone 2.",
            },
            {
                "cmd": "STEP @0 : (Code BV32 BV32) := ?1",
                "hint": "Open a modular synthesis cut for @0.",
            },
            {
                "cmd": "TRY ?1 := (c_op add (c_app ?2 (c_var N0)) (c_const (bv BV32 N1)))",
                "hint": "Decompose @0 into ?2(x) + 1 using c_app.",
            },
            {
                "cmd": "TRY ?2 := (c_op shl (c_var N0) (c_const (bv BV32 N1)))",
                "hint": "Implement sub-circuit ?2 as x << 1 (strength-reduced 2*x). Focus returns to ?0!",
            },
            {
                "cmd": "TRY ?0 := (pair @0 (pair ?3 ?4))",
                "hint": "Supply completed cut @0 and spawn ?3 (equivalence) & ?4 (cost).",
            },
            {
                "cmd": "CALL ?3 := O_SMT",
                "hint": "Prove equivalence with Z3.",
            },
            {
                "cmd": "TRY ?4 := decide",
                "hint": "Prove cost = 2 < 3.",
            },
            {
                "cmd": "QED",
                "hint": "Seal proof!",
            },
        ],
    },
    {
        "id": "spec_6_8",
        "title": "Example 6.8 — Cross-Width Byte-Swap (BV16 → BV32)",
        "family": "cross_width",
        "backend": "track_a",
        "description": "Byte-swap a BV16 value and zero-extend to BV32 using extract, concat, and zext.",
        "setup_cmds": [
            "LEARN L0 : (-> BV16 BV32) := (lam BV16 (zext BV32 (concat (extract N7 N0 ^0) (extract N15 N8 ^0))))",
            "GOAL ?0 : (sig (Code BV16 BV32) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) N5)))",
        ],
        "walkthrough": [
            {
                "cmd": "STEP @0 : (Code BV16 BV32) := (c_op zext BV32 (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0))))",
                "hint": "Mirror the extract/concat/zext pipeline as a quoted Code AST (cost = 4 < 5).",
            },
            {
                "cmd": "TRY ?0 := (pair @0 (pair ?1 ?2))",
                "hint": "Split ?0 into equivalence (?1) and cost (?2).",
            },
            {
                "cmd": "CALL ?1 := O_SMT",
                "hint": "Verify bit-exact BV16 → BV32 equivalence in Z3.",
            },
            {
                "cmd": "TRY ?2 := decide",
                "hint": "Verify cost = 4 < 5.",
            },
            {
                "cmd": "QED",
                "hint": "Seal proof!",
            },
        ],
    },
    {
        "id": "spec_6_2",
        "title": "Example 6.2 — Or Commutativity (Lean 4)",
        "family": "prop_logic",
        "backend": "lean",
        "description": "Pure kernel propositional deduction in Lean 4: prove ∀ P Q : Prop, (P ∨ Q) → (Q ∨ P) using INTRO, IND $2, inr, and inl (0 axioms).",
        "setup_cmds": [
            "GOAL ?0 : (pi Prop (pi Prop (-> (Or ^1 ^0) (Or ^0 ^1))))",
        ],
        "walkthrough": [
            {"cmd": "INTRO", "hint": "Introduce $0 : Prop without shifting inner ^0."},
            {"cmd": "INTRO", "hint": "Introduce $1 : Prop."},
            {"cmd": "INTRO", "hint": "Introduce hypothesis $2 : (Or $0 $1)."},
            {"cmd": "IND $2", "hint": "Case-split on $2 : (Or $0 $1), spawning ?4 ($3 : $0) and ?5 ($3 : $1)."},
            {"cmd": "TRY ?4 := (inr $3)", "hint": "Prove (Or $1 $0) from $3 : $0 via right injection."},
            {"cmd": "TRY ?5 := (inl $3)", "hint": "Prove (Or $1 $0) from $3 : $1 via left injection."},
            {"cmd": "QED", "hint": "Certify the pure proof term in Lean 4's kernel (0 axioms)!"},
        ],
    },
    {
        "id": "spec_6_3",
        "title": "Example 6.3 — Int State-Machine Inv/Reach + O_SMT (Lean 4)",
        "family": "reach_invariants",
        "backend": "lean",
        "description": "Prove an Int counter starting at 0 with step x' = x + 1 stays >= 0 via impredicative Reach induction, kernel decide (base), and hybrid Rust Z3 O_SMT (step).",
        "setup_cmds": [
            "LEARN L0 : (StepRel Int) := (lam Int (lam Int (Eq _ ^0 (add ^1 (int N1)))))",
            "GOAL ?0 : (Inv _ L0 (int N0) (lam Int (Le (int N0) ^0)))",
        ],
        "walkthrough": [
            {"cmd": "INTRO", "hint": "Unfold Inv and introduce state $0 : Int."},
            {"cmd": "INTRO", "hint": "Introduce reachability witness $1 : (Reach _ L0 (int N0) $0)."},
            {
                "cmd": "TRY ?2 := ($1 (lam Int (Le (int N0) ^0)) ?3 ?4)",
                "hint": "Apply the impredicative Reach eliminator with invariant P(x) = (0 <= x), spawning base ?3 and step ?4.",
            },
            {"cmd": "TRY ?3 := decide", "hint": "Prove base case 0 <= 0 via Lean kernel Decidable evaluation."},
            {"cmd": "CALL ?4 := O_SMT", "hint": "Prove inductive step ∀ a b, 0 <= a → b = a + 1 → 0 <= b via Rust Z3 O_SMT."},
            {"cmd": "QED", "hint": "Certify in Lean 4's kernel (1 tracked SMT axiom)!"},
        ],
    },
    {
        "id": "spec_6_6",
        "title": "Example 6.6 — Nat Induction + Tactic Rollback BAN (Lean 4)",
        "family": "nat_induction",
        "backend": "lean",
        "description": "Prove ∀ n : Nat, L0(n) = n where L0(x) = x + 0. Demonstrates premature IND $0 → RW $2 failing E_UNIF → BACK ?1 → tactic BAN ?1 := IND $0 FAIL E_UNIF → UNFOLD L0 → QED.",
        "setup_cmds": [
            "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))",
            "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))",
        ],
        "walkthrough": [
            {"cmd": "INTRO", "hint": "Introduce $0 : Nat."},
            {"cmd": "IND $0", "hint": "Try Nat induction BEFORE unfolding L0 (spawns base ?2 and step ?3)."},
            {"cmd": "TRY ?2 := refl", "hint": "Close base case (L0 N0 = N0) by definitional equality refl."},
            {"cmd": "RW $2", "hint": "Try rewriting by IH $2 — fails E_UNIF because L0 is still folded!"},
            {"cmd": "BACK ?1", "hint": "Roll back ?1: truncates Zone 3 and records tactic BAN ?1 := IND $0 FAIL E_UNIF!"},
            {"cmd": "UNFOLD L0", "hint": "Unfold L0 in the goal first → (Eq _ (add $0 N0) $0)."},
            {"cmd": "IND $0", "hint": "Run Nat induction on the unfolded goal (spawns ?3 and ?4)."},
            {"cmd": "TRY ?3 := refl", "hint": "Close base case (add N0 N0 = N0) via refl."},
            {"cmd": "RW $2", "hint": "Rewrite (add $1 N0) using IH $2 after left-constructor ι-reduction → (succ $1 = succ $1)."},
            {"cmd": "TRY ?5 := refl", "hint": "Close (succ $1 = succ $1) via refl."},
            {"cmd": "QED", "hint": "Certify in Lean 4's kernel (0 tracked axioms)!"},
        ],
    },
    {
        "id": "spec_6_7",
        "title": "Example 6.7 — Hypothesis Unfolding UNFOLD L0 $2 (Lean 4)",
        "family": "nat_induction",
        "backend": "lean",
        "description": "Solve Example 6.6 without rollback by unfolding L0 in both the goal (UNFOLD L0) and the inductive hypothesis (UNFOLD L0 $2 → fresh $3).",
        "setup_cmds": [
            "LEARN L0 : (-> Nat Nat) := (lam Nat (add ^0 N0))",
            "GOAL ?0 : (pi Nat (Eq _ (L0 ^0) ^0))",
        ],
        "walkthrough": [
            {"cmd": "INTRO", "hint": "Introduce $0 : Nat."},
            {"cmd": "IND $0", "hint": "Induct on $0 while L0 is still folded."},
            {"cmd": "TRY ?2 := refl", "hint": "Close base case via refl."},
            {"cmd": "UNFOLD L0", "hint": "Unfold L0 in the step goal → (add (succ $1) N0 = succ $1)."},
            {"cmd": "UNFOLD L0 $2", "hint": "Unfold L0 in hypothesis $2, binding fresh $3 : (add $1 N0 = $1) without mutating $2."},
            {"cmd": "RW $3", "hint": "Rewrite with $3 → (succ $1 = succ $1)."},
            {"cmd": "TRY ?6 := refl", "hint": "Close via refl."},
            {"cmd": "QED", "hint": "Certify in Lean 4's kernel (0 axioms)!"},
        ],
    },
    {
        "id": "spec_6_9",
        "title": "Example 6.9 — List Induction & Eq Discrimination (Lean 4)",
        "family": "list_induction",
        "backend": "lean",
        "description": "Prove ∀ xs ys : List Nat, concat xs ys = [] → xs = []. Demonstrates unconditional generalization of $2 under IND $0 and 1-step cons≠nil discrimination via IND $6.",
        "setup_cmds": [
            "GOAL ?0 : (pi (List Nat) (pi (List Nat) (-> (Eq _ (concat ^1 ^0) (nil Nat)) (Eq _ ^1 (nil Nat)))))",
        ],
        "walkthrough": [
            {"cmd": "INTRO", "hint": "Introduce $0 : (List Nat)."},
            {"cmd": "INTRO", "hint": "Introduce $1 : (List Nat)."},
            {"cmd": "INTRO", "hint": "Introduce premise $2 : (Eq _ (concat $0 $1) (nil Nat))."},
            {"cmd": "IND $0", "hint": "Induct on $0 — unconditionally generalizes $2 into both branches ($3 in ?4, $6 in ?5)!"},
            {"cmd": "TRY ?4 := refl", "hint": "Close nil base case via refl."},
            {"cmd": "IND $6", "hint": "ι-reduces concat (cons $3 $4) $1 to cons $3 (concat $4 $1) and closes cons = nil via noConfusion in 1 step!"},
            {"cmd": "QED", "hint": "Certify in Lean 4's kernel (0 axioms)!"},
        ],
    },
]


def get_spec_problems(backend: str | None = None) -> list[dict[str, Any]]:
    """Return Spec Worked Examples formatted as benchmark problem dicts, optionally filtered by backend."""
    out: list[dict[str, Any]] = []
    for ex in SPEC_WORKED_EXAMPLES:
        ex_backend = ex.get("backend", "track_a")
        if backend is not None and ex_backend != backend:
            continue
        out.append(
            {
                "id": ex["id"],
                "family": ex["id"],
                "title": ex["title"],
                "backend": ex_backend,
                "setup_cmds": list(ex["setup_cmds"]),
            }
        )
    return out
