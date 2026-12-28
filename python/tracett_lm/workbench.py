"""Interactive Local TraceTT Language Workbench (Backend, Pretty-Printer & HTTP Server).

Zero extra pip dependencies: uses Python's stdlib `http.server` + JSON API backed
directly by `tracett_core.Session` and `TraceTTLM` checkpoints.

CLI entrypoint:
  python -m tracett_lm.workbench --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import re
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F
import tracett_core

from tracett_lm.grpo import (
    BACK_ID,
    BAN_ID,
    BOS_ID,
    EOS_ID,
    FAIL_ID,
    FOCUS_ID,
    NEWLINE_ID,
    PAD_ID,
    Z2_ID,
    Z3_ID,
    strip_wit_from_tokens,
)
from tracett_lm.search import (
    run_arm_a_best_of_n,
    run_arm_b_ban_escalation,
    run_arm_c_bfs_tree,
)
from tracett_lm.sft import load_checkpoint
from tracett_lm.workbench_ui import render_workbench_html

SEARCH_STRATEGIES: list[dict[str, str]] = [
    {
        "id": "best_of_n",
        "label": "Arm A: Best-of-N (Parallel)",
        "description": "Independent attempts (greedy + mixed temperatures), short-circuiting on QED.",
    },
    {
        "id": "ban_escalation",
        "label": "Arm B: BAN Escalation",
        "description": "Single session that rolls back stalled attempts into Zone-2 BAN tombstones.",
    },
    {
        "id": "bfs_tree",
        "label": "Arm C: BFS-Tree (Verifier-Pruned)",
        "description": "Log-prob best-first tree search expanding multiple candidates and pruning dead FAILs.",
    },
]

# ============================================================================
# Frozen 252-Token Vocabulary Table (mirrors crates/tracett-core/src/vocab.rs)
# ============================================================================

TOKEN_STRS: tuple[str, ...] = (
    "<PAD>", "<BOS>", "<EOS>", "<Z2>", "<Z3>",
    "(", ")", "[", "]", "<", ">", ":", ":=", ";", "\n",
    "GOAL", "FOCUS", "INTRO", "IND", "RW", "UNFOLD", "STEP", "TRY", "EVAL", "CALL", "LEARN", "BACK", "QED", "_",
    "OK", "RES", "FAIL", "WIT", "BAN", "E_TYPE", "E_UNIF", "E_TERM", "E_TEST", "E_CONF", "E_FUEL", "E_UNSUP",
    "Prop", "Type", "lam", "pi", "->", "let", "sig", "ex", "pair", "fst", "snd", "elim", "Eq", "refl", "subst",
    "Bot", "absurd", "dne", "Top", "unit", "Bool", "true", "false", "ite",
    "@0", "@1", "@2", "@3", "@4", "@5", "@6", "@7", "@8", "@9", "@10", "@11", "@12", "@13", "@14", "@15",
    "$0", "$1", "$2", "$3", "$4", "$5", "$6", "$7", "$8", "$9", "$10", "$11", "$12", "$13", "$14", "$15",
    "^0", "^1", "^2", "^3", "^4", "^5", "^6", "^7",
    "?0", "?1", "?2", "?3", "?4", "?5", "?6", "?7", "?8", "?9", "?10", "?11", "?12", "?13", "?14", "?15",
    "L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10", "L11", "L12", "L13", "L14", "L15",
    "N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14", "N15",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F",
    "-", "@+", "$+", "^+", "?+", "L+",
    "And", "Or", "inl", "inr", "Not", "Iff", "cong", "sym", "trans", "decide", "eqb",
    "Nat", "succ", "Int", "int", "ipos", "ineg", "BV8", "BV16", "BV32", "BV64", "BV", "bv",
    "zext", "sext", "extract", "concat", "add", "sub", "mul", "div", "mod",
    "Lt", "Le", "sLt", "sLe", "ltb", "leb", "sltb", "sleb",
    "band", "bor", "bxor", "bnot", "shl", "lshr", "ashr",
    "List", "nil", "cons", "len", "get", "set", "map", "fold", "zip", "slice",
    "Code", "c_var", "c_const", "c_let", "c_op", "c_app", "run", "cost", "StepRel", "Reach", "Inv", "Eqv",
    "O_RING", "O_LIA", "O_SAT", "O_SMT", "O_AUTO", "O_SIMP", "O_SYNTH", "O_FUZZ",
)

assert len(TOKEN_STRS) == tracett_core.USED_VOCAB_SIZE

VOCAB_PALETTE_GROUPS: list[dict[str, Any]] = [
    {"id": "commands", "title": "Commands & Control", "ids": list(range(15, 29)) + [14]},
    {"id": "delims", "title": "Delimiters", "ids": list(range(5, 14))},
    {"id": "addrs", "title": "Addresses (L / @ / ? / ^ / $)", "ids": list(range(65, 137)) + [170, 171, 172, 173, 174]},
    {"id": "nums", "title": "Nats, Hex & Types", "ids": list(range(137, 170)) + [186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 61, 62, 63, 41, 42]},
    {"id": "code_oracle", "title": "Code AST & Oracles", "ids": list(range(232, 252))},
    {"id": "bv_ops", "title": "BV & Arithmetic Ops", "ids": list(range(198, 222))},
    {"id": "core_logic", "title": "Core, Logic & Collections", "ids": list(range(43, 61)) + [64] + list(range(175, 186)) + list(range(222, 232))},
    {"id": "framing", "title": "Framing & Kernel Replies", "ids": list(range(0, 5)) + list(range(29, 41))},
]


# ============================================================================
# Spec Worked Examples (Track A: 6.1, 6.4, 6.5, 6.8 | Track B Lean 4: 6.2, 6.3, 6.6, 6.7, 6.9)
# ============================================================================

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


# ============================================================================
# General TraceTT v11 S-Expression Parser & Human-Readable Pretty-Printer
# ============================================================================

_BINOPS: dict[str, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "mod": "%",
    "band": "&",
    "bor": "|",
    "bxor": "^",
    "shl": "<<",
    "lshr": ">>>",
    "ashr": ">>s",
    "eqb": "==",
    "ltb": "<",
    "leb": "<=",
    "sltb": "<s",
    "sleb": "<=s",
    "Lt": "<",
    "Le": "<=",
    "sLt": "<s",
    "sLe": "<=s",
}

_SEXPR_LEX_RE = re.compile(r"\s*(\(|\)|\[|\]|:=|;|<[^>]+>|[^\s\(\)\[\];]+)")


def _lex_sexpr(text: str) -> list[str]:
    return _SEXPR_LEX_RE.findall(text)


def _parse_sexpr_node(toks: list[str], pos: int) -> tuple[Any, int]:
    if pos >= len(toks):
        return ("", pos)
    tok = toks[pos]
    if tok == "(":
        items: list[Any] = []
        pos += 1
        while pos < len(toks) and toks[pos] != ")":
            node, pos = _parse_sexpr_node(toks, pos)
            items.append(node)
        if pos < len(toks) and toks[pos] == ")":
            pos += 1
        return (items, pos)
    return (tok, pos + 1)


def _parse_single_expr(text: str) -> Any:
    toks = _lex_sexpr(text.strip())
    if not toks:
        return ""
    node, _ = _parse_sexpr_node(toks, 0)
    return node


def _parse_nat_atom(atom: str) -> int | None:
    if atom.startswith("N") and atom[1:].isdigit():
        return int(atom[1:])
    if atom.startswith("<") and atom.endswith(">"):
        inner = atom[1:-1]
        if inner.startswith("-"):
            return None
        try:
            return int(inner, 16)
        except ValueError:
            return None
    return None


def _parse_signed_atom(atom: str) -> int | None:
    if atom.startswith("<-") and atom.endswith(">"):
        try:
            return -int(atom[2:-1], 16)
        except ValueError:
            return None
    return _parse_nat_atom(atom)


def _fmt_num(val: int, *, bv_width: int | None = None) -> str:
    if val < 0:
        return str(val)
    if bv_width is not None and val > 255:
        hex_w = max(2, bv_width // 4)
        return f"0x{val:0{hex_w}X}"
    if val > 255:
        return f"0x{val:X}"
    return str(val)


def _node_mentions_loc0(node: Any, depth: int = 0) -> bool:
    if isinstance(node, str):
        return node == f"^{depth}"
    if not isinstance(node, list) or not node:
        return False
    head = node[0]
    if head in ("lam", "pi", "sig", "ex", "let"):
        # First arg is type/value at current depth; last arg is under binder
        if len(node) >= 3:
            if _node_mentions_loc0(node[1], depth):
                return True
            return _node_mentions_loc0(node[2], depth + 1)
    return any(_node_mentions_loc0(ch, depth) for ch in node[1:])


def _binder_name(depth: int, *, prefer: str | None = None) -> str:
    if prefer:
        return prefer
    names = ("x", "y", "z", "w", "u", "v")
    return names[depth] if depth < len(names) else f"v{depth}"


def pretty_print_code(node: Any, c_env: list[str] | None = None) -> str:
    """Pretty-print a quoted `Code` AST expression with De Bruijn level naming (`N0 -> x, N1 -> t0...`)."""
    env = list(c_env) if c_env is not None else ["x"]
    if isinstance(node, str):
        return node
    if not isinstance(node, list) or not node:
        return "()"
    head = node[0]

    if head == "c_var" and len(node) >= 2 and isinstance(node[1], str):
        idx = _parse_nat_atom(node[1])
        if idx is not None and 0 <= idx < len(env):
            return env[idx]
        return f"var({node[1]})"

    if head == "c_const" and len(node) >= 2:
        return pretty_print_term(node[1], [])

    if head == "c_let" and len(node) >= 3:
        t_name = f"t{max(0, len(env) - 1)}"
        rhs = pretty_print_code(node[1], env)
        body = pretty_print_code(node[2], env + [t_name])
        return f"let {t_name} = {rhs}; {body}"

    if head == "c_app" and len(node) >= 3:
        fn = pretty_print_code(node[1], env)
        arg = pretty_print_code(node[2], env)
        return f"{fn}({arg})"

    if head == "c_op" and len(node) >= 2:
        op = node[1]
        args = node[2:]
        if op == "bnot" and len(args) == 1:
            return f"~{pretty_print_code(args[0], env)}"
        if op == "fst" and len(args) == 1:
            return f"{pretty_print_code(args[0], env)}.0"
        if op == "snd" and len(args) == 1:
            return f"{pretty_print_code(args[0], env)}.1"
        if op == "pair" and len(args) == 2:
            return f"({pretty_print_code(args[0], env)}, {pretty_print_code(args[1], env)})"
        if op in ("zext", "sext") and len(args) == 2:
            w = pretty_print_term(args[0], [])
            return f"{op}<{w}>({pretty_print_code(args[1], env)})"
        if op == "extract" and len(args) == 3:
            hi = _parse_nat_atom(args[0]) if isinstance(args[0], str) else None
            lo = _parse_nat_atom(args[1]) if isinstance(args[1], str) else None
            hi_s = str(hi) if hi is not None else str(args[0])
            lo_s = str(lo) if lo is not None else str(args[1])
            return f"{pretty_print_code(args[2], env)}[{hi_s}:{lo_s}]"
        if op == "concat" and len(args) == 2:
            return f"concat({pretty_print_code(args[0], env)}, {pretty_print_code(args[1], env)})"
        if op == "ite" and len(args) == 3:
            return (
                f"(if {pretty_print_code(args[0], env)} "
                f"{{ {pretty_print_code(args[1], env)} }} else {{ {pretty_print_code(args[2], env)} }})"
            )
        if op in _BINOPS and len(args) == 2:
            a = pretty_print_code(args[0], env)
            b = pretty_print_code(args[1], env)
            return f"({a} {_BINOPS[op]} {b})"
        return f"{op}({', '.join(pretty_print_code(a, env) for a in args)})"

    return pretty_print_term(node, [])


def pretty_print_term(node: Any, env: list[str] | None = None) -> str:
    """Pretty-print any Track-A `SurfaceTerm` or type into clean human-readable pseudocode."""
    loc_env = list(env) if env is not None else []
    if isinstance(node, str):
        if node.startswith("^") and node[1:].isdigit():
            idx = int(node[1:])
            if 0 <= idx < len(loc_env):
                return loc_env[idx]
            return node
        nval = _parse_nat_atom(node)
        if nval is not None:
            return _fmt_num(nval)
        return node

    if not isinstance(node, list) or not node:
        return "()"

    head = node[0]

    # Code AST nodes embedded inside terms
    if head in ("c_op", "c_var", "c_const", "c_let", "c_app"):
        return pretty_print_code(node, ["x"])

    # Bitvector & integer literals
    if head == "bv" and len(node) >= 3:
        w_str = str(node[1])
        w_num = int(w_str[2:]) if w_str.startswith("BV") and w_str[2:].isdigit() else None
        val = _parse_nat_atom(node[2]) if isinstance(node[2], str) else None
        if val is not None:
            return _fmt_num(val, bv_width=w_num)
        return f"bv<{w_str}>({pretty_print_term(node[2], loc_env)})"

    if head == "BV" and len(node) == 2:
        nval = _parse_nat_atom(node[1]) if isinstance(node[1], str) else None
        return f"BV{nval}" if nval is not None else f"BV<{node[1]}>"

    if head == "int" and len(node) == 2:
        val = _parse_signed_atom(node[1]) if isinstance(node[1], str) else None
        return str(val) if val is not None else f"int({pretty_print_term(node[1], loc_env)})"

    if head == "ipos" and len(node) == 2:
        val = _parse_nat_atom(node[1]) if isinstance(node[1], str) else None
        return str(val) if val is not None else f"ipos({pretty_print_term(node[1], loc_env)})"

    if head == "ineg" and len(node) == 2:
        val = _parse_nat_atom(node[1]) if isinstance(node[1], str) else None
        return f"-{val + 1}" if val is not None else f"-({pretty_print_term(node[1], loc_env)} + 1)"

    if head == "succ" and len(node) == 2:
        return f"succ({pretty_print_term(node[1], loc_env)})"

    # Track-B Lists & State-Space (Spec Section 4.7, 5.4, Examples 6.3, 6.9)
    if head == "List" and len(node) == 2:
        return f"List<{pretty_print_term(node[1], loc_env)}>"
    if head == "nil" and len(node) == 2:
        return f"[]<{pretty_print_term(node[1], loc_env)}>"
    if head == "cons" and len(node) == 3:
        return f"({pretty_print_term(node[1], loc_env)} :: {pretty_print_term(node[2], loc_env)})"
    if head == "len" and len(node) == 2:
        return f"len({pretty_print_term(node[1], loc_env)})"
    if head == "slice" and len(node) == 4:
        return (
            f"{pretty_print_term(node[1], loc_env)}"
            f"[{pretty_print_term(node[2], loc_env)}:{pretty_print_term(node[3], loc_env)}]"
        )
    if head in ("get", "set", "map", "fold", "zip") and len(node) >= 3:
        args = ", ".join(pretty_print_term(a, loc_env) for a in node[1:])
        return f"{head}({args})"
    if head == "StepRel" and len(node) == 2:
        return f"StepRel<{pretty_print_term(node[1], loc_env)}>"
    if head == "Reach" and len(node) == 5:
        return (
            f"Reach({pretty_print_term(node[2], loc_env)}, "
            f"{pretty_print_term(node[3], loc_env)} → {pretty_print_term(node[4], loc_env)})"
        )
    if head == "Inv" and len(node) == 5:
        return (
            f"Inv({pretty_print_term(node[2], loc_env)}, "
            f"init={pretty_print_term(node[3], loc_env)}, "
            f"P={pretty_print_term(node[4], loc_env)})"
        )
    if head in ("inl", "inr", "sym", "dne") and len(node) == 2:
        return f"{head}({pretty_print_term(node[1], loc_env)})"
    if head == "absurd" and len(node) == 3:
        return f"absurd({pretty_print_term(node[2], loc_env)})"
    if head in ("trans", "cong") and len(node) == 3:
        return f"{head}({pretty_print_term(node[1], loc_env)}, {pretty_print_term(node[2], loc_env)})"
    if head == "subst" and len(node) == 4:
        return (
            f"subst({pretty_print_term(node[1], loc_env)}, "
            f"{pretty_print_term(node[2], loc_env)}, {pretty_print_term(node[3], loc_env)})"
        )
    if head == "elim" and len(node) >= 3:
        args = ", ".join(pretty_print_term(a, loc_env) for a in node[2:])
        return f"elim({args})"

    # Function & dependent types
    if head == "->" and len(node) >= 3:
        parts = [pretty_print_term(x, loc_env) for x in node[1:]]
        return " → ".join(parts)

    if head == "Code" and len(node) == 3:
        return f"Code({pretty_print_term(node[1], loc_env)} → {pretty_print_term(node[2], loc_env)})"

    if head == "lam" and len(node) == 3:
        name = _binder_name(len(loc_env))
        ty = pretty_print_term(node[1], loc_env)
        body = pretty_print_term(node[2], [name] + loc_env)
        return f"λ({name}: {ty}). {body}"

    if head == "pi" and len(node) == 3:
        name = _binder_name(len(loc_env))
        ty = pretty_print_term(node[1], loc_env)
        body = pretty_print_term(node[2], [name] + loc_env)
        return f"∀({name}: {ty}). {body}"

    if head == "sig" and len(node) == 3:
        if _node_mentions_loc0(node[2], 0):
            is_code = isinstance(node[1], list) and node[1] and node[1][0] == "Code"
            name = "c" if is_code else _binder_name(len(loc_env))
            ty = pretty_print_term(node[1], loc_env)
            body = pretty_print_term(node[2], [name] + loc_env)
            return f"∃({name}: {ty}). {body}"
        return f"({pretty_print_term(node[1], loc_env)}, {pretty_print_term(node[2], loc_env)})"

    if head == "ex" and len(node) == 3:
        name = _binder_name(len(loc_env))
        ty = pretty_print_term(node[1], loc_env)
        body = pretty_print_term(node[2], [name] + loc_env)
        return f"∃({name}: {ty}). {body}"

    if head == "let" and len(node) == 3:
        name = f"v{len(loc_env)}"
        val = pretty_print_term(node[1], loc_env)
        body = pretty_print_term(node[2], [name] + loc_env)
        return f"let {name} = {val} in {body}"

    # Logic & equality
    if head == "And" and len(node) == 3:
        return f"({pretty_print_term(node[1], loc_env)} ∧ {pretty_print_term(node[2], loc_env)})"
    if head == "Or" and len(node) == 3:
        return f"({pretty_print_term(node[1], loc_env)} ∨ {pretty_print_term(node[2], loc_env)})"
    if head == "Iff" and len(node) == 3:
        return f"({pretty_print_term(node[1], loc_env)} ⇔ {pretty_print_term(node[2], loc_env)})"
    if head == "Not" and len(node) == 2:
        return f"¬{pretty_print_term(node[1], loc_env)}"
    if head == "Eq" and len(node) == 4:
        return f"({pretty_print_term(node[2], loc_env)} == {pretty_print_term(node[3], loc_env)})"
    if head == "Eqv" and len(node) == 5:
        return f"({pretty_print_term(node[3], loc_env)} ≡ {pretty_print_term(node[4], loc_env)})"

    # Pairs, projections, conditionals, circuit meta-ops
    if head == "pair" and len(node) == 3:
        return f"({pretty_print_term(node[1], loc_env)}, {pretty_print_term(node[2], loc_env)})"
    if head == "fst" and len(node) == 2:
        return f"{pretty_print_term(node[1], loc_env)}.0"
    if head == "snd" and len(node) == 2:
        return f"{pretty_print_term(node[1], loc_env)}.1"
    if head == "ite" and len(node) == 4:
        return (
            f"if {pretty_print_term(node[1], loc_env)} "
            f"{{ {pretty_print_term(node[2], loc_env)} }} else {{ {pretty_print_term(node[3], loc_env)} }}"
        )
    if head == "bnot" and len(node) == 2:
        return f"~{pretty_print_term(node[1], loc_env)}"
    if head in ("run", "cost") and len(node) == 2:
        return f"{head}({pretty_print_term(node[1], loc_env)})"
    if head in ("zext", "sext") and len(node) == 3:
        return f"{head}<{pretty_print_term(node[1], loc_env)}>({pretty_print_term(node[2], loc_env)})"
    if head == "extract" and len(node) == 4:
        hi = _parse_nat_atom(node[1]) if isinstance(node[1], str) else None
        lo = _parse_nat_atom(node[2]) if isinstance(node[2], str) else None
        hi_s = str(hi) if hi is not None else str(node[1])
        lo_s = str(lo) if lo is not None else str(node[2])
        return f"{pretty_print_term(node[3], loc_env)}[{hi_s}:{lo_s}]"
    if head == "concat" and len(node) == 3:
        return f"concat({pretty_print_term(node[1], loc_env)}, {pretty_print_term(node[2], loc_env)})"

    if head in _BINOPS and len(node) == 3:
        return f"({pretty_print_term(node[1], loc_env)} {_BINOPS[head]} {pretty_print_term(node[2], loc_env)})"

    # Generic function application
    fn = pretty_print_term(head, loc_env)
    args = ", ".join(pretty_print_term(a, loc_env) for a in node[1:])
    return f"{fn}({args})" if args else fn


def _split_top_level(text: str, sep: str) -> tuple[str, str] | None:
    depth = 0
    i = 0
    n = len(text)
    sl = len(sep)
    while i <= n - sl:
        ch = text[i]
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth = max(0, depth - 1)
        elif depth == 0 and text[i : i + sl] == sep:
            return text[:i].strip(), text[i + sl :].strip()
        i += 1
    return None


def pretty_print_wit_clause(wit_text: str) -> str:
    """Pretty-print `WIT [ ^0 := (bv BV32 <80000000>) ; ]` cleanly."""
    m = re.search(r"WIT\s*\[(.*)\]", wit_text)
    if not m:
        return ""
    body = m.group(1).strip()
    parts = [p.strip() for p in body.split(";") if p.strip()]
    out: list[str] = []
    for p in parts:
        sp = _split_top_level(p, ":=")
        if sp:
            lhs, rhs = sp
            lhs_h = "x" if lhs == "^0" else lhs
            out.append(f"{lhs_h} = {pretty_print_term(_parse_single_expr(rhs), [])}")
        else:
            out.append(pretty_print_term(_parse_single_expr(p), []))
    return ", ".join(out)


def pretty_print_cmd(cmd_text: str) -> str:
    """Convert any TraceTT v11 command or BAN line into clean human-readable pseudocode."""
    s = cmd_text.strip()
    if not s:
        return ""

    if s == "QED":
        return "verify_and_close_session() ✓"

    if s.startswith("BACK "):
        target = s[5:].strip()
        return f"rollback({target}) — truncate Zone 3 & record BAN"

    if s.startswith("FOCUS "):
        return f"focus({s[6:].strip()})"

    if s == "INTRO":
        return "intro() — bind outermost quantifier/premise into $"

    if s.startswith("INTRO "):
        return f"intro({s[6:].strip()})"

    if s.startswith("IND "):
        return f"induction({s[4:].strip()}) — structural induction / case split"

    if s.startswith("UNFOLD "):
        parts = s[7:].strip().split()
        if len(parts) == 2:
            return f"unfold({parts[0]} in {parts[1]})"
        return f"unfold({s[7:].strip()})"

    if s.startswith("RW "):
        toks_rw = _lex_sexpr(s[3:].strip())
        if toks_rw:
            eq_node, pos = _parse_sexpr_node(toks_rw, 0)
            eq_h = pretty_print_term(eq_node, [])
            if pos < len(toks_rw):
                occ_v = _parse_nat_atom(toks_rw[pos])
                occ_s = str(occ_v) if occ_v is not None else toks_rw[pos]
                return f"rewrite({eq_h}, occ={occ_s})"
            return f"rewrite({eq_h})"
        return s

    if s.startswith("EVAL "):
        expr = _parse_single_expr(s[5:].strip())
        return f"eval({pretty_print_term(expr, [])})"

    if s.startswith("GOAL "):
        rest = s[5:].strip()
        sp = _split_top_level(rest, ":")
        if sp:
            hid, ty = sp
            return f"goal {hid}: {pretty_print_term(_parse_single_expr(ty), [])}"
        return s

    if s.startswith("LEARN "):
        rest = s[6:].strip()
        sp_assign = _split_top_level(rest, ":=")
        if sp_assign:
            lhs, rhs = sp_assign
            sp_colon = _split_top_level(lhs, ":")
            name = sp_colon[0].strip() if sp_colon else lhs
            ty_str = sp_colon[1].strip() if sp_colon else ""
            rhs_node = _parse_single_expr(rhs)
            if isinstance(rhs_node, list) and len(rhs_node) == 3 and rhs_node[0] == "lam":
                arg_ty = pretty_print_term(rhs_node[1], [])
                body = pretty_print_term(rhs_node[2], ["x"])
                ty_node = _parse_single_expr(ty_str)
                ret_ty = ""
                if isinstance(ty_node, list) and len(ty_node) >= 3 and ty_node[0] == "->":
                    ret_ty = f" → {pretty_print_term(ty_node[-1], [])}"
                return f"fn {name}(x: {arg_ty}){ret_ty} = {body}"
            return f"def {name} = {pretty_print_term(rhs_node, [])}"
        return s

    if s.startswith("STEP "):
        rest = s[5:].strip()
        sp_assign = _split_top_level(rest, ":=")
        if sp_assign:
            lhs, rhs = sp_assign
            sp_colon = _split_top_level(lhs, ":")
            slot = sp_colon[0].strip() if sp_colon else lhs
            ty_str = sp_colon[1].strip() if sp_colon else ""
            rhs_node = _parse_single_expr(rhs)
            if isinstance(rhs_node, str) and rhs_node.startswith("?"):
                return f"cut {slot} : {pretty_print_term(_parse_single_expr(ty_str), [])} := {rhs_node}"
            ty_node = _parse_single_expr(ty_str)
            if isinstance(ty_node, list) and ty_node and ty_node[0] == "Code":
                return f"let {slot}(x) = {pretty_print_code(rhs_node, ['x'])}"
            return f"let {slot} = {pretty_print_term(rhs_node, [])}"
        return s

    if s.startswith("TRY "):
        rest = s[4:].strip()
        sp = _split_top_level(rest, ":=")
        if sp:
            hid, rhs = sp
            if rhs == "decide":
                return f"kernel_decide({hid})"
            if rhs == "refl":
                return f"solve {hid} := refl ✓"
            rhs_node = _parse_single_expr(rhs)
            if isinstance(rhs_node, list) and rhs_node and rhs_node[0] in ("c_op", "c_var", "c_const", "c_let", "c_app"):
                return f"solve {hid}(x) = {pretty_print_code(rhs_node, ['x'])}"
            return f"solve {hid} := {pretty_print_term(rhs_node, [])}"
        return s

    if s.startswith("CALL "):
        rest = s[5:].strip()
        sp = _split_top_level(rest, ":=")
        if sp:
            target, rhs = sp
            if rhs == "O_SMT":
                return f"z3_prove({target})"
            if rhs.startswith("O_SMT "):
                arg_h = pretty_print_term(_parse_single_expr(rhs[6:].strip()), [])
                return f"z3_check({arg_h})" if target == "_" else f"z3_axiom {target} := {arg_h}"
            if rhs.startswith("O_FUZZ"):
                arg = rhs[6:].strip()
                arg_h = pretty_print_term(_parse_single_expr(arg), []) if arg else ""
                return f"fuzz_test({arg_h})" if arg_h else "fuzz_test()"
            return f"call {target} := {rhs}"
        return s

    if s.startswith("BAN "):
        # BAN (@k : T | ?h) := (<expr> | INTRO | IND $k | RW eq [occ] | UNFOLD ...) [FAIL <err>] [WIT [...]]
        fail_idx = s.find(" FAIL ")
        head_part = s[4:fail_idx].strip() if fail_idx >= 0 else s[4:].strip()
        tail_part = s[fail_idx + 1 :].strip() if fail_idx >= 0 else ""
        sp_assign = _split_top_level(head_part, ":=")
        if sp_assign:
            lhs, rhs = sp_assign
            sp_colon = _split_top_level(lhs, ":")
            slot = sp_colon[0].strip() if sp_colon else lhs
            if rhs == "_":
                expr_h = "_"
            elif rhs == "INTRO" or rhs.startswith(("IND ", "RW ", "UNFOLD ")):
                expr_h = pretty_print_cmd(rhs)
            elif "(Code " in lhs:
                expr_h = pretty_print_code(_parse_single_expr(rhs), ["x"])
            else:
                expr_h = pretty_print_term(_parse_single_expr(rhs), [])
        else:
            slot, expr_h = head_part, ""
        err_m = re.search(r"FAIL\s+(E_[A-Z]+)", tail_part)
        err_s = err_m.group(1) if err_m else ""
        wit_h = pretty_print_wit_clause(tail_part)
        wit_suffix = f" at {wit_h}" if wit_h else ""
        err_suffix = f" — {err_s}" if err_s else ""
        return f"BANNED {slot}: {expr_h}{err_suffix}{wit_suffix}"

    return pretty_print_term(_parse_single_expr(s), [])


def pretty_print_reply(reply_text: str) -> str:
    """Human-readable rendering of kernel replies (`OK`, `RES`, `FAIL`, `BAN`)."""
    s = reply_text.strip()
    if s == "OK":
        return "OK"
    if s.startswith("RES "):
        return f"result = {pretty_print_term(_parse_single_expr(s[4:].strip()), [])}"
    if s.startswith("BAN "):
        return pretty_print_cmd(s)
    if s.startswith("FAIL "):
        err_m = re.match(r"FAIL\s+(E_[A-Z]+)", s)
        err_s = err_m.group(1) if err_m else "FAIL"
        wit_h = pretty_print_wit_clause(s)
        return f"{err_s} — counterexample: {wit_h}" if wit_h else err_s
    if s.startswith("OK ["):
        goals = _parse_ok_goal_headers(s)
        if goals:
            return "Subgoals: " + " | ".join(f"{g['id']}: {g['human']}" for g in goals)
    return s


# ============================================================================
# Snapshot, Proof-Tree, Scope, & Live WIT Counterexample Inspector
# ============================================================================

def _parse_ok_goal_headers(reply_text: str) -> list[dict[str, Any]]:
    """Parse `OK [ [ ctx ] ?h : Goal ; ... ]` reply into structured goal dicts."""
    s = reply_text.strip()
    if not s.startswith("OK [") or not s.endswith("]"):
        return []
    inner = s[4:-1].strip()
    # Split items by top-level ';'
    items: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in inner:
        if ch in "([<":
            depth += 1
            cur.append(ch)
        elif ch in ")]>":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == ";" and depth == 0:
            part = "".join(cur).strip()
            if part:
                items.append(part)
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        items.append("".join(cur).strip())

    out: list[dict[str, Any]] = []
    for item in items:
        # Optional `[ ctx ]` prefix
        ctx_items: list[str] = []
        rest = item
        if rest.startswith("["):
            # Find matching ']'
            d = 0
            end_b = -1
            for i, ch in enumerate(rest):
                if ch == "[":
                    d += 1
                elif ch == "]":
                    d -= 1
                    if d == 0:
                        end_b = i
                        break
            if end_b > 0:
                ctx_raw = rest[1:end_b].strip()
                if ctx_raw:
                    # Split top-level `;`-separated context entries `$0 : Nat ; $1 : ...`
                    c_depth = 0
                    c_cur: list[str] = []
                    for ch in ctx_raw:
                        if ch in "([<":
                            c_depth += 1
                            c_cur.append(ch)
                        elif ch in ")]>":
                            c_depth = max(0, c_depth - 1)
                            c_cur.append(ch)
                        elif ch == ";" and c_depth == 0:
                            cp = "".join(c_cur).strip()
                            if cp:
                                ctx_items.append(cp)
                            c_cur = []
                        else:
                            c_cur.append(ch)
                    if "".join(c_cur).strip():
                        ctx_items.append("".join(c_cur).strip())
                rest = rest[end_b + 1 :].strip()
        sp = _split_top_level(rest, ":")
        if sp:
            hid, goal_ty = sp
            out.append(
                {
                    "id": hid.strip(),
                    "ctx": ctx_items,
                    "goal": goal_ty.strip(),
                    "human": pretty_print_term(_parse_single_expr(goal_ty.strip()), []),
                }
            )
    return out


def _split_lines_tokens(toks: list[int]) -> list[list[int]]:
    lines: list[list[int]] = []
    cur: list[int] = []
    for t in toks:
        if t == NEWLINE_ID:
            if cur:
                lines.append(cur)
                cur = []
        elif t not in (BOS_ID, EOS_ID, PAD_ID):
            cur.append(t)
    if cur:
        lines.append(cur)
    return lines


def _group_zone_entries(lines: list[list[int]], *, is_zone2: bool = False) -> list[dict[str, Any]]:
    """Group newline-separated token lines in a zone into structured entries."""
    entries: list[dict[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        txt = tracett_core.py_detokenize(ln)
        if ln and ln[0] == BAN_ID:
            entries.append(
                {
                    "kind": "ban",
                    "cmd": txt,
                    "human": pretty_print_cmd(txt),
                    "bytes": ln,
                    "reply": "",
                    "reply_human": "",
                    "reply_kind": "ban",
                }
            )
            i += 1
            continue
        # Otherwise command line followed by reply line (OK / RES / FAIL / BAN)
        rep_ln = lines[i + 1] if i + 1 < n else []
        rep_txt = tracett_core.py_detokenize(rep_ln) if rep_ln else ""
        rep_kind = "ok"
        if rep_ln and rep_ln[0] == FAIL_ID:
            rep_kind = "fail"
        elif rep_ln and rep_ln[0] == BAN_ID:
            rep_kind = "ban"
        entries.append(
            {
                "kind": "lemma" if is_zone2 else "turn",
                "cmd": txt,
                "human": pretty_print_cmd(txt),
                "bytes": ln,
                "reply": rep_txt,
                "reply_human": pretty_print_reply(rep_txt) if rep_txt else "",
                "reply_bytes": rep_ln,
                "reply_kind": rep_kind,
            }
        )
        i += 2 if rep_ln else 1
    return entries


def parse_three_zone_snapshot(snapshot_tokens: list[int]) -> dict[str, Any]:
    """Split a live `tracett_core.Session.snapshot_tokens()` into Zone 1 / Zone 2 / Zone 3."""
    z1_toks: list[int] = []
    z2_toks: list[int] = []
    z3_toks: list[int] = []
    section = 1
    has_eos = False
    for t in snapshot_tokens:
        if t == BOS_ID or t == PAD_ID:
            continue
        if t == EOS_ID:
            has_eos = True
            continue
        if t == Z2_ID:
            section = 2
            continue
        if t == Z3_ID:
            section = 3
            continue
        if section == 1:
            z1_toks.append(t)
        elif section == 2:
            z2_toks.append(t)
        else:
            z3_toks.append(t)

    return {
        "total_tokens": len(snapshot_tokens),
        "has_eos": has_eos,
        "zone1": _group_zone_entries(_split_lines_tokens(z1_toks), is_zone2=False),
        "zone2": _group_zone_entries(_split_lines_tokens(z2_toks), is_zone2=True),
        "zone3": _group_zone_entries(_split_lines_tokens(z3_toks), is_zone2=False),
    }


def _extract_first_wit_val(text: str) -> tuple[str, str] | None:
    """Extract `(var_sigil, raw_val_expr)` from `WIT [ ^0 := <expr> ; ]`."""
    m = re.search(r"WIT\s*\[(.*)\]", text)
    if not m:
        return None
    body = m.group(1).strip()
    parts = [p.strip() for p in body.split(";") if p.strip()]
    if not parts:
        return None
    sp = _split_top_level(parts[0], ":=")
    if sp:
        return sp[0].strip(), sp[1].strip()
    return "^0", parts[0].strip()


def evaluate_wit_counterexample(
    zone1_entries: list[dict[str, Any]],
    zone2_entries: list[dict[str, Any]],
    zone3_entries: list[dict[str, Any]],
    wit_source_text: str,
) -> dict[str, Any] | None:
    """Use a shadow `tracett_core.Session` to evaluate `L0(wit)` vs `run(@k)(wit)` live."""
    extracted = _extract_first_wit_val(wit_source_text)
    if extracted is None:
        return None
    wit_var, wit_val = extracted

    # Collect LEARN cmds from Z1/Z2 and latest STEP @k : (Code ...) from Z3 (or BAN expr!)
    learn_cmds: list[str] = []
    for e in zone1_entries + zone2_entries:
        if e["cmd"].startswith("LEARN "):
            learn_cmds.append(e["cmd"])
    if not learn_cmds:
        return None

    cand_slot = "@0"
    cand_step_cmd: str | None = None
    # Check Z3 for latest Code STEP
    for e in reversed(zone3_entries):
        if e["cmd"].startswith("STEP ") and "(Code " in e["cmd"] and ":= ?" not in e["cmd"]:
            m_slot = re.match(r"STEP\s+(@\d+)\s*:", e["cmd"])
            if m_slot:
                cand_slot = m_slot.group(1)
                cand_step_cmd = e["cmd"]
                break
    # Fallback: if wit_source_text itself is a BAN with a Code expression, materialize it as STEP
    if cand_step_cmd is None and wit_source_text.startswith("BAN "):
        fail_idx = wit_source_text.find(" FAIL ")
        head_part = wit_source_text[4:fail_idx].strip() if fail_idx >= 0 else wit_source_text[4:].strip()
        if "(Code " in head_part and ":= _" not in head_part:
            cand_step_cmd = "STEP " + head_part
            m_slot = re.match(r"(@\d+)\s*:", head_part)
            if m_slot:
                cand_slot = m_slot.group(1)

    shadow = tracett_core.Session(max_turns=32)
    for lc in learn_cmds:
        if shadow.step_str(lc).startswith("FAIL"):
            return None
    shadow.step_str("GOAL ?0 : Top")

    res_spec = shadow.step_str(f"EVAL (L0 {wit_val})")
    spec_out_raw = res_spec[4:].strip() if res_spec.startswith("RES ") else None

    cand_out_raw: str | None = None
    if cand_step_cmd is not None:
        if not shadow.step_str(cand_step_cmd).startswith("FAIL"):
            res_cand = shadow.step_str(f"EVAL (run {cand_slot} {wit_val})")
            if res_cand.startswith("RES "):
                cand_out_raw = res_cand[4:].strip()

    if spec_out_raw is None and cand_out_raw is None:
        return None

    return {
        "wit_var": wit_var,
        "wit_raw": wit_val,
        "wit_human": pretty_print_term(_parse_single_expr(wit_val), []),
        "spec_raw": spec_out_raw,
        "spec_human": pretty_print_term(_parse_single_expr(spec_out_raw), []) if spec_out_raw else None,
        "cand_slot": cand_slot,
        "cand_raw": cand_out_raw,
        "cand_human": pretty_print_term(_parse_single_expr(cand_out_raw), []) if cand_out_raw else None,
        "mismatch": bool(spec_out_raw and cand_out_raw and spec_out_raw != cand_out_raw),
    }


# ============================================================================
# Checkpoint Auto-Discovery & Live Model Assistant
# ============================================================================

def infer_checkpoint_metadata(ckpt_path: Path) -> dict[str, Any]:
    """Inspect a `.pt` checkpoint on CPU to detect architecture, training stage, and native flags."""
    name = ckpt_path.stem
    lower = name.lower()
    is_grpo = "grpo" in lower
    default_strip_wit = "no_wit" in lower or "nowit" in lower
    default_flat_cot = "flat_cot" in lower or "flatcot" in lower
    inferred_backend = (
        "joint_ab"
        if ("joint_ab" in lower or "joint" in lower)
        else "lean"
        if ("track_b" in lower or "lean" in lower)
        else "track_a"
    )

    meta: dict[str, Any] = {
        "name": ckpt_path.name,
        "path": str(ckpt_path),
        "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 1),
        "stage": "GRPO" if is_grpo else "SFT",
        "backend": inferred_backend,
        "use_mudd": True,
        "use_xsa": True,
        "default_strip_wit": default_strip_wit,
        "default_flat_cot": default_flat_cot,
        "val_loss": None,
        "grpo_step": None,
        "tags": [],
    }
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = raw.get("model_config") or {}
        if "use_mudd" in mcfg:
            meta["use_mudd"] = bool(mcfg["use_mudd"])
        if "use_xsa" in mcfg:
            meta["use_xsa"] = bool(mcfg["use_xsa"])
        if raw.get("backend") in ("track_a", "lean", "joint_ab"):
            meta["backend"] = str(raw["backend"])
        if "strip_wit" in raw:
            meta["default_strip_wit"] = bool(raw["strip_wit"])
        if "flat_cot" in raw:
            meta["default_flat_cot"] = bool(raw["flat_cot"])
        if raw.get("val_loss") is not None:
            meta["val_loss"] = round(float(raw["val_loss"]), 4)
        if raw.get("grpo_step") is not None:
            meta["grpo_step"] = int(raw["grpo_step"])
            meta["stage"] = "GRPO"
        del raw
    except Exception:
        pass

    tags: list[str] = [meta["stage"]]
    if meta["backend"] == "joint_ab":
        tags.append("Joint A+B")
    elif meta["backend"] == "lean":
        tags.append("Track-B")
    if meta["default_flat_cot"]:
        tags.append("flat_cot")
    elif meta["default_strip_wit"]:
        tags.append("no_wit")
    else:
        tags.append("WIT")

    if not meta["use_mudd"] and not meta["use_xsa"]:
        tags.append("plain")
    elif meta["use_mudd"] and not meta["use_xsa"]:
        tags.append("mudd_only")
    elif not meta["use_mudd"] and meta["use_xsa"]:
        tags.append("xsa_only")
    else:
        tags.append("MUDD+XSA")

    meta["tags"] = tags
    return meta


def discover_checkpoints(checkpoints_dir: str | Path) -> list[dict[str, Any]]:
    p = Path(checkpoints_dir)
    if not p.exists():
        return []
    files = sorted(p.glob("*.pt"), key=lambda x: x.name)
    return [infer_checkpoint_metadata(f) for f in files]


@dataclass
class ModelManager:
    """Manages loading/unloading a single `TraceTTLM` checkpoint cleanly across CPU/CUDA."""

    checkpoints_dir: Path
    loaded_path: str | None = None
    loaded_device: str = "cpu"
    model: Any = None
    ckpt_meta: dict[str, Any] | None = None
    _catalog_cache: list[dict[str, Any]] | None = None

    def list_checkpoints(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if self._catalog_cache is None or refresh:
            self._catalog_cache = discover_checkpoints(self.checkpoints_dir)
        return self._catalog_cache

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self.loaded_path = None
        self.ckpt_meta = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_loaded(self, ckpt_name_or_path: str, device: str = "cpu") -> Any:
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        target = Path(ckpt_name_or_path)
        if not target.is_absolute():
            cand = self.checkpoints_dir / target
            if cand.exists():
                target = cand
        target_str = str(target.resolve())
        if not target.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_name_or_path}")

        if self.model is not None and self.loaded_path == target_str and self.loaded_device == device:
            return self.model

        self.unload()
        model, raw_meta = load_checkpoint(target, device=device)
        model.eval()
        self.model = model
        self.loaded_path = target_str
        self.loaded_device = device
        self.ckpt_meta = raw_meta
        return self.model

    @torch.inference_mode()
    def predict_next_command(
        self,
        session: Any,
        *,
        flat_history: list[int],
        ckpt_name: str,
        device: str = "cpu",
        temperature: float = 0.0,
        top_p: float = 0.95,
        strip_wit: bool = False,
        flat_cot: bool = False,
        max_cmd_tokens: int = 140,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate one logit-masked command from the active checkpoint without mutating `session`."""
        t0 = time.time()
        model = self.ensure_loaded(ckpt_name, device=device)
        dev_obj = torch.device(self.loaded_device)
        use_amp = dev_obj.type == "cuda"
        amp_dtype = torch.float16 if use_amp else torch.float32
        max_seq_len = int(model.config.max_seq_len)

        raw_snap = list(session.snapshot_tokens())
        zone3_empty = bool(raw_snap and raw_snap[-1] == Z3_ID)
        prompt = list(flat_history) if flat_cot else list(raw_snap)
        if strip_wit:
            prompt = strip_wit_from_tokens(prompt)
        max_prompt_cap = max(1, max_seq_len - min(max_cmd_tokens, max_seq_len - 1) - 1)
        if len(prompt) > max_prompt_cap:
            prompt = [BOS_ID] + prompt[-(max_prompt_cap - 1) :]

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) if seed is not None else random.randint(1, 2**31 - 1))

        inp = torch.tensor([prompt], dtype=torch.long, device=dev_obj)
        with torch.amp.autocast(device_type=dev_obj.type, dtype=amp_dtype, enabled=use_amp):
            logits, kv_cache = model(inp, use_cache=True)
        next_logits = logits[0, -1, :].float().cpu()

        cmd_tokens: list[int] = []
        step_budget = min(max_cmd_tokens, max_seq_len - len(prompt) - 1)
        for step_idx in range(step_budget):
            mask = session.logit_mask(cmd_tokens)
            if not cmd_tokens:
                if mask[FOCUS_ID] and not any(session.logit_mask([FOCUS_ID])):
                    mask[FOCUS_ID] = False
                if mask[BACK_ID] and zone3_empty:
                    mask[BACK_ID] = False
            if not any(mask):
                break
            if step_idx == step_budget - 1 and mask[NEWLINE_ID]:
                break

            mask_t = torch.tensor(mask, dtype=torch.bool)
            work = next_logits.masked_fill(~mask_t, float("-inf"))
            if temperature <= 0.0:
                tok = int(torch.argmax(work).item())
            else:
                probs = F.softmax(work / float(temperature), dim=-1)
                if 0.0 < top_p < 1.0:
                    sp, sidx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sp, dim=-1)
                    keep = (cum - sp) < top_p
                    keep[0] = True
                    filt = sp.masked_fill(~keep, 0.0)
                    denom = float(filt.sum().item())
                    if denom > 0.0:
                        filt = filt / denom
                    pos = int(torch.multinomial(filt, num_samples=1, generator=gen).item())
                    tok = int(sidx[pos].item())
                else:
                    tok = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

            if tok == NEWLINE_ID:
                break
            cmd_tokens.append(tok)
            if step_idx + 1 >= step_budget:
                break

            tok_t = torch.tensor([[tok]], dtype=torch.long, device=dev_obj)
            cur_pos = torch.tensor([[len(prompt) + step_idx]], dtype=torch.long, device=dev_obj)
            with torch.amp.autocast(device_type=dev_obj.type, dtype=amp_dtype, enabled=use_amp):
                step_logits, kv_cache = model(tok_t, position_ids=cur_pos, kv_cache=kv_cache, use_cache=True)
            next_logits = step_logits[0, -1, :].float().cpu()

        cmd_text = tracett_core.py_detokenize(cmd_tokens)
        return {
            "cmd": cmd_text,
            "human": pretty_print_cmd(cmd_text),
            "tokens": cmd_tokens,
            "prompt_tokens": len(prompt),
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
            "device": self.loaded_device,
            "strip_wit": strip_wit,
            "flat_cot": flat_cot,
        }


# ============================================================================
# Live Workbench Session State & Problem Catalog
# ============================================================================

WORKBENCH_DATASET_SPECS: dict[str, dict[str, str | None]] = {
    "sft_v1": {
        "label": "Track A: Frozen ID Eval (sft_v1)",
        "backend": "track_a",
        "rel_path": "data/sft_v1/eval_problems.jsonl",
    },
    "sft_v2_ood": {
        "label": "Track A: Frozen OOD Eval (sft_v2)",
        "backend": "track_a",
        "rel_path": "data/sft_v2/ood_eval_problems.jsonl",
    },
    "track_b_id": {
        "label": "Track B (Lean 4): Frozen ID Eval (500)",
        "backend": "lean",
        "rel_path": "data/track_b_v1/eval_problems.jsonl",
    },
    "track_b_ood": {
        "label": "Track B (Lean 4): Frozen OOD Eval (180)",
        "backend": "lean",
        "rel_path": "data/track_b_v1/ood_eval_problems.jsonl",
    },
    "lean_init_30": {
        "label": "Track B (Lean 4): Init.Core / Init.Data (30)",
        "backend": "lean",
        "rel_path": None,
    },
}


@dataclass
class WorkbenchState:
    """Holds the active `tracett_core.Session`, problem metadata, history, and model manager."""

    root_dir: Path
    checkpoints_dir: Path | None = None
    backend: str = "track_a"
    session: Any = None
    problem: dict[str, Any] = field(default_factory=dict)
    flat_history: list[int] = field(default_factory=list)
    turn_log: list[dict[str, Any]] = field(default_factory=list)
    last_event: dict[str, Any] = field(default_factory=dict)
    known_holes: dict[str, dict[str, Any]] = field(default_factory=dict)
    model_manager: ModelManager | None = None
    _datasets_cache: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        ckpt_dir = self.checkpoints_dir or (self.root_dir / "checkpoints")
        self.model_manager = ModelManager(checkpoints_dir=ckpt_dir)
        self.load_problem(SPEC_WORKED_EXAMPLES[0])

    def _load_dataset_source(self, key: str) -> list[dict[str, Any]]:
        if key not in self._datasets_cache:
            spec = WORKBENCH_DATASET_SPECS.get(key)
            rows: list[dict[str, Any]] = []
            if key == "lean_init_30":
                from tracett_lm.lean_bench_transfer import LEAN_INIT_TRANSFER_BENCHMARK

                rows = [dict(r) for r in LEAN_INIT_TRANSFER_BENCHMARK]
            elif spec is not None and spec["rel_path"]:
                path = self.root_dir / spec["rel_path"]
                if path.exists():
                    with path.open("r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                rows.append(json.loads(line))
            self._datasets_cache[key] = rows
        return self._datasets_cache[key]

    def get_catalog(self) -> dict[str, Any]:
        datasets_payload: dict[str, Any] = {}
        for key, spec in WORKBENCH_DATASET_SPECS.items():
            rows = self._load_dataset_source(key)
            datasets_payload[key] = {
                "label": spec["label"],
                "backend": spec["backend"],
                "count": len(rows),
                "families": sorted({r["family"] for r in rows}),
            }
        assert self.model_manager is not None
        return {
            "worked_examples": [
                {
                    "id": ex["id"],
                    "title": ex["title"],
                    "family": ex["family"],
                    "backend": ex.get("backend", "track_a"),
                    "description": ex["description"],
                    "num_walkthrough_steps": len(ex["walkthrough"]),
                }
                for ex in SPEC_WORKED_EXAMPLES
            ],
            "backends": [
                {"id": "track_a", "label": "Track A (Rust Kernel)"},
                {"id": "lean", "label": "Track B (Lean 4 MetaM)"},
            ],
            "datasets": datasets_payload,
            "checkpoints": self.model_manager.list_checkpoints(),
            "search_strategies": SEARCH_STRATEGIES,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vocab": [{"id": i, "text": s} for i, s in enumerate(TOKEN_STRS)],
            "palette_groups": VOCAB_PALETTE_GROUPS,
        }

    def list_dataset_problems(
        self,
        source: str,
        *,
        family: str | None = None,
        query: str | None = None,
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        rows = self._load_dataset_source(source)
        out: list[dict[str, Any]] = []
        q = (query or "").strip().lower()
        for idx, r in enumerate(rows):
            if family and r.get("family") != family:
                continue
            if q and q not in r.get("id", "").lower() and q not in " ".join(r.get("setup_cmds", [])).lower():
                continue
            setup = r.get("setup_cmds", [])
            preview_cmd = next((c for c in setup if c.startswith("GOAL ")), setup[0] if setup else "")
            out.append(
                {
                    "index": idx,
                    "id": r["id"],
                    "family": r["family"],
                    "preview": pretty_print_cmd(preview_cmd),
                }
            )
            if len(out) >= limit:
                break
        return out

    def load_problem_by_ref(
        self,
        *,
        source: str,
        problem_id: str | None = None,
        family: str | None = None,
        random_pick: bool = False,
        setup_cmds: list[str] | None = None,
        title: str | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        if source == "spec":
            match = next((ex for ex in SPEC_WORKED_EXAMPLES if ex["id"] == problem_id), SPEC_WORKED_EXAMPLES[0])
            return self.load_problem(match, backend=backend)

        if source == "custom":
            cmds = [c.strip() for c in (setup_cmds or []) if c.strip()]
            if not cmds:
                raise ValueError("Provide at least one setup command (e.g. LEARN L0 ... and GOAL ?0 ...).")
            eff_backend = backend or "track_a"
            return self.load_problem(
                {
                    "id": "custom",
                    "title": title or "Custom Problem",
                    "family": "custom",
                    "backend": eff_backend,
                    "description": f"User-authored TraceTT v11 setup commands ({eff_backend}).",
                    "setup_cmds": cmds,
                    "walkthrough": [],
                },
                backend=eff_backend,
            )

        spec = WORKBENCH_DATASET_SPECS.get(source)
        if spec is None:
            raise ValueError(f"Unknown problem source: {source!r}")
        rows = self._load_dataset_source(source)
        pool = [r for r in rows if not family or r.get("family") == family]
        if not pool:
            raise ValueError(f"No problems found in {source} for family={family!r}")
        if random_pick:
            row = random.choice(pool)
        else:
            row = next((r for r in pool if r["id"] == problem_id), pool[0])
        walkthrough = [{"cmd": c, "hint": f"Gold step {i + 1}"} for i, c in enumerate(row.get("gold_cmds", []))]
        default_backend = str(row.get("backend") or spec["backend"] or "track_a")
        return self.load_problem(
            {
                "id": row["id"],
                "title": f"{row['id']} ({row['family']})",
                "family": row["family"],
                "backend": default_backend,
                "description": f"Held-out problem from {spec['label']} / {row['family']}.",
                "setup_cmds": list(row["setup_cmds"]),
                "walkthrough": walkthrough,
            },
            backend=backend or default_backend,
        )

    def load_problem(self, prob: dict[str, Any], *, backend: str | None = None) -> dict[str, Any]:
        eff_backend = backend or prob.get("backend") or "track_a"
        if eff_backend not in ("track_a", "lean"):
            raise ValueError(f"Unsupported backend {eff_backend!r} (expected 'track_a' or 'lean').")
        try:
            sess = tracett_core.Session(max_turns=128, smt_timeout_ms=5000, backend=eff_backend)
        except Exception as exc:
            if eff_backend == "lean":
                raise RuntimeError(
                    f"Failed to initialize Lean 4 backend: {exc} "
                    "(ensure Lean 4 is installed and built via `cd lean && lake build`)."
                ) from exc
            raise
        known_holes: dict[str, dict[str, Any]] = {}
        for cmd in prob["setup_cmds"]:
            rep = sess.step_str(cmd)
            if rep.startswith("FAIL"):
                raise ValueError(f"Setup command failed on backend={eff_backend!r}: {cmd!r} -> {rep!r}")
            if cmd.startswith("GOAL "):
                sp = _split_top_level(cmd[5:].strip(), ":")
                if sp:
                    hid, gty = sp
                    known_holes[hid.strip()] = {
                        "id": hid.strip(),
                        "goal": gty.strip(),
                        "human": pretty_print_term(_parse_single_expr(gty.strip()), []),
                        "ctx": [],
                        "status": "open",
                    }
        self.backend = eff_backend
        self.session = sess
        self.problem = {**prob, "backend": eff_backend}
        self.flat_history = list(sess.snapshot_tokens())
        self.turn_log = []
        self.known_holes = known_holes
        kernel_label = "Lean 4 MetaM" if eff_backend == "lean" else "Rust Track-A"
        self.last_event = {
            "kind": "init",
            "title": f"Problem loaded into Zone 1 ({kernel_label})",
            "detail": prob.get("description", "Ready for your first command or a model suggestion."),
            "flash_z3": False,
            "pop_z2": False,
            "wit_eval": None,
        }
        return self.get_state()

    def reset(self) -> dict[str, Any]:
        return self.load_problem(self.problem, backend=self.backend)

    def run_model_search(
        self,
        *,
        ckpt_name: str,
        strategy: str = "bfs_tree",
        budget: int = 64,
        device: str = "cpu",
        wit_policy: str | None = None,
        strip_wit: bool = False,
        branch_factor: int = 4,
        max_turns: int = 16,
        max_cmd_tokens: int = 120,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one of the Phase 6.2 test-time search arms on the loaded problem and replay if solved."""
        assert self.model_manager is not None
        if strategy not in ("best_of_n", "ban_escalation", "bfs_tree"):
            raise ValueError(
                f"Unknown search strategy {strategy!r} (expected 'best_of_n', 'ban_escalation', or 'bfs_tree')."
            )
        eff_budget = max(4, min(512, int(budget)))
        eff_branch = max(2, min(8, int(branch_factor)))
        eff_max_turns = max(4, min(32, int(max_turns)))
        eff_max_cmd_toks = max(16, min(160, int(max_cmd_tokens)))
        eff_wit = wit_policy if wit_policy in ("all", "latest_1", "none") else ("none" if strip_wit else "latest_1")
        eff_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)

        model = self.model_manager.ensure_loaded(ckpt_name, device=device)
        eff_device = self.model_manager.loaded_device

        prob = {
            "id": str(self.problem.get("id") or "workbench"),
            "family": str(self.problem.get("family") or "custom"),
            "setup_cmds": list(self.problem.get("setup_cmds") or []),
        }
        if not prob["setup_cmds"]:
            raise ValueError("No problem loaded to search.")

        t0 = time.time()
        if strategy == "best_of_n":
            if eff_budget <= 16:
                k_ladder: tuple[int, ...] = (1, 4)
            elif eff_budget <= 64:
                k_ladder = (1, 4, 16)
            else:
                k_ladder = (1, 4, 16, 64)
            rep = run_arm_a_best_of_n(
                model,
                [prob],
                backend=self.backend,
                wit_policy=eff_wit,
                k_ladder=k_ladder,
                budgets=(eff_budget,),
                max_turns=eff_max_turns,
                max_cmd_tokens=eff_max_cmd_toks,
                batch_episodes=16,
                stop_at_budget=True,
                device=eff_device,
                seed=eff_seed,
            )
        elif strategy == "ban_escalation":
            rep = run_arm_b_ban_escalation(
                model,
                [prob],
                backend=self.backend,
                wit_policy=eff_wit,
                budgets=(eff_budget,),
                attempt_turns=min(12, eff_max_turns),
                max_cmd_tokens=eff_max_cmd_toks,
                batch_problems=1,
                device=eff_device,
                seed=eff_seed,
            )
        else:
            rep = run_arm_c_bfs_tree(
                model,
                [prob],
                backend=self.backend,
                wit_policy=eff_wit,
                budgets=(eff_budget,),
                branch_factor=eff_branch,
                max_depth=eff_max_turns,
                max_cmd_tokens=eff_max_cmd_toks,
                batch_problems=1,
                device=eff_device,
                seed=eff_seed,
            )

        elapsed_s = round(time.time() - t0, 3)
        outcome = rep["problem_outcomes"][0]
        passed = bool(outcome.get("passed"))
        win_toks = outcome.get("winning_cmd_tokens")
        replayed_turns = 0

        if passed and win_toks:
            self.reset()
            for cmd_toks in win_toks:
                self.execute_command(cmd_tokens=cmd_toks)
                replayed_turns += 1
            if self.last_event:
                self.last_event["detail"] = (
                    f"{self.last_event.get('detail', '')} "
                    f"(Found via {strategy} in {outcome.get('steps_to_solve')} kernel steps, {elapsed_s}s; "
                    f"replayed {replayed_turns} turns.)"
                ).strip()

        search_summary = {
            "strategy": strategy,
            "budget": eff_budget,
            "wit_policy": eff_wit,
            "device": eff_device,
            "passed": passed,
            "steps_to_solve": outcome.get("steps_to_solve"),
            "total_steps": int(outcome.get("total_steps", 0)),
            "total_gen_tokens": int(outcome.get("total_gen_tokens", 0)),
            "elapsed_s": elapsed_s,
            "attempt_solved": outcome.get("attempt_solved"),
            "ban_escalations": outcome.get("ban_escalations"),
            "nodes_expanded": outcome.get("nodes_expanded"),
            "pruned_fails": outcome.get("pruned_fails"),
            "pure_tracked_axioms": int(outcome.get("pure_tracked_axioms", 0)),
            "winning_cmds": outcome.get("winning_cmds"),
            "replayed_turns": replayed_turns,
        }
        return {"search": search_summary, "state": self.get_state()}

    def execute_command(self, cmd_str: str | None = None, cmd_tokens: list[int] | None = None) -> dict[str, Any]:
        t0 = time.time()
        focus_before = self.session.focus
        if cmd_tokens is not None:
            toks = [int(t) for t in cmd_tokens if int(t) != NEWLINE_ID]
            cmd_text = tracett_core.py_detokenize(toks)
            rep_raw, rep_text = self.session.step_tokens(toks)
            rep_toks = list(rep_raw)
        else:
            raw = (cmd_str or "").strip()
            if not raw:
                raise ValueError("Empty command")
            cmd_text = raw
            try:
                toks = list(tracett_core.py_tokenize(raw))
                rep_raw, rep_text = self.session.step_tokens(toks)
                rep_toks = list(rep_raw)
            except ValueError:
                # Let kernel return canonical FAIL E_TERM if surface text fails tokenization
                rep_text = self.session.step_str(raw)
                toks = []
                rep_toks = list(tracett_core.py_tokenize(rep_text))

        dt_ms = round((time.time() - t0) * 1000.0, 2)
        if toks:
            self.flat_history.extend(toks)
            self.flat_history.append(NEWLINE_ID)
            self.flat_history.extend(rep_toks)
            self.flat_history.append(NEWLINE_ID)

        snap_parsed = parse_three_zone_snapshot(list(self.session.snapshot_tokens()))
        is_back = bool(rep_text.startswith("BAN "))
        is_fail = bool(rep_text.startswith("FAIL "))
        is_res = bool(rep_text.startswith("RES "))
        is_qed = bool(self.session.succeeded)

        # Update known_holes cleanly
        if is_back:
            # Rebuild known holes from Zone-1 GOAL + surviving Zone-3 OK [...] replies
            self._rebuild_known_holes(snap_parsed)
        else:
            spawned = _parse_ok_goal_headers(rep_text)
            if rep_text.startswith("OK"):
                # Mark hole refined/closed by TRY / CALL ?h / INTRO / IND / RW / UNFOLD
                m_try = re.match(r"(?:TRY|CALL)\s+(\?\d+)\s*:=", cmd_text)
                if m_try and m_try.group(1) in self.known_holes:
                    self.known_holes[m_try.group(1)]["status"] = "solved"
                elif cmd_text == "INTRO" or cmd_text.startswith(("IND ", "RW ", "UNFOLD ")):
                    if focus_before is not None and f"?{focus_before}" in self.known_holes:
                        self.known_holes[f"?{focus_before}"]["status"] = "solved"
            for g in spawned:
                self.known_holes[g["id"]] = {**g, "status": "open"}
            if is_qed:
                for h in self.known_holes.values():
                    h["status"] = "solved"

        wit_eval = None
        if self.backend == "track_a" and "WIT [" in rep_text:
            wit_eval = evaluate_wit_counterexample(
                snap_parsed["zone1"], snap_parsed["zone2"], snap_parsed["zone3"], rep_text
            )

        kind = "ok" if (is_qed or rep_text.startswith("OK") or is_res) else "warn" if is_back else "fail"
        title = (
            f"Session Succeeded — QED ({self.session.tracked_axiom_count} tracked axioms)"
            if is_qed
            else f"BACK Truncation → BAN Recorded ({dt_ms} ms)"
            if is_back
            else f"Kernel / Oracle Refutation ({dt_ms} ms)"
            if is_fail
            else f"EVAL Result ({dt_ms} ms)"
            if is_res
            else f"Command Accepted ({dt_ms} ms)"
        )
        self.last_event = {
            "kind": kind,
            "title": title,
            "cmd": cmd_text,
            "cmd_human": pretty_print_cmd(cmd_text),
            "reply": rep_text,
            "reply_human": pretty_print_reply(rep_text),
            "detail": pretty_print_reply(rep_text),
            "elapsed_ms": dt_ms,
            "flash_z3": is_back,
            "pop_z2": bool(is_back and len(snap_parsed["zone3"]) == 0),
            "wit_eval": wit_eval,
        }
        self.turn_log.append(
            {
                "turn": len(self.turn_log) + 1,
                "cmd": cmd_text,
                "reply": rep_text,
                "elapsed_ms": dt_ms,
            }
        )
        return self.get_state()

    def _rebuild_known_holes(self, snap_parsed: dict[str, Any]) -> None:
        holes: dict[str, dict[str, Any]] = {}
        for e in snap_parsed["zone1"]:
            if e["cmd"].startswith("GOAL "):
                sp = _split_top_level(e["cmd"][5:].strip(), ":")
                if sp:
                    hid, gty = sp
                    holes[hid.strip()] = {
                        "id": hid.strip(),
                        "goal": gty.strip(),
                        "human": pretty_print_term(_parse_single_expr(gty.strip()), []),
                        "ctx": [],
                        "status": "open",
                    }
        for e in snap_parsed["zone3"]:
            if e["kind"] != "turn":
                continue
            spawned = _parse_ok_goal_headers(e["reply"])
            if e["reply"].startswith("OK"):
                m_try = re.match(r"(?:TRY|CALL)\s+(\?\d+)\s*:=", e["cmd"])
                if m_try and m_try.group(1) in holes:
                    holes[m_try.group(1)]["status"] = "solved"
                elif e["cmd"] == "INTRO" or e["cmd"].startswith(("IND ", "RW ", "UNFOLD ")):
                    for hid, h in holes.items():
                        if h["status"] == "open":
                            h["status"] = "solved"
                            break
            for g in spawned:
                holes[g["id"]] = {**g, "status": "open"}
        self.known_holes = holes

    def _build_scope_entries(self, snap_parsed: dict[str, Any]) -> list[dict[str, Any]]:
        scope: list[dict[str, Any]] = []
        # 1. Global / mid-branch L* lemmas from Zone 1 & Zone 2
        for e in snap_parsed["zone1"] + snap_parsed["zone2"]:
            if e["cmd"].startswith("LEARN "):
                sp_a = _split_top_level(e["cmd"][6:].strip(), ":=")
                if sp_a:
                    sp_c = _split_top_level(sp_a[0], ":")
                    sigil = sp_c[0].strip() if sp_c else sp_a[0]
                    ty = pretty_print_term(_parse_single_expr(sp_c[1]), []) if sp_c else ""
                    scope.append({"sigil": sigil, "kind": "Lemma", "type": ty, "desc": e["human"]})
        # 2. Live @k slots in Zone 3
        for e in snap_parsed["zone3"]:
            if e["kind"] == "turn" and e["cmd"].startswith("STEP ") and e["reply"].startswith("OK"):
                sp_a = _split_top_level(e["cmd"][5:].strip(), ":=")
                if sp_a:
                    sp_c = _split_top_level(sp_a[0], ":")
                    sigil = sp_c[0].strip() if sp_c else sp_a[0]
                    ty = pretty_print_term(_parse_single_expr(sp_c[1]), []) if sp_c else ""
                    scope.append({"sigil": sigil, "kind": "Slot", "type": ty, "desc": e["human"]})
        # 3. Context variables $j on focused hole
        focus_id = self.session.focus
        if focus_id is not None:
            fh = self.known_holes.get(f"?{focus_id}")
            if fh:
                for idx, centry in enumerate(fh.get("ctx", [])):
                    sp_c = _split_top_level(centry, ":")
                    if sp_c:
                        sigil = sp_c[0].strip()
                        raw_ty = sp_c[1].strip()
                    else:
                        sigil = f"${idx}"
                        raw_ty = centry
                    scope.append(
                        {
                            "sigil": sigil,
                            "kind": "Ctx Var",
                            "type": raw_ty,
                            "desc": pretty_print_term(_parse_single_expr(raw_ty), []),
                        }
                    )
        # 4. Open holes ?h
        for hid, h in sorted(self.known_holes.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 99):
            if h["status"] == "open":
                is_f = focus_id is not None and hid == f"?{focus_id}"
                scope.append(
                    {
                        "sigil": hid,
                        "kind": "Focus Hole" if is_f else "Open Hole",
                        "type": h["goal"][:44] + ("…" if len(h["goal"]) > 44 else ""),
                        "desc": h["human"],
                    }
                )
        # 5. Latest WIT witness ^0 (if present in last event or latest Zone-2 BAN)
        wit_src = self.last_event.get("reply", "")
        if "WIT [" not in wit_src and snap_parsed["zone2"]:
            wit_src = snap_parsed["zone2"][-1]["cmd"]
        ex_wit = _extract_first_wit_val(wit_src)
        if ex_wit:
            w_var, w_val = ex_wit
            scope.append(
                {
                    "sigil": w_var,
                    "kind": "Witness",
                    "type": w_val,
                    "desc": f"Counterexample value = {pretty_print_term(_parse_single_expr(w_val), [])}",
                }
            )
        return scope

    def get_mask(self, prefix_tokens: list[int] | None = None, prefix_text: str | None = None) -> dict[str, Any]:
        toks: list[int] = []
        lex_error: str | None = None
        if prefix_tokens is not None:
            toks = [int(t) for t in prefix_tokens if 0 <= int(t) < tracett_core.USED_VOCAB_SIZE]
        elif prefix_text:
            try:
                toks = list(tracett_core.py_tokenize(prefix_text))
            except ValueError as exc:
                lex_error = str(exc)
                toks = []

        if lex_error is not None:
            return {
                "prefix_tokens": [],
                "prefix_text": prefix_text or "",
                "legal_ids": [],
                "legal_count": 0,
                "lex_error": lex_error,
            }

        mask = list(self.session.logit_mask(toks))
        legal_ids = [i for i in range(tracett_core.USED_VOCAB_SIZE) if mask[i]]
        return {
            "prefix_tokens": toks,
            "prefix_text": tracett_core.py_detokenize(toks) if toks else "",
            "legal_ids": legal_ids,
            "legal_count": len(legal_ids),
            "lex_error": None,
        }

    def get_state(self) -> dict[str, Any]:
        snap_toks = list(self.session.snapshot_tokens())
        snap_parsed = parse_three_zone_snapshot(snap_toks)
        focus_id = self.session.focus

        holes_list: list[dict[str, Any]] = []
        for hid, h in sorted(self.known_holes.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 99):
            is_f = focus_id is not None and hid == f"?{focus_id}"
            status = "solved" if self.session.succeeded else ("open" if is_f else h["status"])
            holes_list.append({**h, "focus": is_f, "status": status})

        # Next suggested walkthrough hint (if problem has walkthrough steps)
        wt = self.problem.get("walkthrough", [])
        next_hint = None
        if wt and not self.session.succeeded:
            idx = min(len(self.turn_log), len(wt) - 1)
            next_hint = {"index": idx, "total": len(wt), **wt[idx]}

        assert self.model_manager is not None
        return {
            "backend": self.backend,
            "problem": {
                "id": self.problem.get("id", ""),
                "title": self.problem.get("title", ""),
                "family": self.problem.get("family", ""),
                "backend": self.problem.get("backend", self.backend),
                "description": self.problem.get("description", ""),
                "setup_cmds": self.problem.get("setup_cmds", []),
                "walkthrough_len": len(wt),
            },
            "next_hint": next_hint,
            "turn": len(self.turn_log),
            "total_kernel_turns": int(self.session.total_turns),
            "focus": focus_id,
            "succeeded": bool(self.session.succeeded),
            "terminated": bool(self.session.terminated),
            "tracked_axiom_count": int(self.session.tracked_axiom_count),
            "snapshot": snap_parsed,
            "snapshot_text": self.session.snapshot_text(),
            "holes": holes_list,
            "scope": self._build_scope_entries(snap_parsed),
            "last_event": self.last_event,
            "mask_empty": self.get_mask([]),
            "loaded_model": {
                "path": self.model_manager.loaded_path,
                "name": Path(self.model_manager.loaded_path).name if self.model_manager.loaded_path else None,
                "device": self.model_manager.loaded_device,
            },
        }


# ============================================================================
# Stdlib HTTP Server & JSON API
# ============================================================================

def make_workbench_handler(state: WorkbenchState) -> type[BaseHTTPRequestHandler]:
    html_bytes = render_workbench_html().encode("utf-8")

    class WorkbenchHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean unless verbose
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return

                if path == "/api/catalog":
                    with state._lock:
                        self._send_json(state.get_catalog())
                    return

                if path == "/api/state":
                    with state._lock:
                        self._send_json(state.get_state())
                    return

                if path == "/api/problems":
                    source = qs.get("source", ["sft_v1"])[0]
                    family = qs.get("family", [None])[0] or None
                    query = qs.get("q", [None])[0] or None
                    limit = int(qs.get("limit", ["80"])[0])
                    with state._lock:
                        items = state.list_dataset_problems(source, family=family, query=query, limit=limit)
                    self._send_json({"source": source, "items": items})
                    return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
                with state._lock:
                    if path == "/api/problem/load":
                        res = state.load_problem_by_ref(
                            source=body.get("source", "spec"),
                            problem_id=body.get("id"),
                            family=body.get("family") or None,
                            random_pick=bool(body.get("random", False)),
                            setup_cmds=body.get("setup_cmds"),
                            title=body.get("title"),
                            backend=body.get("backend") or None,
                        )
                        self._send_json(res)
                        return

                    if path == "/api/session/reset":
                        self._send_json(state.reset())
                        return

                    if path == "/api/session/step":
                        res = state.execute_command(
                            cmd_str=body.get("cmd"),
                            cmd_tokens=body.get("tokens"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/session/mask":
                        res = state.get_mask(
                            prefix_tokens=body.get("tokens"),
                            prefix_text=body.get("text"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/model/unload":
                        assert state.model_manager is not None
                        state.model_manager.unload()
                        self._send_json(state.get_state())
                        return

                    if path == "/api/model/suggest":
                        assert state.model_manager is not None
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        pred = state.model_manager.predict_next_command(
                            state.session,
                            flat_history=state.flat_history,
                            ckpt_name=ckpt,
                            device=body.get("device", "cpu"),
                            temperature=float(body.get("temperature", 0.0)),
                            strip_wit=bool(body.get("strip_wit", False)),
                            flat_cot=bool(body.get("flat_cot", False)),
                            seed=body.get("seed"),
                        )
                        self._send_json({"suggestion": pred, "state": state.get_state()})
                        return

                    if path == "/api/model/step":
                        assert state.model_manager is not None
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        if state.session.terminated:
                            self._send_json({"suggestion": None, "state": state.get_state()})
                            return
                        pred = state.model_manager.predict_next_command(
                            state.session,
                            flat_history=state.flat_history,
                            ckpt_name=ckpt,
                            device=body.get("device", "cpu"),
                            temperature=float(body.get("temperature", 0.0)),
                            strip_wit=bool(body.get("strip_wit", False)),
                            flat_cot=bool(body.get("flat_cot", False)),
                            seed=body.get("seed"),
                        )
                        new_state = state.execute_command(cmd_tokens=pred["tokens"])
                        self._send_json({"suggestion": pred, "state": new_state})
                        return

                    if path == "/api/model/search":
                        ckpt = body.get("checkpoint")
                        if not ckpt:
                            raise ValueError("Select a checkpoint first")
                        res = state.run_model_search(
                            ckpt_name=ckpt,
                            strategy=str(body.get("strategy", "bfs_tree")),
                            budget=int(body.get("budget", 64)),
                            device=str(body.get("device", "cpu")),
                            wit_policy=body.get("wit_policy") or None,
                            strip_wit=bool(body.get("strip_wit", False)),
                            branch_factor=int(body.get("branch_factor", 4)),
                            max_turns=int(body.get("max_turns", 16)),
                            max_cmd_tokens=int(body.get("max_cmd_tokens", 120)),
                            seed=body.get("seed"),
                        )
                        self._send_json(res)
                        return

                    if path == "/api/pretty":
                        txt = str(body.get("cmd", ""))
                        self._send_json({"cmd": txt, "human": pretty_print_cmd(txt)})
                        return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return WorkbenchHandler


def create_workbench_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    root_dir: str | Path = ".",
    checkpoints_dir: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, WorkbenchState]:
    state = WorkbenchState(
        root_dir=Path(root_dir).resolve(),
        checkpoints_dir=Path(checkpoints_dir).resolve() if checkpoints_dir else None,
    )
    handler = make_workbench_handler(state)
    server = ThreadingHTTPServer((host, port), handler)
    return server, state


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Local TraceTT Language Workbench")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root-dir", type=str, default=".")
    p.add_argument("--checkpoints-dir", type=str, default=None)
    args = p.parse_args()

    server, state = create_workbench_server(
        host=args.host,
        port=args.port,
        root_dir=args.root_dir,
        checkpoints_dir=args.checkpoints_dir,
    )
    assert state.model_manager is not None
    ckpts = state.model_manager.list_checkpoints()
    print(
        f"TraceTT Workbench listening on http://{args.host}:{args.port} "
        f"({len(ckpts)} checkpoints discovered, CUDA={'available' if torch.cuda.is_available() else 'CPU-only'})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down TraceTT Workbench...", flush=True)
    finally:
        server.server_close()
        state.model_manager.unload()


if __name__ == "__main__":
    main()
