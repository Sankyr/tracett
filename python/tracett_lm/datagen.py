"""Procedural Track-A BV Superoptimization Generator & Stage-1 SFT Segment Extractor.

Generates canonical TraceTT v11 Track-A bitvector superoptimization problems and
realistic search/fail/BACK/BAN/WIT trajectories across 4 problem families:
  1. `unary_bithack`: Unary BV8/BV16/BV32/BV64 arithmetic & bit-hacks
  2. `multi_arg_dag`: Multi-arg `sig` DAGs with `c_let` sharing & factoring
  3. `cross_width`: Cross-width BV8/BV16/BV32/BV64 extract/concat/zext/sext ops
  4. `modular_cut`: Modular decomposition via local cuts (`STEP @0 : ... := ?1`)
     and `c_app` (including aborted buggy cuts and child-`BACK` traces where an
     earlier Zone-3 `STEP` survives across `BACK`).

Also implements the exact Stage-1 mutation-boundary prefix-deduplicated SFT
segment extractor (`extract_sft_segments`) and disjoint dataset shard writer
(`generate_dataset`).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import torch
import tracett_core

# --- Frozen TraceTT v11 Token Constants (crates/tracett-core/src/vocab.rs) ---
TOK_PAD = 0
TOK_BOS = 1
TOK_EOS = 2
TOK_Z2 = 3
TOK_Z3 = 4
TOK_LBRACK = 7
TOK_RBRACK = 8
TOK_NEWLINE = 14
TOK_GOAL = 15
TOK_STEP = 21
TOK_TRY = 22
TOK_EVAL = 23
TOK_CALL = 24
TOK_LEARN = 25
TOK_BACK = 26
TOK_QED = 27
TOK_UNDERSCORE = 28
TOK_OK = 29
TOK_RES = 30
TOK_FAIL = 31
TOK_WIT = 32
TOK_BAN = 33
TOK_LEM0 = 121
TOK_LEM15 = 136
TOK_LEM_PLUS = 174
TOK_O_SMT = 247
TOK_O_FUZZ = 251

BV_WIDTHS: tuple[int, ...] = (8, 16, 32, 64)
BV_TYPE_NAMES: dict[int, str] = {8: "BV8", 16: "BV16", 32: "BV32", 64: "BV64"}
FAMILIES: tuple[str, ...] = (
    "unary_bithack",
    "multi_arg_dag",
    "cross_width",
    "modular_cut",
)


# ---------------------------------------------------------------------------
# Canonical v11 Syntax Formatting Helpers
# ---------------------------------------------------------------------------

def fmt_nat(n: int) -> str:
    """Format a non-negative integer as a canonical TraceTT v11 NatLit."""
    if n < 0:
        raise ValueError(f"NatLit must be >= 0, got {n}")
    if n <= 15:
        return f"N{n}"
    return f"<{n:X}>"


def fmt_bv_type(width: int) -> str:
    """Return canonical BVStdWidth token for 8/16/32/64."""
    return BV_TYPE_NAMES[width]


def bv_mask(width: int) -> int:
    return (1 << width) - 1


def fmt_bv(width: int, val: int) -> str:
    """Format a canonical BV literal `(bv BVw NatLit)`."""
    return f"(bv {fmt_bv_type(width)} {fmt_nat(val & bv_mask(width))})"


def c_const_bv(width: int, val: int) -> str:
    """Format a canonical quoted BV constant `(c_const (bv BVw NatLit))`."""
    return f"(c_const {fmt_bv(width, val)})"


def _rand_const(rng: random.Random, width: int, *, nonzero: bool = True) -> int:
    """Sample a diverse bitvector constant covering small, hex, mask, and full-width values."""
    mask = bv_mask(width)
    mode = rng.randrange(5)
    if mode == 0:
        # Small N1..N15
        val = rng.randint(1 if nonzero else 0, 15)
    elif mode == 1:
        # Medium hex <10>..<FF>
        val = rng.randint(16, min(255, mask))
    elif mode == 2:
        # Structured masks & boundaries
        cands = [
            1,
            3,
            7,
            15,
            0x1F,
            0x3F,
            0x55 & mask,
            0xAA & mask,
            0x7F & mask,
            0x80 & mask,
            0xFF & mask,
            (1 << (width - 1)),
            (1 << (width - 1)) - 1,
            mask,
            mask ^ 1,
        ]
        if width >= 16:
            cands.extend([0x0F0F & mask, 0xF0F0 & mask, 0x00FF & mask, 0xFF00 & mask, 0x5555 & mask])
        if width >= 32:
            cands.extend([0xFFFF, 0xFFFF0000, 0x00FF00FF, 0x55555555, 0xAAAAAAAA])
        if width == 64:
            cands.extend([0xFFFFFFFF, 0xFFFFFFFF00000000, 0x00FF00FF00FF00FF])
        val = rng.choice(cands) & mask
    elif mode == 3:
        # Power of 2 or 2^k - 1
        k = rng.randint(1, width - 1)
        val = (1 << k) if rng.random() < 0.5 else ((1 << k) - 1)
    else:
        # Arbitrary value up to width bits (biased toward compact hex widths)
        max_bits = rng.choice([b for b in (8, 12, 16, 24, 32, 48, 64) if b <= width])
        val = rng.getrandbits(max_bits) & mask

    if nonzero and val == 0:
        val = rng.randint(1, min(15, mask))
    return val & mask


def _mutate_const(rng: random.Random, width: int, val: int) -> int:
    """Return a realistic nearby wrong constant (off-by-1 or single-bit flip), strictly != val."""
    mask = bv_mask(width)
    val = val & mask
    cands = [
        (val + 1) & mask,
        (val - 1) & mask,
        (val ^ 1) & mask,
        (val ^ (1 << min(width - 1, rng.randint(0, min(width - 1, 7))))) & mask,
    ]
    cands = [c for c in cands if c != val]
    return rng.choice(cands) if cands else (val ^ 1) & mask


def _rand_shift(rng: random.Random, width: int, lo: int = 1, hi: int | None = None) -> int:
    if hi is None:
        hi = width - 1
    return rng.randint(lo, hi)


def _mutate_shift(width: int, k: int) -> int:
    """Off-by-1 shift constant within [1, width-1] if possible."""
    if k > 1:
        return k - 1
    if k + 1 < width:
        return k + 1
    return 0


def _sample_bv_input(rng: random.Random, width: int) -> str:
    return fmt_bv(width, rng.choice([3, 5, 7, 11, 13, 19, 42, (1 << (width - 1)) | 5]))


# ---------------------------------------------------------------------------
# Problem Specification Dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProblemSpec:
    family: str
    template: str
    in_type: str
    out_type: str
    learn_cmd: str
    goal_cmd: str
    gold_code: str
    mistake_codes: list[str]
    eval_sample_input: str
    # Optional modular decomposition metadata (Family 4)
    cut_mid_type: str | None = None
    cut_slot_inner_good: str | None = None
    cut_hole_inner_good: str | None = None
    cut_hole_inner_mistakes: list[str] = field(default_factory=list)
    cut_outer_hole_template: str | None = None
    cut_outer_slot_good: str | None = None
    cut_outer_slot_mistakes: list[str] = field(default_factory=list)
    false_cut_prop: str | None = None
    # Optional deterministic EVAL constant-folding commands (offloads hex arithmetic to kernel)
    fold_eval_cmds: list[str] = field(default_factory=list)

    @property
    def setup_cmds(self) -> list[str]:
        return [self.learn_cmd, self.goal_cmd]

    @property
    def problem_key(self) -> tuple[str, str]:
        return (self.learn_cmd, self.goal_cmd)


def _make_goal(in_type: str, out_type: str, cost_bound: int) -> str:
    return (
        f"GOAL ?0 : (sig (Code {in_type} {out_type}) "
        f"(And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {fmt_nat(cost_bound)})))"
    )


# ---------------------------------------------------------------------------
# Family 1: Unary BV8/BV16/BV32/BV64 Arithmetic & Bit-Hacks
# ---------------------------------------------------------------------------

def _gen_unary_bithack(rng: random.Random) -> ProblemSpec:
    w = rng.choice(BV_WIDTHS)
    bt = fmt_bv_type(w)
    mask = bv_mask(w)
    sample_in = _sample_bv_input(rng, w)

    kind = rng.choice([
        "relu",
        "relu_add_c",
        "neg_relu",
        "sign_mask",
        "sign_bit",
        "abs",
        "abs_add_c",
        "mul_pow2_add",
        "mul_pow2_plus_c",
        "udiv_pow2_chain",
        "udiv_pow2_xor_c",
        "umod_pow2_chain",
        "umod_pow2_or_c",
        "align_down",
        "neg_via_bnot",
        "sub_add_const_fold",
        "sub_neg_fold",
        "affine_fold",
        "double_mask",
        "double_or",
        "double_xor",
        "demorgan_and",
        "demorgan_or",
        "xor_via_and_or",
        "clear_set_mask",
        "shift_mask_fold",
        "turn_off_lsb",
        "masked_xor_fold",
    ])
    fold_eval_cmds: list[str] = []

    if kind == "relu":
        spec = f"(ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} ^0)"
        gold = f"(c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 1)})))"
        mistakes = [
            f"(c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) {c_const_bv(w, w - 1)})))",
            f"(c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 2)})))",
            f"(c_op bor (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 1)})))",
        ]
        bound = 4

    elif kind == "relu_add_c":
        c = _rand_const(rng, w)
        op = rng.choice(["add", "bxor"])
        wrong_op = "sub" if op == "add" else "bor"
        spec = f"({op} (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} ^0) {fmt_bv(w, c)})"
        gold = (
            f"(c_op {op} (c_op band (c_var N0) "
            f"(c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}))) {c_const_bv(w, c)})"
        )
        mistakes = [
            f"(c_op {op} (c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}))) {c_const_bv(w, c)})",
            f"(c_op {wrong_op} (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}))) {c_const_bv(w, c)})",
            f"(c_op {op} (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}))) {c_const_bv(w, _mutate_const(rng, w, c))})",
        ]
        bound = 5

    elif kind == "neg_relu":
        c = _rand_const(rng, w, nonzero=False)
        if c == 0:
            spec = f"(ite (sltb ^0 {fmt_bv(w, 0)}) ^0 {fmt_bv(w, 0)})"
            gold = f"(c_op band (c_var N0) (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}))"
            mistakes = [
                f"(c_op band (c_var N0) (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}))",
                f"(c_op band (c_var N0) (c_op ashr (c_var N0) {c_const_bv(w, w - 2)}))",
                f"(c_op bxor (c_var N0) (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}))",
            ]
            bound = 3
        else:
            spec = f"(add (ite (sltb ^0 {fmt_bv(w, 0)}) ^0 {fmt_bv(w, 0)}) {fmt_bv(w, c)})"
            gold = f"(c_op add (c_op band (c_var N0) (c_op ashr (c_var N0) {c_const_bv(w, w - 1)})) {c_const_bv(w, c)})"
            mistakes = [
                f"(c_op add (c_op band (c_var N0) (c_op lshr (c_var N0) {c_const_bv(w, w - 1)})) {c_const_bv(w, c)})",
                f"(c_op add (c_op band (c_var N0) (c_op ashr (c_var N0) {c_const_bv(w, w - 1)})) {c_const_bv(w, _mutate_const(rng, w, c))})",
            ]
            bound = 4

    elif kind == "sign_mask":
        c = _rand_const(rng, w)
        spec = f"(bxor (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, mask)} {fmt_bv(w, 0)}) {fmt_bv(w, c)})"
        gold = f"(c_op bxor (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, c)})"
        mistakes = [
            f"(c_op bxor (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, c)})",
            f"(c_op bxor (c_op ashr (c_var N0) {c_const_bv(w, w - 2)}) {c_const_bv(w, c)})",
            f"(c_op bor (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, c)})",
        ]
        bound = 3

    elif kind == "sign_bit":
        c = _rand_const(rng, w)
        spec = f"(add (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 1)} {fmt_bv(w, 0)}) {fmt_bv(w, c)})"
        gold = f"(c_op add (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, c)})"
        mistakes = [
            f"(c_op add (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, c)})",
            f"(c_op add (c_op lshr (c_var N0) {c_const_bv(w, w - 2)}) {c_const_bv(w, c)})",
            f"(c_op sub (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, c)})",
        ]
        bound = 3

    elif kind == "abs":
        spec = f"(ite (sltb ^0 {fmt_bv(w, 0)}) (sub {fmt_bv(w, 0)} ^0) ^0)"
        gold = (
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) "
            f"(c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)))"
        )
        mistakes = [
            f"(c_let (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}) (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)))",
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) (c_op add (c_op bxor (c_var N0) (c_var N1)) (c_var N1)))",
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 2)}) (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)))",
        ]
        bound = 4

    elif kind == "abs_add_c":
        c = _rand_const(rng, w)
        op = rng.choice(["add", "bxor"])
        spec = f"({op} (ite (sltb ^0 {fmt_bv(w, 0)}) (sub {fmt_bv(w, 0)} ^0) ^0) {fmt_bv(w, c)})"
        gold = (
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) "
            f"(c_op {op} (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {c_const_bv(w, c)}))"
        )
        mistakes = [
            f"(c_let (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}) (c_op {op} (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {c_const_bv(w, c)}))",
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) (c_op {op} (c_op add (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {c_const_bv(w, c)}))",
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) (c_op {op} (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {c_const_bv(w, _mutate_const(rng, w, c))}))",
        ]
        bound = 5

    elif kind == "mul_pow2_add":
        k = _rand_shift(rng, w, 1, w - 2)
        c = _rand_const(rng, w, nonzero=False)
        p = 1 << k
        if c == 0:
            spec = f"(add (mul ^0 {fmt_bv(w, p)}) (mul ^0 {fmt_bv(w, p)}))"
            gold = f"(c_op shl (c_var N0) {c_const_bv(w, k + 1)})"
            mistakes = [
                f"(c_op shl (c_var N0) {c_const_bv(w, k)})",
                f"(c_op lshr (c_var N0) {c_const_bv(w, k + 1)})",
            ]
            bound = 2
        else:
            spec = f"(add (add (mul ^0 {fmt_bv(w, p)}) (mul ^0 {fmt_bv(w, p)})) {fmt_bv(w, c)})"
            gold = f"(c_op add (c_op shl (c_var N0) {c_const_bv(w, k + 1)}) {c_const_bv(w, c)})"
            mistakes = [
                f"(c_op add (c_op shl (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, c)})",
                f"(c_op add (c_op shl (c_var N0) {c_const_bv(w, k + 1)}) {c_const_bv(w, _mutate_const(rng, w, c))})",
            ]
            bound = 3

    elif kind == "mul_pow2_plus_c":
        k = _rand_shift(rng, w, 1, w - 1)
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        folded = (c1 + c2) & mask
        spec = f"(add (add (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op add (c_op shl (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (add {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_op add (c_op shl (c_var N0) {c_const_bv(w, _mutate_shift(w, k))}) {c_const_bv(w, folded)})",
            f"(c_op add (c_op shl (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, _mutate_const(rng, w, folded))})",
            f"(c_op sub (c_op shl (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, folded)})",
        ]
        bound = 3

    elif kind == "udiv_pow2_chain":
        k1 = _rand_shift(rng, w, 1, w - 2)
        k2 = _rand_shift(rng, w, 1, w - 1 - k1)
        ktot = k1 + k2
        spec = f"(div (div ^0 {fmt_bv(w, 1 << k1)}) {fmt_bv(w, 1 << k2)})"
        gold = f"(c_op lshr (c_var N0) {c_const_bv(w, ktot)})"
        fold_eval_cmds = [f"EVAL (mul {fmt_bv(w, 1 << k1)} {fmt_bv(w, 1 << k2)})"]
        mistakes = [
            f"(c_op ashr (c_var N0) {c_const_bv(w, ktot)})",
            f"(c_op lshr (c_var N0) {c_const_bv(w, _mutate_shift(w, ktot))})",
            f"(c_op lshr (c_var N0) {c_const_bv(w, k1)})",
        ]
        bound = 2

    elif kind == "udiv_pow2_xor_c":
        k1 = _rand_shift(rng, w, 1, w - 2)
        k2 = _rand_shift(rng, w, 1, w - 1 - k1)
        ktot = k1 + k2
        c = _rand_const(rng, w)
        op = rng.choice(["bxor", "add"])
        spec = f"({op} (div (div ^0 {fmt_bv(w, 1 << k1)}) {fmt_bv(w, 1 << k2)}) {fmt_bv(w, c)})"
        gold = f"(c_op {op} (c_op lshr (c_var N0) {c_const_bv(w, ktot)}) {c_const_bv(w, c)})"
        fold_eval_cmds = [f"EVAL (mul {fmt_bv(w, 1 << k1)} {fmt_bv(w, 1 << k2)})"]
        mistakes = [
            f"(c_op {op} (c_op ashr (c_var N0) {c_const_bv(w, ktot)}) {c_const_bv(w, c)})",
            f"(c_op {op} (c_op lshr (c_var N0) {c_const_bv(w, _mutate_shift(w, ktot))}) {c_const_bv(w, c)})",
            f"(c_op {op} (c_op lshr (c_var N0) {c_const_bv(w, ktot)}) {c_const_bv(w, _mutate_const(rng, w, c))})",
        ]
        bound = 3

    elif kind == "umod_pow2_chain":
        k2 = _rand_shift(rng, w, 1, w - 2)
        k1 = _rand_shift(rng, w, k2 + 1, w - 1)
        m = (1 << k2) - 1
        spec = f"(mod (mod ^0 {fmt_bv(w, 1 << k1)}) {fmt_bv(w, 1 << k2)})"
        gold = f"(c_op band (c_var N0) {c_const_bv(w, m)})"
        fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, 1 << k2)} {fmt_bv(w, 1)})"]
        mistakes = [
            f"(c_op band (c_var N0) {c_const_bv(w, 1 << k2)})",
            f"(c_op bor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op band (c_var N0) {c_const_bv(w, (1 << k1) - 1)})",
        ]
        bound = 2

    elif kind == "umod_pow2_or_c":
        k2 = _rand_shift(rng, w, 1, w - 2)
        k1 = _rand_shift(rng, w, k2 + 1, w - 1)
        c = _rand_const(rng, w)
        m = (1 << k2) - 1
        op = rng.choice(["bor", "bxor", "add"])
        spec = f"({op} (mod (mod ^0 {fmt_bv(w, 1 << k1)}) {fmt_bv(w, 1 << k2)}) {fmt_bv(w, c)})"
        gold = f"(c_op {op} (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, c)})"
        fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, 1 << k2)} {fmt_bv(w, 1)})"]
        mistakes = [
            f"(c_op {op} (c_op band (c_var N0) {c_const_bv(w, 1 << k2)}) {c_const_bv(w, c)})",
            f"(c_op {op} (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, _mutate_const(rng, w, c))})",
            f"(c_op {'band' if op != 'band' else 'bor'} (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, c)})",
        ]
        bound = 3

    elif kind == "align_down":
        k = _rand_shift(rng, w, 1, w - 1)
        p = 1 << k
        m = mask ^ (p - 1)
        fold_eval_cmds = [f"EVAL (bnot (sub {fmt_bv(w, p)} {fmt_bv(w, 1)}))"]
        c = _rand_const(rng, w, nonzero=False)
        if c == 0:
            spec = f"(mul (div ^0 {fmt_bv(w, p)}) {fmt_bv(w, p)})"
            gold = f"(c_op band (c_var N0) {c_const_bv(w, m)})"
            mistakes = [
                f"(c_op band (c_var N0) {c_const_bv(w, p - 1)})",
                f"(c_op band (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))})",
                f"(c_op bor (c_var N0) {c_const_bv(w, m)})",
            ]
            bound = 2
        else:
            spec = f"(add (mul (div ^0 {fmt_bv(w, p)}) {fmt_bv(w, p)}) {fmt_bv(w, c)})"
            gold = f"(c_op add (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, c)})"
            mistakes = [
                f"(c_op add (c_op band (c_var N0) {c_const_bv(w, p - 1)}) {c_const_bv(w, c)})",
                f"(c_op add (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, _mutate_const(rng, w, c))})",
            ]
            bound = 3

    elif kind == "neg_via_bnot":
        c = _rand_const(rng, w)
        spec = f"(add (add (bnot ^0) {fmt_bv(w, 1)}) {fmt_bv(w, c)})"
        gold = f"(c_op sub {c_const_bv(w, c)} (c_var N0))"
        mistakes = [
            f"(c_op sub (c_var N0) {c_const_bv(w, c)})",
            f"(c_op add {c_const_bv(w, c)} (c_var N0))",
            f"(c_op sub {c_const_bv(w, _mutate_const(rng, w, c))} (c_var N0))",
        ]
        bound = 2

    elif kind == "sub_add_const_fold":
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        while c2 == c1:
            c2 = _rand_const(rng, w)
        folded = (c1 - c2) & mask
        spec = f"(sub (add ^0 {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op add (c_var N0) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_op add (c_var N0) {c_const_bv(w, (c1 + c2) & mask)})",
            f"(c_op sub (c_var N0) {c_const_bv(w, folded)})",
            f"(c_op add (c_var N0) {c_const_bv(w, _mutate_const(rng, w, folded))})",
        ]
        bound = 2

    elif kind == "sub_neg_fold":
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        while c2 == c1:
            c2 = _rand_const(rng, w)
        folded = (c1 - c2) & mask
        spec = f"(sub {fmt_bv(w, c1)} (sub {fmt_bv(w, c2)} ^0))"
        gold = f"(c_op add (c_var N0) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_op sub (c_var N0) {c_const_bv(w, folded)})",
            f"(c_op sub {c_const_bv(w, folded)} (c_var N0))",
            f"(c_op add (c_var N0) {c_const_bv(w, _mutate_const(rng, w, folded))})",
        ]
        bound = 2

    elif kind == "affine_fold":
        a = rng.choice([3, 5, 7, 9, 11, 13, 15, 17, 23]) & mask
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        folded = (c1 * a + c2) & mask
        spec = f"(add (mul (add ^0 {fmt_bv(w, c1)}) {fmt_bv(w, a)}) {fmt_bv(w, c2)})"
        gold = f"(c_op add (c_op mul (c_var N0) {c_const_bv(w, a)}) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (add (mul {fmt_bv(w, c1)} {fmt_bv(w, a)}) {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_op add (c_op mul (c_var N0) {c_const_bv(w, a)}) {c_const_bv(w, (c1 + c2) & mask)})",
            f"(c_op add (c_op mul (c_var N0) {c_const_bv(w, _mutate_const(rng, w, a))}) {c_const_bv(w, folded)})",
            f"(c_op sub (c_op mul (c_var N0) {c_const_bv(w, a)}) {c_const_bv(w, folded)})",
        ]
        bound = 3

    elif kind == "double_mask":
        m1 = _rand_const(rng, w)
        m2 = _rand_const(rng, w)
        while (m1 & m2) == 0 or (m1 & m2) == (m1 | m2):
            m1 = _rand_const(rng, w)
            m2 = _rand_const(rng, w)
        m = m1 & m2
        spec = f"(band (band ^0 {fmt_bv(w, m1)}) {fmt_bv(w, m2)})"
        gold = f"(c_op band (c_var N0) {c_const_bv(w, m)})"
        fold_eval_cmds = [f"EVAL (band {fmt_bv(w, m1)} {fmt_bv(w, m2)})"]
        mistakes = [
            f"(c_op band (c_var N0) {c_const_bv(w, m1 | m2)})",
            f"(c_op bor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op band (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))})",
        ]
        bound = 2

    elif kind == "double_or":
        m1 = _rand_const(rng, w)
        m2 = _rand_const(rng, w)
        while (m1 | m2) == mask or (m1 | m2) == (m1 & m2):
            m1 = _rand_const(rng, w)
            m2 = _rand_const(rng, w)
        m = m1 | m2
        spec = f"(bor (bor ^0 {fmt_bv(w, m1)}) {fmt_bv(w, m2)})"
        gold = f"(c_op bor (c_var N0) {c_const_bv(w, m)})"
        fold_eval_cmds = [f"EVAL (bor {fmt_bv(w, m1)} {fmt_bv(w, m2)})"]
        mistakes = [
            f"(c_op bor (c_var N0) {c_const_bv(w, m1 & m2)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op bor (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))})",
        ]
        bound = 2

    elif kind == "double_xor":
        m1 = _rand_const(rng, w)
        m2 = _rand_const(rng, w)
        while (m1 ^ m2) == 0 or (m1 ^ m2) == (m1 | m2):
            m1 = _rand_const(rng, w)
            m2 = _rand_const(rng, w)
        m = m1 ^ m2
        spec = f"(bxor (bxor ^0 {fmt_bv(w, m1)}) {fmt_bv(w, m2)})"
        gold = f"(c_op bxor (c_var N0) {c_const_bv(w, m)})"
        fold_eval_cmds = [f"EVAL (bxor {fmt_bv(w, m1)} {fmt_bv(w, m2)})"]
        mistakes = [
            f"(c_op bxor (c_var N0) {c_const_bv(w, m1 | m2)})",
            f"(c_op bor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))})",
        ]
        bound = 2

    elif kind == "demorgan_and":
        m = _rand_const(rng, w)
        while m == mask:
            m = _rand_const(rng, w)
        spec = f"(bnot (bor (bnot ^0) (bnot {fmt_bv(w, m)})))"
        gold = f"(c_op band (c_var N0) {c_const_bv(w, m)})"
        mistakes = [
            f"(c_op bor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op band (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))})",
        ]
        bound = 2

    elif kind == "demorgan_or":
        m = _rand_const(rng, w)
        while m == mask:
            m = _rand_const(rng, w)
        spec = f"(bnot (band (bnot ^0) (bnot {fmt_bv(w, m)})))"
        gold = f"(c_op bor (c_var N0) {c_const_bv(w, m)})"
        mistakes = [
            f"(c_op band (c_var N0) {c_const_bv(w, m)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op bor (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))})",
        ]
        bound = 2

    elif kind == "xor_via_and_or":
        m = _rand_const(rng, w)
        spec = f"(band (bor ^0 {fmt_bv(w, m)}) (bnot (band ^0 {fmt_bv(w, m)})))"
        gold = f"(c_op bxor (c_var N0) {c_const_bv(w, m)})"
        mistakes = [
            f"(c_op bor (c_var N0) {c_const_bv(w, m)})",
            f"(c_op band (c_var N0) {c_const_bv(w, m)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))})",
        ]
        bound = 2

    elif kind == "clear_set_mask":
        m1 = _rand_const(rng, w)
        m2 = _rand_const(rng, w)
        m3 = _rand_const(rng, w)
        while (m1 & m3) == 0 or (m2 & m3) == 0 or (m1 & m3) == (m2 & m3):
            m1 = _rand_const(rng, w)
            m2 = _rand_const(rng, w)
            m3 = _rand_const(rng, w)
        spec = f"(band (bor (band ^0 {fmt_bv(w, m1)}) {fmt_bv(w, m2)}) {fmt_bv(w, m3)})"
        gold = f"(c_op bor (c_op band (c_var N0) {c_const_bv(w, m1 & m3)}) {c_const_bv(w, m2 & m3)})"
        fold_eval_cmds = [
            f"EVAL (band {fmt_bv(w, m1)} {fmt_bv(w, m3)})",
            f"EVAL (band {fmt_bv(w, m2)} {fmt_bv(w, m3)})",
        ]
        mistakes = [
            f"(c_op bor (c_op band (c_var N0) {c_const_bv(w, m1)}) {c_const_bv(w, m2 & m3)})",
            f"(c_op bxor (c_op band (c_var N0) {c_const_bv(w, m1 & m3)}) {c_const_bv(w, m2 & m3)})",
            f"(c_op bor (c_op band (c_var N0) {c_const_bv(w, m1 & m3)}) {c_const_bv(w, _mutate_const(rng, w, m2 & m3))})",
        ]
        bound = 3

    elif kind == "shift_mask_fold":
        k = _rand_shift(rng, w, 1, w - 2)
        m1 = _rand_const(rng, w)
        m2 = _rand_const(rng, w)
        while ((m1 >> k) & m2) == 0:
            m1 = _rand_const(rng, w)
            m2 = _rand_const(rng, w)
        mf = (m1 >> k) & m2
        spec = f"(band (lshr (band ^0 {fmt_bv(w, m1)}) {fmt_bv(w, k)}) {fmt_bv(w, m2)})"
        gold = f"(c_op band (c_op lshr (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, mf)})"
        fold_eval_cmds = [f"EVAL (band (lshr {fmt_bv(w, m1)} {fmt_bv(w, k)}) {fmt_bv(w, m2)})"]
        mistakes = [
            f"(c_op band (c_op ashr (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, mf)})",
            f"(c_op band (c_op lshr (c_var N0) {c_const_bv(w, _mutate_shift(w, k))}) {c_const_bv(w, mf)})",
            f"(c_op band (c_op lshr (c_var N0) {c_const_bv(w, k)}) {c_const_bv(w, _mutate_const(rng, w, mf))})",
        ]
        bound = 3

    elif kind == "turn_off_lsb":
        c = _rand_const(rng, w, nonzero=False)
        if c == 0:
            spec = f"(ite (eqb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} (band ^0 (sub ^0 {fmt_bv(w, 1)})))"
            gold = f"(c_op band (c_var N0) (c_op sub (c_var N0) {c_const_bv(w, 1)}))"
            mistakes = [
                f"(c_op band (c_var N0) (c_op add (c_var N0) {c_const_bv(w, 1)}))",
                f"(c_op bor (c_var N0) (c_op sub (c_var N0) {c_const_bv(w, 1)}))",
                f"(c_op bxor (c_var N0) (c_op sub (c_var N0) {c_const_bv(w, 1)}))",
            ]
            bound = 3
        else:
            spec = f"(bxor (ite (eqb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} (band ^0 (sub ^0 {fmt_bv(w, 1)}))) {fmt_bv(w, c)})"
            gold = f"(c_op bxor (c_op band (c_var N0) (c_op sub (c_var N0) {c_const_bv(w, 1)})) {c_const_bv(w, c)})"
            mistakes = [
                f"(c_op bxor (c_op band (c_var N0) (c_op add (c_var N0) {c_const_bv(w, 1)})) {c_const_bv(w, c)})",
                f"(c_op bor (c_op band (c_var N0) (c_op sub (c_var N0) {c_const_bv(w, 1)})) {c_const_bv(w, c)})",
            ]
            bound = 4

    else:  # masked_xor_fold
        m = _rand_const(rng, w)
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        while c1 == c2:
            c2 = _rand_const(rng, w)
        cf = c1 ^ c2
        spec = f"(bxor (bxor (band ^0 {fmt_bv(w, m)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op bxor (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, cf)})"
        fold_eval_cmds = [f"EVAL (bxor {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_op bxor (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, c1 | c2)})",
            f"(c_op bor (c_op band (c_var N0) {c_const_bv(w, m)}) {c_const_bv(w, cf)})",
            f"(c_op bxor (c_op band (c_var N0) {c_const_bv(w, _mutate_const(rng, w, m))}) {c_const_bv(w, cf)})",
        ]
        bound = 3

    learn_cmd = f"LEARN L0 : (-> {bt} {bt}) := (lam {bt} {spec})"
    goal_cmd = _make_goal(bt, bt, bound)
    return ProblemSpec(
        family="unary_bithack",
        template=kind,
        in_type=bt,
        out_type=bt,
        learn_cmd=learn_cmd,
        goal_cmd=goal_cmd,
        gold_code=gold,
        mistake_codes=mistakes,
        eval_sample_input=sample_in,
        fold_eval_cmds=fold_eval_cmds,
    )


# ---------------------------------------------------------------------------
# Family 2: Multi-Arg `sig` DAGs with `c_let` Sharing & Factoring
# ---------------------------------------------------------------------------

def _gen_multi_arg_dag(rng: random.Random) -> ProblemSpec:
    w = rng.choice(BV_WIDTHS)
    bt = fmt_bv_type(w)
    sig2 = f"(sig {bt} {bt})"
    sig3 = f"(sig (sig {bt} {bt}) {bt})"

    kind = rng.choice([
        "cse_square_like",
        "cse_square_plus_c",
        "cse_xor_add_c",
        "cse_shift_combine",
        "cse_double_let",
        "cse_and_xor_c",
        "two_arg_algebraic",
        "three_arg_factor",
        "three_arg_factor_c",
        "three_arg_cse",
    ])

    x_s, y_s = "(fst ^0)", "(snd ^0)"
    x_c, y_c = "(c_op fst (c_var N0))", "(c_op snd (c_var N0))"
    sample2 = f"(pair {_sample_bv_input(rng, w)} {_sample_bv_input(rng, w)})"
    sample3 = f"(pair (pair {_sample_bv_input(rng, w)} {_sample_bv_input(rng, w)}) {_sample_bv_input(rng, w)})"

    if kind == "cse_square_like":
        op1 = rng.choice(["add", "sub", "bxor", "band", "bor"])
        op2 = rng.choice(["mul", "add"])
        alt_op1 = "sub" if op1 == "add" else ("add" if op1 == "sub" else ("bor" if op1 == "bxor" else "bxor"))
        alt_op2 = "add" if op2 == "mul" else "mul"
        in_type = sig2
        sample_in = sample2
        spec = f"({op2} ({op1} {x_s} {y_s}) ({op1} {x_s} {y_s}))"
        gold = f"(c_let (c_op {op1} {x_c} {y_c}) (c_op {op2} (c_var N1) (c_var N1)))"
        mistakes = [
            f"(c_let (c_op {alt_op1} {x_c} {y_c}) (c_op {op2} (c_var N1) (c_var N1)))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op {alt_op2} (c_var N1) (c_var N1)))",
            f"(c_let (c_op {op1} {x_c} {x_c}) (c_op {op2} (c_var N1) (c_var N1)))",
        ]
        bound = 3

    elif kind == "cse_square_plus_c":
        op1 = rng.choice(["add", "sub", "bxor", "band", "bor"])
        op2 = rng.choice(["mul", "add"])
        op3 = rng.choice(["add", "bxor", "sub"])
        c = _rand_const(rng, w)
        alt_op1 = "bor" if op1 != "bor" else "band"
        in_type = sig2
        sample_in = sample2
        spec = f"({op3} ({op2} ({op1} {x_s} {y_s}) ({op1} {x_s} {y_s})) {fmt_bv(w, c)})"
        gold = f"(c_let (c_op {op1} {x_c} {y_c}) (c_op {op3} (c_op {op2} (c_var N1) (c_var N1)) {c_const_bv(w, c)}))"
        mistakes = [
            f"(c_let (c_op {alt_op1} {x_c} {y_c}) (c_op {op3} (c_op {op2} (c_var N1) (c_var N1)) {c_const_bv(w, c)}))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op {op3} (c_op {op2} (c_var N1) (c_var N1)) {c_const_bv(w, _mutate_const(rng, w, c))}))",
        ]
        bound = 4

    elif kind == "cse_xor_add_c":
        op1 = rng.choice(["add", "sub", "bxor", "band", "bor"])
        c = _rand_const(rng, w)
        in_type = sig2
        sample_in = sample2
        spec = f"(bxor (add ({op1} {x_s} {y_s}) {fmt_bv(w, c)}) ({op1} {x_s} {y_s}))"
        gold = f"(c_let (c_op {op1} {x_c} {y_c}) (c_op bxor (c_op add (c_var N1) {c_const_bv(w, c)}) (c_var N1)))"
        mistakes = [
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op bor (c_op add (c_var N1) {c_const_bv(w, c)}) (c_var N1)))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op bxor (c_op sub (c_var N1) {c_const_bv(w, c)}) (c_var N1)))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op bxor (c_op add (c_var N1) {c_const_bv(w, _mutate_const(rng, w, c))}) (c_var N1)))",
        ]
        bound = 4

    elif kind == "cse_shift_combine":
        op1 = rng.choice(["add", "bxor", "sub"])
        k1 = _rand_shift(rng, w, 1, w - 1)
        k2 = _rand_shift(rng, w, 1, w - 1)
        comb = rng.choice(["bor", "bxor", "add"])
        in_type = sig2
        sample_in = sample2
        spec = f"({comb} (shl ({op1} {x_s} {y_s}) {fmt_bv(w, k1)}) (lshr ({op1} {x_s} {y_s}) {fmt_bv(w, k2)}))"
        gold = (
            f"(c_let (c_op {op1} {x_c} {y_c}) "
            f"(c_op {comb} (c_op shl (c_var N1) {c_const_bv(w, k1)}) (c_op lshr (c_var N1) {c_const_bv(w, k2)})))"
        )
        mistakes = [
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op {comb} (c_op shl (c_var N1) {c_const_bv(w, k1)}) (c_op ashr (c_var N1) {c_const_bv(w, k2)})))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op {comb} (c_op shl (c_var N1) {c_const_bv(w, _mutate_shift(w, k1))}) (c_op lshr (c_var N1) {c_const_bv(w, k2)})))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op {'band' if comb != 'band' else 'bor'} (c_op shl (c_var N1) {c_const_bv(w, k1)}) (c_op lshr (c_var N1) {c_const_bv(w, k2)})))",
        ]
        bound = 5

    elif kind == "cse_double_let":
        op1 = rng.choice(["add", "bxor", "sub"])
        op2 = rng.choice(["bxor", "add"])
        c = _rand_const(rng, w)
        in_type = sig2
        sample_in = sample2
        u = f"({op1} {x_s} {y_s})"
        v = f"({op2} {u} {fmt_bv(w, c)})"
        spec = f"(add (mul {v} {v}) {u})"
        gold = (
            f"(c_let (c_op {op1} {x_c} {y_c}) "
            f"(c_let (c_op {op2} (c_var N1) {c_const_bv(w, c)}) "
            f"(c_op add (c_op mul (c_var N2) (c_var N2)) (c_var N1))))"
        )
        mistakes = [
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_let (c_op {op2} (c_var N1) {c_const_bv(w, c)}) (c_op add (c_op mul (c_var N1) (c_var N1)) (c_var N2))))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_let (c_op {op2} (c_var N1) {c_const_bv(w, _mutate_const(rng, w, c))}) (c_op add (c_op mul (c_var N2) (c_var N2)) (c_var N1))))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_let (c_op {op2} (c_var N1) {c_const_bv(w, c)}) (c_op sub (c_op mul (c_var N2) (c_var N2)) (c_var N1))))",
        ]
        bound = 5

    elif kind == "cse_and_xor_c":
        op1 = rng.choice(["add", "sub", "bxor"])
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        while c1 == c2:
            c2 = _rand_const(rng, w)
        in_type = sig2
        sample_in = sample2
        u = f"({op1} {x_s} {y_s})"
        spec = f"(band (add {u} {fmt_bv(w, c1)}) (bxor {u} {fmt_bv(w, c2)}))"
        gold = (
            f"(c_let (c_op {op1} {x_c} {y_c}) "
            f"(c_op band (c_op add (c_var N1) {c_const_bv(w, c1)}) (c_op bxor (c_var N1) {c_const_bv(w, c2)})))"
        )
        mistakes = [
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op bor (c_op add (c_var N1) {c_const_bv(w, c1)}) (c_op bxor (c_var N1) {c_const_bv(w, c2)})))",
            f"(c_let (c_op {op1} {x_c} {y_c}) (c_op band (c_op add (c_var N1) {c_const_bv(w, c2)}) (c_op bxor (c_var N1) {c_const_bv(w, c1)})))",
        ]
        bound = 5

    elif kind == "two_arg_algebraic":
        in_type = sig2
        sample_in = sample2
        subkind = rng.choice(["bor_from_add_and", "band_from_add_or", "add_from_xor_and", "xor_from_or_and"])
        c = _rand_const(rng, w, nonzero=False)
        if subkind == "bor_from_add_and":
            base_s = f"(sub (add {x_s} {y_s}) (band {x_s} {y_s}))"
            base_g = f"(c_op bor {x_c} {y_c})"
            bad_g = f"(c_op bxor {x_c} {y_c})"
            bad_g2 = f"(c_op band {x_c} {y_c})"
        elif subkind == "band_from_add_or":
            base_s = f"(sub (add {x_s} {y_s}) (bor {x_s} {y_s}))"
            base_g = f"(c_op band {x_c} {y_c})"
            bad_g = f"(c_op bor {x_c} {y_c})"
            bad_g2 = f"(c_op bxor {x_c} {y_c})"
        elif subkind == "add_from_xor_and":
            base_s = f"(add (bxor {x_s} {y_s}) (shl (band {x_s} {y_s}) {fmt_bv(w, 1)}))"
            base_g = f"(c_op add {x_c} {y_c})"
            bad_g = f"(c_op bor {x_c} {y_c})"
            bad_g2 = f"(c_op sub {x_c} {y_c})"
        else:
            base_s = f"(bxor (bor {x_s} {y_s}) (band {x_s} {y_s}))"
            base_g = f"(c_op bxor {x_c} {y_c})"
            bad_g = f"(c_op bor {x_c} {y_c})"
            bad_g2 = f"(c_op band {x_c} {y_c})"

        if c == 0:
            spec = base_s
            gold = base_g
            mistakes = [bad_g, bad_g2]
            bound = 2
        else:
            spec = f"(add {base_s} {fmt_bv(w, c)})"
            gold = f"(c_op add {base_g} {c_const_bv(w, c)})"
            mistakes = [
                f"(c_op add {bad_g} {c_const_bv(w, c)})",
                f"(c_op add {base_g} {c_const_bv(w, _mutate_const(rng, w, c))})",
            ]
            bound = 3

    elif kind == "three_arg_factor":
        in_type = sig3
        sample_in = sample3
        a_s, b_s, c_s = "(fst (fst ^0))", "(snd (fst ^0))", "(snd ^0)"
        a_c, b_c, c_c = "(c_op fst (c_op fst (c_var N0)))", "(c_op snd (c_op fst (c_var N0)))", "(c_op snd (c_var N0))"
        outer, inner = rng.choice([
            ("bor", "band"),
            ("band", "bor"),
            ("bxor", "band"),
            ("add", "mul"),
            ("sub", "mul"),
        ])
        wrong_outer = "bxor" if outer == "bor" else ("bor" if outer in ("band", "bxor") else ("sub" if outer == "add" else "add"))
        spec = f"({outer} ({inner} {a_s} {b_s}) ({inner} {a_s} {c_s}))"
        gold = f"(c_op {inner} {a_c} (c_op {outer} {b_c} {c_c}))"
        mistakes = [
            f"(c_op {inner} {a_c} (c_op {wrong_outer} {b_c} {c_c}))",
            f"(c_op {outer} {a_c} (c_op {inner} {b_c} {c_c}))",
            f"(c_op {inner} {b_c} (c_op {outer} {a_c} {c_c}))",
        ]
        bound = 3

    elif kind == "three_arg_factor_c":
        in_type = sig3
        sample_in = sample3
        a_s, b_s, c_s = "(fst (fst ^0))", "(snd (fst ^0))", "(snd ^0)"
        a_c, b_c, c_c = "(c_op fst (c_op fst (c_var N0)))", "(c_op snd (c_op fst (c_var N0)))", "(c_op snd (c_var N0))"
        outer, inner = rng.choice([("bor", "band"), ("bxor", "band"), ("add", "mul"), ("sub", "mul")])
        k = _rand_const(rng, w)
        post = rng.choice(["add", "bxor"])
        spec = f"({post} ({outer} ({inner} {a_s} {b_s}) ({inner} {a_s} {c_s})) {fmt_bv(w, k)})"
        gold = f"(c_op {post} (c_op {inner} {a_c} (c_op {outer} {b_c} {c_c})) {c_const_bv(w, k)})"
        mistakes = [
            f"(c_op {post} (c_op {outer} {a_c} (c_op {inner} {b_c} {c_c})) {c_const_bv(w, k)})",
            f"(c_op {post} (c_op {inner} {a_c} (c_op {outer} {b_c} {c_c})) {c_const_bv(w, _mutate_const(rng, w, k))})",
        ]
        bound = 4

    else:  # three_arg_cse
        in_type = sig3
        sample_in = sample3
        a_s, b_s, c_s = "(fst (fst ^0))", "(snd (fst ^0))", "(snd ^0)"
        a_c, b_c, c_c = "(c_op fst (c_op fst (c_var N0)))", "(c_op snd (c_op fst (c_var N0)))", "(c_op snd (c_var N0))"
        op1 = rng.choice(["add", "bxor", "sub"])
        op2 = rng.choice(["mul", "band", "bxor"])
        op3 = rng.choice(["add", "bxor"])
        k = _rand_const(rng, w, nonzero=False)
        u = f"({op1} {a_s} {b_s})"
        if k == 0:
            spec = f"({op3} ({op2} {u} {c_s}) {u})"
            gold = f"(c_let (c_op {op1} {a_c} {b_c}) (c_op {op3} (c_op {op2} (c_var N1) {c_c}) (c_var N1)))"
            mistakes = [
                f"(c_let (c_op {op1} {a_c} {b_c}) (c_op {'sub' if op3 == 'add' else 'bor'} (c_op {op2} (c_var N1) {c_c}) (c_var N1)))",
                f"(c_let (c_op {op1} {a_c} {c_c}) (c_op {op3} (c_op {op2} (c_var N1) {b_c}) (c_var N1)))",
            ]
            bound = 4
        else:
            spec = f"(add ({op3} ({op2} {u} {c_s}) {u}) {fmt_bv(w, k)})"
            gold = f"(c_let (c_op {op1} {a_c} {b_c}) (c_op add (c_op {op3} (c_op {op2} (c_var N1) {c_c}) (c_var N1)) {c_const_bv(w, k)}))"
            mistakes = [
                f"(c_let (c_op {op1} {a_c} {b_c}) (c_op add (c_op {op3} (c_op {op2} (c_var N1) {c_c}) (c_var N1)) {c_const_bv(w, _mutate_const(rng, w, k))}))",
                f"(c_let (c_op {op1} {a_c} {b_c}) (c_op sub (c_op {op3} (c_op {op2} (c_var N1) {c_c}) (c_var N1)) {c_const_bv(w, k)}))",
            ]
            bound = 5

    learn_cmd = f"LEARN L0 : (-> {in_type} {bt}) := (lam {in_type} {spec})"
    goal_cmd = _make_goal(in_type, bt, bound)
    return ProblemSpec(
        family="multi_arg_dag",
        template=kind,
        in_type=in_type,
        out_type=bt,
        learn_cmd=learn_cmd,
        goal_cmd=goal_cmd,
        gold_code=gold,
        mistake_codes=mistakes,
        eval_sample_input=sample_in,
    )


# ---------------------------------------------------------------------------
# Family 3: Cross-Width BV8/BV16/BV32/BV64 Byte/Bit Ops
# ---------------------------------------------------------------------------

def _gen_cross_width(rng: random.Random) -> ProblemSpec:
    kind = rng.choice([
        "bswap16_ext",
        "bswap16_shift_spec",
        "hswap32_shift_spec",
        "wswap64_shift_spec",
        "slice_ext_from_shift",
        "slice_ext_redundant_mask",
        "double_ext_fold",
        "concat_pair_from_shifts",
        "concat_low_bytes",
    ])

    if kind == "bswap16_ext":
        w_out = rng.choice([32, 64])
        ext = rng.choice(["zext", "sext"])
        wrong_ext = "sext" if ext == "zext" else "zext"
        out_t = fmt_bv_type(w_out)
        c = _rand_const(rng, w_out, nonzero=False)
        if c == 0:
            spec = f"({ext} {out_t} (concat (extract N7 N0 ^0) (extract N15 N8 ^0)))"
            gold = f"(c_op {ext} {out_t} (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0))))"
            mistakes = [
                f"(c_op {wrong_ext} {out_t} (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0))))",
                f"(c_op {ext} {out_t} (c_op concat (c_op extract N15 N8 (c_var N0)) (c_op extract N7 N0 (c_var N0))))",
            ]
            bound = 5
        else:
            op = rng.choice(["bxor", "add"])
            spec = f"({op} ({ext} {out_t} (concat (extract N7 N0 ^0) (extract N15 N8 ^0))) {fmt_bv(w_out, c)})"
            gold = f"(c_op {op} (c_op {ext} {out_t} (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0)))) {c_const_bv(w_out, c)})"
            mistakes = [
                f"(c_op {op} (c_op {wrong_ext} {out_t} (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0)))) {c_const_bv(w_out, c)})",
                f"(c_op {op} (c_op {ext} {out_t} (c_op concat (c_op extract N15 N8 (c_var N0)) (c_op extract N7 N0 (c_var N0)))) {c_const_bv(w_out, c)})",
                f"(c_op {op} (c_op {ext} {out_t} (c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0)))) {c_const_bv(w_out, _mutate_const(rng, w_out, c))})",
            ]
            bound = 6
        in_type, out_type = "BV16", out_t
        sample_in = _sample_bv_input(rng, 16)

    elif kind == "bswap16_shift_spec":
        c = _rand_const(rng, 16, nonzero=False)
        base_s = "(bor (shl (band ^0 (bv BV16 <FF>)) (bv BV16 N8)) (lshr (band ^0 (bv BV16 <FF00>)) (bv BV16 N8)))"
        base_g = "(c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0)))"
        bad_g = "(c_op concat (c_op extract N15 N8 (c_var N0)) (c_op extract N7 N0 (c_var N0)))"
        if c == 0:
            spec, gold = base_s, base_g
            mistakes = [bad_g, "(c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N7 N0 (c_var N0)))"]
            bound = 4
        else:
            op = rng.choice(["bxor", "add"])
            spec = f"({op} {base_s} {fmt_bv(16, c)})"
            gold = f"(c_op {op} {base_g} {c_const_bv(16, c)})"
            mistakes = [
                f"(c_op {op} {bad_g} {c_const_bv(16, c)})",
                f"(c_op {op} {base_g} {c_const_bv(16, _mutate_const(rng, 16, c))})",
            ]
            bound = 5
        in_type, out_type = "BV16", "BV16"
        sample_in = _sample_bv_input(rng, 16)

    elif kind == "hswap32_shift_spec":
        c = _rand_const(rng, 32, nonzero=False)
        base_s = "(bor (shl (band ^0 (bv BV32 <FFFF>)) (bv BV32 <10>)) (lshr (band ^0 (bv BV32 <FFFF0000>)) (bv BV32 <10>)))"
        base_g = "(c_op concat (c_op extract N15 N0 (c_var N0)) (c_op extract <1F> <10> (c_var N0)))"
        bad_g = "(c_op concat (c_op extract <1F> <10> (c_var N0)) (c_op extract N15 N0 (c_var N0)))"
        if c == 0:
            spec, gold = base_s, base_g
            mistakes = [bad_g, "(c_op concat (c_op extract N15 N0 (c_var N0)) (c_op extract N15 N0 (c_var N0)))"]
            bound = 4
        else:
            op = rng.choice(["bxor", "add"])
            spec = f"({op} {base_s} {fmt_bv(32, c)})"
            gold = f"(c_op {op} {base_g} {c_const_bv(32, c)})"
            mistakes = [
                f"(c_op {op} {bad_g} {c_const_bv(32, c)})",
                f"(c_op {op} {base_g} {c_const_bv(32, _mutate_const(rng, 32, c))})",
            ]
            bound = 5
        in_type, out_type = "BV32", "BV32"
        sample_in = _sample_bv_input(rng, 32)

    elif kind == "wswap64_shift_spec":
        c = _rand_const(rng, 64, nonzero=False)
        base_s = "(bor (shl (band ^0 (bv BV64 <FFFFFFFF>)) (bv BV64 <20>)) (lshr ^0 (bv BV64 <20>)))"
        base_g = "(c_op concat (c_op extract <1F> N0 (c_var N0)) (c_op extract <3F> <20> (c_var N0)))"
        bad_g = "(c_op concat (c_op extract <3F> <20> (c_var N0)) (c_op extract <1F> N0 (c_var N0)))"
        if c == 0:
            spec, gold = base_s, base_g
            mistakes = [bad_g, "(c_op concat (c_op extract <1F> N0 (c_var N0)) (c_op extract <1F> N0 (c_var N0)))"]
            bound = 4
        else:
            op = rng.choice(["bxor", "add"])
            spec = f"({op} {base_s} {fmt_bv(64, c)})"
            gold = f"(c_op {op} {base_g} {c_const_bv(64, c)})"
            mistakes = [
                f"(c_op {op} {bad_g} {c_const_bv(64, c)})",
                f"(c_op {op} {base_g} {c_const_bv(64, _mutate_const(rng, 64, c))})",
            ]
            bound = 5
        in_type, out_type = "BV64", "BV64"
        sample_in = _sample_bv_input(rng, 64)

    elif kind == "slice_ext_from_shift":
        # Extract a byte or halfword after lshr, then zext/sext to w_out
        w_in = rng.choice([16, 32, 64])
        slice_w = rng.choice([8, 16] if w_in >= 32 else [8])
        shift = rng.randrange(slice_w, w_in, slice_w)
        lo, hi = shift, shift + slice_w - 1
        w_out = rng.choice([w for w in BV_WIDTHS if w >= slice_w])
        in_t, out_t = fmt_bv_type(w_in), fmt_bv_type(w_out)
        c = _rand_const(rng, w_out, nonzero=False)

        if w_out == slice_w:
            base_s = f"(extract {fmt_nat(slice_w - 1)} N0 (lshr ^0 {fmt_bv(w_in, shift)}))"
            base_g = f"(c_op extract {fmt_nat(hi)} {fmt_nat(lo)} (c_var N0))"
            bad_lo = 0 if lo != 0 else slice_w
            bad_g = f"(c_op extract {fmt_nat(bad_lo + slice_w - 1)} {fmt_nat(bad_lo)} (c_var N0))"
            base_cost = 1
        else:
            ext = rng.choice(["zext", "sext"])
            wrong_ext = "sext" if ext == "zext" else "zext"
            base_s = f"({ext} {out_t} (extract {fmt_nat(slice_w - 1)} N0 (lshr ^0 {fmt_bv(w_in, shift)})))"
            base_g = f"(c_op {ext} {out_t} (c_op extract {fmt_nat(hi)} {fmt_nat(lo)} (c_var N0)))"
            bad_g = f"(c_op {wrong_ext} {out_t} (c_op extract {fmt_nat(hi)} {fmt_nat(lo)} (c_var N0)))"
            base_cost = 2

        bad_lo2 = max(0, lo - 1) if lo > 0 else lo + 1
        if w_out == slice_w:
            bad_g2 = f"(c_op extract {fmt_nat(bad_lo2 + slice_w - 1)} {fmt_nat(bad_lo2)} (c_var N0))"
        else:
            bad_g2 = f"(c_op {ext} {out_t} (c_op extract {fmt_nat(bad_lo2 + slice_w - 1)} {fmt_nat(bad_lo2)} (c_var N0)))"

        if c == 0:
            spec, gold = base_s, base_g
            mistakes = [bad_g, bad_g2]
            bound = base_cost + 1
        else:
            op = rng.choice(["add", "bxor"])
            spec = f"({op} {base_s} {fmt_bv(w_out, c)})"
            gold = f"(c_op {op} {base_g} {c_const_bv(w_out, c)})"
            mistakes = [
                f"(c_op {op} {bad_g} {c_const_bv(w_out, c)})",
                f"(c_op {op} {base_g} {c_const_bv(w_out, _mutate_const(rng, w_out, c))})",
            ]
            bound = base_cost + 2
        in_type, out_type = in_t, out_t
        sample_in = _sample_bv_input(rng, w_in)

    elif kind == "slice_ext_redundant_mask":
        w_in = rng.choice([16, 32, 64])
        slice_w = rng.choice([8, 16] if w_in >= 32 else [8])
        w_out = rng.choice([w for w in BV_WIDTHS if w > slice_w])
        in_t, out_t = fmt_bv_type(w_in), fmt_bv_type(w_out)
        s_mask = (1 << slice_w) - 1
        c = _rand_const(rng, w_out)
        op = rng.choice(["add", "bxor"])
        spec = f"({op} (band (zext {out_t} (extract {fmt_nat(slice_w - 1)} N0 ^0)) {fmt_bv(w_out, s_mask)}) {fmt_bv(w_out, c)})"
        gold = f"(c_op {op} (c_op zext {out_t} (c_op extract {fmt_nat(slice_w - 1)} N0 (c_var N0))) {c_const_bv(w_out, c)})"
        mistakes = [
            f"(c_op {op} (c_op sext {out_t} (c_op extract {fmt_nat(slice_w - 1)} N0 (c_var N0))) {c_const_bv(w_out, c)})",
            f"(c_op {op} (c_op zext {out_t} (c_op extract {fmt_nat(2 * slice_w - 1)} {fmt_nat(slice_w)} (c_var N0))) {c_const_bv(w_out, c)})",
            f"(c_op {op} (c_op zext {out_t} (c_op extract {fmt_nat(slice_w - 1)} N0 (c_var N0))) {c_const_bv(w_out, _mutate_const(rng, w_out, c))})",
        ]
        bound = 4
        in_type, out_type = in_t, out_t
        sample_in = _sample_bv_input(rng, w_in)

    elif kind == "double_ext_fold":
        w_in, w_mid, w_out = rng.choice([(8, 16, 32), (8, 16, 64), (8, 32, 64), (16, 32, 64)])
        ext = rng.choice(["zext", "sext"])
        wrong_ext = "sext" if ext == "zext" else "zext"
        in_t, mid_t, out_t = fmt_bv_type(w_in), fmt_bv_type(w_mid), fmt_bv_type(w_out)
        c = _rand_const(rng, w_out, nonzero=False)
        if c == 0:
            spec = f"({ext} {out_t} ({ext} {mid_t} ^0))"
            gold = f"(c_op {ext} {out_t} (c_var N0))"
            mistakes = [f"(c_op {wrong_ext} {out_t} (c_var N0))"]
            bound = 2
        else:
            op = rng.choice(["add", "bxor", "sub"])
            spec = f"({op} ({ext} {out_t} ({ext} {mid_t} ^0)) {fmt_bv(w_out, c)})"
            gold = f"(c_op {op} (c_op {ext} {out_t} (c_var N0)) {c_const_bv(w_out, c)})"
            mistakes = [
                f"(c_op {op} (c_op {wrong_ext} {out_t} (c_var N0)) {c_const_bv(w_out, c)})",
                f"(c_op {op} (c_op {ext} {out_t} (c_var N0)) {c_const_bv(w_out, _mutate_const(rng, w_out, c))})",
            ]
            bound = 3
        in_type, out_type = in_t, out_t
        sample_in = _sample_bv_input(rng, w_in)

    elif kind == "concat_pair_from_shifts":
        w_half = rng.choice([8, 16, 32])
        w_full = w_half * 2
        ht, ft = fmt_bv_type(w_half), fmt_bv_type(w_full)
        in_type = f"(sig {ht} {ht})"
        out_type = ft
        sample_in = f"(pair {_sample_bv_input(rng, w_half)} {_sample_bv_input(rng, w_half)})"
        c = _rand_const(rng, w_full, nonzero=False)
        base_s = f"(bor (shl (zext {ft} (fst ^0)) {fmt_bv(w_full, w_half)}) (zext {ft} (snd ^0)))"
        base_g = "(c_op concat (c_op fst (c_var N0)) (c_op snd (c_var N0)))"
        bad_g = "(c_op concat (c_op snd (c_var N0)) (c_op fst (c_var N0)))"
        if c == 0:
            spec, gold = base_s, base_g
            mistakes = [bad_g, "(c_op concat (c_op fst (c_var N0)) (c_op fst (c_var N0)))"]
            bound = 2
        else:
            op = rng.choice(["bxor", "add"])
            spec = f"({op} {base_s} {fmt_bv(w_full, c)})"
            gold = f"(c_op {op} {base_g} {c_const_bv(w_full, c)})"
            mistakes = [
                f"(c_op {op} {bad_g} {c_const_bv(w_full, c)})",
                f"(c_op {op} {base_g} {c_const_bv(w_full, _mutate_const(rng, w_full, c))})",
            ]
            bound = 3

    else:  # concat_low_bytes
        w_half, w_full = rng.choice([(16, 16), (32, 32)])
        slice_w = w_full // 2
        ht = fmt_bv_type(w_half)
        in_type = f"(sig {ht} {ht})"
        out_type = ht
        sample_in = f"(pair {_sample_bv_input(rng, w_half)} {_sample_bv_input(rng, w_half)})"
        s_mask = (1 << slice_w) - 1
        c = _rand_const(rng, w_full, nonzero=False)
        base_s = (
            f"(bor (shl (band (fst ^0) {fmt_bv(w_half, s_mask)}) {fmt_bv(w_half, slice_w)}) "
            f"(band (snd ^0) {fmt_bv(w_half, s_mask)}))"
        )
        e_lo = f"{fmt_nat(slice_w - 1)} N0"
        e_hi = f"{fmt_nat(w_half - 1)} {fmt_nat(slice_w)}"
        base_g = f"(c_op concat (c_op extract {e_lo} (c_op fst (c_var N0))) (c_op extract {e_lo} (c_op snd (c_var N0))))"
        bad_g1 = f"(c_op concat (c_op extract {e_lo} (c_op snd (c_var N0))) (c_op extract {e_lo} (c_op fst (c_var N0))))"
        bad_g2 = f"(c_op concat (c_op extract {e_hi} (c_op fst (c_var N0))) (c_op extract {e_lo} (c_op snd (c_var N0))))"
        if c == 0:
            spec, gold = base_s, base_g
            mistakes = [bad_g1, bad_g2]
            bound = 4
        else:
            op = rng.choice(["bxor", "add"])
            spec = f"({op} {base_s} {fmt_bv(w_full, c)})"
            gold = f"(c_op {op} {base_g} {c_const_bv(w_full, c)})"
            mistakes = [
                f"(c_op {op} {bad_g1} {c_const_bv(w_full, c)})",
                f"(c_op {op} {base_g} {c_const_bv(w_full, _mutate_const(rng, w_full, c))})",
            ]
            bound = 5

    learn_cmd = f"LEARN L0 : (-> {in_type} {out_type}) := (lam {in_type} {spec})"
    goal_cmd = _make_goal(in_type, out_type, bound)
    return ProblemSpec(
        family="cross_width",
        template=kind,
        in_type=in_type,
        out_type=out_type,
        learn_cmd=learn_cmd,
        goal_cmd=goal_cmd,
        gold_code=gold,
        mistake_codes=mistakes,
        eval_sample_input=sample_in,
    )


# ---------------------------------------------------------------------------
# Family 4: Modular Decomposition via Local Cuts (`STEP @0 : ... := ?1`) & `c_app`
# ---------------------------------------------------------------------------

def _gen_modular_cut(rng: random.Random) -> ProblemSpec:
    kind = rng.choice([
        "cut_mul_pow2_post",
        "cut_udiv_pow2_post",
        "cut_umod_pow2_post",
        "cut_relu_post",
        "cut_bswap16_ext",
        "cut_sig_cse_post",
    ])

    if kind == "cut_mul_pow2_post":
        w = rng.choice(BV_WIDTHS)
        bt = fmt_bv_type(w)
        k = _rand_shift(rng, w, 1, w - 1)
        c = _rand_const(rng, w)
        op = rng.choice(["add", "bxor", "sub"])
        wrong_op = "sub" if op == "add" else ("bor" if op == "bxor" else "add")
        spec = f"({op} (mul ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c)})"
        inner_good = f"(c_op shl (c_var N0) {c_const_bv(w, k)})"
        inner_mistakes = [
            f"(c_op shl (c_var N0) {c_const_bv(w, _mutate_shift(w, k))})",
            f"(c_op lshr (c_var N0) {c_const_bv(w, k)})",
        ]
        outer_hole = f"(c_op {op} (c_app ?2 (c_var N0)) {c_const_bv(w, c)})"
        outer_slot = f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})"
        outer_mistakes = [
            f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, _mutate_const(rng, w, c))})",
            f"(c_op {wrong_op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})",
        ]
        gold_code = f"(c_op {op} {inner_good} {c_const_bv(w, c)})"
        false_cut_prop = f"(pi {bt} (Eq _ (L0 ^0) {fmt_bv(w, 0)}))"
        in_type, mid_type, out_type = bt, bt, bt
        sample_in = _sample_bv_input(rng, w)
        bound = 3

    elif kind == "cut_udiv_pow2_post":
        w = rng.choice(BV_WIDTHS)
        bt = fmt_bv_type(w)
        k1 = _rand_shift(rng, w, 1, w - 2)
        k2 = _rand_shift(rng, w, 1, w - 1 - k1)
        ktot = k1 + k2
        c = _rand_const(rng, w)
        op = rng.choice(["bxor", "add"])
        wrong_op = "bor" if op == "bxor" else "sub"
        spec = f"({op} (div (div ^0 {fmt_bv(w, 1 << k1)}) {fmt_bv(w, 1 << k2)}) {fmt_bv(w, c)})"
        inner_good = f"(c_op lshr (c_var N0) {c_const_bv(w, ktot)})"
        inner_mistakes = [
            f"(c_op ashr (c_var N0) {c_const_bv(w, ktot)})",
            f"(c_op lshr (c_var N0) {c_const_bv(w, _mutate_shift(w, ktot))})",
        ]
        outer_hole = f"(c_op {op} (c_app ?2 (c_var N0)) {c_const_bv(w, c)})"
        outer_slot = f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})"
        outer_mistakes = [
            f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, _mutate_const(rng, w, c))})",
            f"(c_op {wrong_op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})",
        ]
        gold_code = f"(c_op {op} {inner_good} {c_const_bv(w, c)})"
        false_cut_prop = f"(pi {bt} (Eq _ (L0 ^0) ^0))"
        in_type, mid_type, out_type = bt, bt, bt
        sample_in = _sample_bv_input(rng, w)
        bound = 3

    elif kind == "cut_umod_pow2_post":
        w = rng.choice(BV_WIDTHS)
        bt = fmt_bv_type(w)
        k = _rand_shift(rng, w, 1, w - 1)
        m = (1 << k) - 1
        c = _rand_const(rng, w)
        op = rng.choice(["add", "bxor"])
        wrong_op = "sub" if op == "add" else "band"
        spec = f"({op} (mod ^0 {fmt_bv(w, 1 << k)}) {fmt_bv(w, c)})"
        inner_good = f"(c_op band (c_var N0) {c_const_bv(w, m)})"
        inner_mistakes = [
            f"(c_op band (c_var N0) {c_const_bv(w, 1 << k)})",
            f"(c_op bor (c_var N0) {c_const_bv(w, m)})",
        ]
        outer_hole = f"(c_op {op} (c_app ?2 (c_var N0)) {c_const_bv(w, c)})"
        outer_slot = f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})"
        outer_mistakes = [
            f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, _mutate_const(rng, w, c))})",
            f"(c_op {wrong_op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})",
        ]
        gold_code = f"(c_op {op} {inner_good} {c_const_bv(w, c)})"
        false_cut_prop = f"(pi {bt} (Eq _ (L0 ^0) {fmt_bv(w, 0)}))"
        in_type, mid_type, out_type = bt, bt, bt
        sample_in = _sample_bv_input(rng, w)
        bound = 3

    elif kind == "cut_relu_post":
        w = rng.choice(BV_WIDTHS)
        bt = fmt_bv_type(w)
        c = _rand_const(rng, w)
        op = rng.choice(["add", "bxor"])
        wrong_op = "sub" if op == "add" else "bor"
        spec = f"({op} (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, 0)} ^0) {fmt_bv(w, c)})"
        inner_good = f"(c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 1)})))"
        inner_mistakes = [
            f"(c_op band (c_var N0) (c_op bnot (c_op lshr (c_var N0) {c_const_bv(w, w - 1)})))",
            f"(c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {c_const_bv(w, w - 2)})))",
        ]
        outer_hole = f"(c_op {op} (c_app ?2 (c_var N0)) {c_const_bv(w, c)})"
        outer_slot = f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})"
        outer_mistakes = [
            f"(c_op {op} (c_app @0 (c_var N0)) {c_const_bv(w, _mutate_const(rng, w, c))})",
            f"(c_op {wrong_op} (c_app @0 (c_var N0)) {c_const_bv(w, c)})",
        ]
        gold_code = f"(c_op {op} {inner_good} {c_const_bv(w, c)})"
        false_cut_prop = f"(pi {bt} (Eq _ (L0 ^0) ^0))"
        in_type, mid_type, out_type = bt, bt, bt
        sample_in = _sample_bv_input(rng, w)
        bound = 5

    elif kind == "cut_bswap16_ext":
        w_out = rng.choice([32, 64])
        ext = rng.choice(["zext", "sext"])
        wrong_ext = "sext" if ext == "zext" else "zext"
        out_t = fmt_bv_type(w_out)
        c = _rand_const(rng, w_out)
        op = rng.choice(["bxor", "add"])
        spec = f"({op} ({ext} {out_t} (concat (extract N7 N0 ^0) (extract N15 N8 ^0))) {fmt_bv(w_out, c)})"
        bswap_good = "(c_op concat (c_op extract N7 N0 (c_var N0)) (c_op extract N15 N8 (c_var N0)))"
        bswap_bad = "(c_op concat (c_op extract N15 N8 (c_var N0)) (c_op extract N7 N0 (c_var N0)))"
        slot_inner_good = bswap_good
        hole_inner_good = f"(c_op {ext} {out_t} {bswap_good})"
        hole_inner_mistakes = [
            f"(c_op {wrong_ext} {out_t} {bswap_good})",
            f"(c_op {ext} {out_t} {bswap_bad})",
        ]
        outer_hole = f"(c_op {op} (c_app ?2 (c_var N0)) {c_const_bv(w_out, c)})"
        outer_slot = f"(c_op {op} (c_op {ext} {out_t} (c_app @0 (c_var N0))) {c_const_bv(w_out, c)})"
        outer_mistakes = [
            f"(c_op {op} (c_op {wrong_ext} {out_t} (c_app @0 (c_var N0))) {c_const_bv(w_out, c)})",
            f"(c_op {op} (c_op {ext} {out_t} (c_app @0 (c_var N0))) {c_const_bv(w_out, _mutate_const(rng, w_out, c))})",
        ]
        gold_code = f"(c_op {op} {hole_inner_good} {c_const_bv(w_out, c)})"
        false_cut_prop = f"(pi BV16 (Eq _ (L0 ^0) {fmt_bv(w_out, 0)}))"
        in_type, mid_type, out_type = "BV16", "BV16", out_t
        sample_in = _sample_bv_input(rng, 16)
        bound = 6

    else:  # cut_sig_cse_post
        w = rng.choice(BV_WIDTHS)
        bt = fmt_bv_type(w)
        sig2 = f"(sig {bt} {bt})"
        op1 = rng.choice(["add", "bxor", "sub"])
        wrong_op1 = "sub" if op1 == "add" else ("bor" if op1 == "bxor" else "add")
        c = _rand_const(rng, w)
        spec = f"(add (mul ({op1} (fst ^0) (snd ^0)) ({op1} (fst ^0) (snd ^0))) {fmt_bv(w, c)})"
        inner_op1 = f"(c_op {op1} (c_op fst (c_var N0)) (c_op snd (c_var N0)))"
        bad_op1 = f"(c_op {wrong_op1} (c_op fst (c_var N0)) (c_op snd (c_var N0)))"
        slot_inner_good = inner_op1
        hole_inner_good = f"(c_let {inner_op1} (c_op mul (c_var N1) (c_var N1)))"
        hole_inner_mistakes = [
            f"(c_let {bad_op1} (c_op mul (c_var N1) (c_var N1)))",
            f"(c_let {inner_op1} (c_op add (c_var N1) (c_var N1)))",
        ]
        outer_hole = f"(c_op add (c_app ?2 (c_var N0)) {c_const_bv(w, c)})"
        outer_slot = f"(c_let (c_app @0 (c_var N0)) (c_op add (c_op mul (c_var N1) (c_var N1)) {c_const_bv(w, c)}))"
        outer_mistakes = [
            f"(c_let (c_app @0 (c_var N0)) (c_op sub (c_op mul (c_var N1) (c_var N1)) {c_const_bv(w, c)}))",
            f"(c_let (c_app @0 (c_var N0)) (c_op add (c_op mul (c_var N1) (c_var N1)) {c_const_bv(w, _mutate_const(rng, w, c))}))",
        ]
        gold_code = f"(c_let {inner_op1} (c_op add (c_op mul (c_var N1) (c_var N1)) {c_const_bv(w, c)}))"
        false_cut_prop = f"(pi {sig2} (Eq _ (L0 ^0) {fmt_bv(w, 0)}))"
        in_type, mid_type, out_type = sig2, bt, bt
        sample_in = f"(pair {_sample_bv_input(rng, w)} {_sample_bv_input(rng, w)})"
        bound = 4

    if kind not in ("cut_bswap16_ext", "cut_sig_cse_post"):
        slot_inner_good = inner_good
        hole_inner_good = inner_good
        hole_inner_mistakes = inner_mistakes

    learn_cmd = f"LEARN L0 : (-> {in_type} {out_type}) := (lam {in_type} {spec})"
    goal_cmd = _make_goal(in_type, out_type, bound)
    return ProblemSpec(
        family="modular_cut",
        template=kind,
        in_type=in_type,
        out_type=out_type,
        learn_cmd=learn_cmd,
        goal_cmd=goal_cmd,
        gold_code=gold_code,
        mistake_codes=hole_inner_mistakes,
        eval_sample_input=sample_in,
        cut_mid_type=mid_type,
        cut_slot_inner_good=slot_inner_good,
        cut_hole_inner_good=hole_inner_good,
        cut_hole_inner_mistakes=hole_inner_mistakes,
        cut_outer_hole_template=outer_hole,
        cut_outer_slot_good=outer_slot,
        cut_outer_slot_mistakes=outer_mistakes,
        false_cut_prop=false_cut_prop,
    )


FAMILY_GENERATORS = {
    "unary_bithack": _gen_unary_bithack,
    "multi_arg_dag": _gen_multi_arg_dag,
    "cross_width": _gen_cross_width,
    "modular_cut": _gen_modular_cut,
}


def sample_problem(family: str, rng: random.Random) -> ProblemSpec:
    """Sample a single ProblemSpec from the named family."""
    return FAMILY_GENERATORS[family](rng)


# ---------------------------------------------------------------------------
# Trace Builders (Clean, Mistake/O_FUZZ/BACK, Child-BACK, EVAL)
# ---------------------------------------------------------------------------

def _smt_fails_on_candidate(
    setup_cmds: Sequence[str],
    prefix_cmds: Sequence[str],
    test_cmds: Sequence[str],
    smt_cmd: str,
) -> str | None:
    """Verify `smt_cmd` produces `FAIL E_CONF` and return the reply string (or `None`)."""
    sess = tracett_core.Session()
    for c in setup_cmds:
        rep = sess.step_str(c)
        if rep.startswith("FAIL"):
            return None
    for c in prefix_cmds:
        rep = sess.step_str(c)
        if rep.startswith("FAIL"):
            return None
    for c in test_cmds:
        rep = sess.step_str(c)
        if rep.startswith("FAIL"):
            return None
    rep = sess.step_str(smt_cmd)
    return rep if rep.startswith("FAIL E_CONF") else None


def _fuzz_fails_on_candidate(
    setup_cmds: Sequence[str],
    prefix_cmds: Sequence[str],
    test_cmds: Sequence[str],
    fuzz_cmd: str,
) -> str | None:
    """Verify `fuzz_cmd` produces `FAIL E_TEST` and return the reply string (or `None`)."""
    sess = tracett_core.Session()
    for c in setup_cmds:
        rep = sess.step_str(c)
        if rep.startswith("FAIL"):
            return None
    for c in prefix_cmds:
        rep = sess.step_str(c)
        if rep.startswith("FAIL"):
            return None
    for c in test_cmds:
        rep = sess.step_str(c)
        if rep.startswith("FAIL"):
            return None
    rep = sess.step_str(fuzz_cmd)
    return rep if rep.startswith("FAIL E_TEST") else None


def _extract_wit_input_from_reply(reply: str) -> str | None:
    """Extract the `^0` witness literal from `FAIL ... WIT [ ^0 := <val> ; ]`."""
    marker = "WIT [ ^0 := "
    idx = reply.find(marker)
    if idx < 0:
        return None
    rest = reply[idx + len(marker) :]
    semi = rest.find(" ;")
    if semi <= 0:
        return None
    val = rest[:semi].strip()
    return val if val else None


def _eval_cmd_succeeds(setup_cmds: Sequence[str], prior_cmds: Sequence[str], eval_cmd: str) -> str | None:
    """Run `eval_cmd` on a fresh shadow session and return the `RES <val>` payload (or `None`)."""
    sess = tracett_core.Session()
    for c in list(setup_cmds) + list(prior_cmds):
        sess.step_str(c)
    toks = list(tracett_core.py_tokenize(eval_cmd))
    for i, t in enumerate(toks):
        if not sess.logit_mask(toks[:i])[t]:
            return None
    if not sess.logit_mask(toks)[TOK_NEWLINE]:
        return None
    rep = sess.step_str(eval_cmd)
    if rep.startswith("RES "):
        return rep[4:].strip()
    return None


def _build_chained_eval_cmds(spec: ProblemSpec, rng: random.Random) -> list[str]:
    """Build domain-general 2-step chained EVAL or `EVAL (L0 (bv W N0))` constant-offset probes
    strictly on existing ID templates (zero contamination of frozen OOD templates).
    """
    if spec.family != "unary_bithack" or spec.in_type not in ("BV8", "BV16", "BV32", "BV64"):
        return list(spec.fold_eval_cmds)
    bt = spec.in_type
    zero_lit = f"(bv {bt} N0)"
    # 1. Direct zero-probe on additive/XOR linear folds: `EVAL (L0 (bv W N0))` immediately
    #    reveals the exact net constant offset for any number of folded constants!
    if spec.template in (
        "sub_add_const_fold",
        "sub_neg_fold",
        "mul_pow2_plus_c",
        "double_xor",
        "masked_xor_fold",
        "affine_fold",
    ):
        probe_cmd = f"EVAL (L0 {zero_lit})"
        if _eval_cmd_succeeds(spec.setup_cmds, [], probe_cmd) is not None:
            if spec.template == "affine_fold" and spec.fold_eval_cmds and rng.random() < 0.5:
                # 2-step chained EVAL: probe L0(0) and L0(1) to read both offset and slope!
                probe1 = f"EVAL (L0 (bv {bt} N1))"
                if _eval_cmd_succeeds(spec.setup_cmds, [probe_cmd], probe1) is not None:
                    return [probe_cmd, probe1]
            return [probe_cmd]
    # 2. 2-step chained EVAL on nested binary constant expressions in `shift_mask_fold` / `align_down`
    if spec.fold_eval_cmds and len(spec.fold_eval_cmds) == 1:
        fcmd = spec.fold_eval_cmds[0]
        # e.g. `EVAL (band (lshr (bv ...) (bv ...)) (bv ...))` -> decompose inner `(lshr ...)` first!
        if fcmd.startswith("EVAL (band (lshr "):
            inner_start = fcmd.index("(lshr ")
            depth = 0
            inner_end = -1
            for i in range(inner_start, len(fcmd)):
                if fcmd[i] == "(":
                    depth += 1
                elif fcmd[i] == ")":
                    depth -= 1
                    if depth == 0:
                        inner_end = i + 1
                        break
            if inner_end > inner_start:
                inner_expr = fcmd[inner_start:inner_end]
                step1 = f"EVAL {inner_expr}"
                res1 = _eval_cmd_succeeds(spec.setup_cmds, [], step1)
                if res1 is not None:
                    step2 = fcmd[:inner_start] + res1 + fcmd[inner_end:]
                    if _eval_cmd_succeeds(spec.setup_cmds, [step1], step2) is not None:
                        return [step1, step2]
    return list(spec.fold_eval_cmds)


def build_gold_solver_cmds(spec: ProblemSpec, rng: random.Random | None = None) -> list[str]:
    """Build clean canonical post-setup solver commands (`STEP ...` through `QED`)."""
    code_ty = f"(Code {spec.in_type} {spec.out_type})"
    if spec.family == "modular_cut" and spec.cut_outer_hole_template and spec.cut_hole_inner_good:
        use_two_stage = (
            (rng is not None)
            and (rng.random() < 0.45)
            and bool(spec.cut_outer_slot_good)
            and bool(spec.cut_slot_inner_good)
        )
        if use_two_stage:
            mid_code_ty = f"(Code {spec.in_type} {spec.cut_mid_type})"
            return [
                f"STEP @0 : {mid_code_ty} := {spec.cut_slot_inner_good}",
                f"STEP @1 : {code_ty} := {spec.cut_outer_slot_good}",
                "TRY ?0 := (pair @1 (pair ?1 ?2))",
                "CALL ?1 := O_SMT",
                "TRY ?2 := decide",
                "QED",
            ]
        return [
            f"STEP @0 : {code_ty} := ?1",
            f"TRY ?1 := {spec.cut_outer_hole_template}",
            f"TRY ?2 := {spec.cut_hole_inner_good}",
            "TRY ?0 := (pair @0 (pair ?3 ?4))",
            "CALL ?3 := O_SMT",
            "TRY ?4 := decide",
            "QED",
        ]

    return [
        f"STEP @0 : {code_ty} := {spec.gold_code}",
        "TRY ?0 := (pair @0 (pair ?1 ?2))",
        "CALL ?1 := O_SMT",
        "TRY ?2 := decide",
        "QED",
    ]


def build_trace(
    spec: ProblemSpec,
    rng: random.Random,
    *,
    with_mistake: bool,
    eval_prob: float = 0.20,
    pass_fuzz_prob: float = 0.15,
    smt_mistake_prob: float = 0.50,
    use_fold_eval: bool = True,
    wit_eval_prob: float = 0.0,
    chained_eval_prob: float = 0.0,
) -> list[str]:
    """Build a complete verified command list (`LEARN`, `GOAL`, ..., `QED`)."""
    setup = spec.setup_cmds
    code_ty = f"(Code {spec.in_type} {spec.out_type})"
    cmds: list[str] = list(setup)

    if spec.family == "modular_cut":
        return _build_modular_cut_trace(
            spec,
            rng,
            with_mistake=with_mistake,
            eval_prob=eval_prob,
            pass_fuzz_prob=pass_fuzz_prob,
            smt_mistake_prob=smt_mistake_prob,
        )

    # Optional pre-STEP EVAL sanity check on L0 (only when no fold_eval_cmds will run immediately)
    if not (use_fold_eval and spec.fold_eval_cmds) and rng.random() < eval_prob * 0.5:
        cmds.append(f"EVAL (L0 {spec.eval_sample_input})")

    if with_mistake and spec.mistake_codes:
        n_mistakes = 2 if (len(spec.mistake_codes) >= 2 and rng.random() < 0.30) else 1
        candidates = list(spec.mistake_codes)
        rng.shuffle(candidates)
        added = 0
        for m_code in candidates:
            if added >= n_mistakes:
                break
            test_cmds = [
                f"STEP @0 : {code_ty} := {m_code}",
                "TRY ?0 := (pair @0 (pair ?1 ?2))",
            ]
            use_smt_fail = rng.random() < smt_mistake_prob
            fail_reply = (
                _smt_fails_on_candidate(setup, [], test_cmds, "CALL ?1 := O_SMT")
                if use_smt_fail
                else None
            )
            fail_cmd = "CALL ?1 := O_SMT"
            if fail_reply is None:
                fail_reply = _fuzz_fails_on_candidate(setup, [], test_cmds, "CALL _ := O_FUZZ ?1")
                fail_cmd = "CALL _ := O_FUZZ ?1"
            if fail_reply is not None:
                cmds.extend(test_cmds)
                cmds.append(fail_cmd)
                # Phase 6.3: Witness-driven EVAL probing (`EVAL (L0 <wit>)` [+ `EVAL (run @0 <wit>)`]) before BACK @0!
                if wit_eval_prob > 0.0 and rng.random() < wit_eval_prob:
                    wit_val = _extract_wit_input_from_reply(fail_reply)
                    if wit_val is not None:
                        probe_l0 = f"EVAL (L0 {wit_val})"
                        if _eval_cmd_succeeds(setup, cmds[len(setup) :], probe_l0) is not None:
                            cmds.append(probe_l0)
                            if rng.random() < 0.5:
                                probe_run = f"EVAL (run @0 {wit_val})"
                                if _eval_cmd_succeeds(setup, cmds[len(setup) :], probe_run) is not None:
                                    cmds.append(probe_run)
                cmds.append("BACK @0")
                added += 1

    # Deterministic EVAL constant-folding (or chained/zero-probe EVAL) right before proposing gold STEP @0
    if use_fold_eval and spec.fold_eval_cmds:
        if chained_eval_prob > 0.0 and rng.random() < chained_eval_prob:
            cmds.extend(_build_chained_eval_cmds(spec, rng))
        else:
            cmds.extend(spec.fold_eval_cmds)

    cmds.append(f"STEP @0 : {code_ty} := {spec.gold_code}")
    if rng.random() < eval_prob * 0.5:
        if rng.random() < 0.5:
            cmds.append("EVAL (cost @0)")
        else:
            cmds.append(f"EVAL (run @0 {spec.eval_sample_input})")
    cmds.append("TRY ?0 := (pair @0 (pair ?1 ?2))")
    if rng.random() < pass_fuzz_prob:
        cmds.append("CALL _ := O_FUZZ ?1")
    cmds.append("CALL ?1 := O_SMT")
    cmds.append("TRY ?2 := decide")
    cmds.append("QED")
    return cmds


def _build_modular_cut_trace(
    spec: ProblemSpec,
    rng: random.Random,
    *,
    with_mistake: bool,
    eval_prob: float,
    pass_fuzz_prob: float,
    smt_mistake_prob: float = 0.50,
) -> list[str]:
    """Build a Family-4 trace: aborted false cut, child-BACK @1, child-BACK ?2, or clean c_app."""
    setup = spec.setup_cmds
    code_ty = f"(Code {spec.in_type} {spec.out_type})"
    mid_code_ty = f"(Code {spec.in_type} {spec.cut_mid_type})"
    assert spec.cut_slot_inner_good is not None
    assert spec.cut_hole_inner_good is not None
    assert spec.cut_outer_hole_template is not None
    assert spec.cut_outer_slot_good is not None

    cmds: list[str] = list(setup)

    if not with_mistake:
        if rng.random() < eval_prob:
            cmds.append(f"EVAL (L0 {spec.eval_sample_input})")
        cmds.extend(build_gold_solver_cmds(spec, rng))
        return cmds

    pattern = rng.choice(["aborted_cut", "child_back_slot", "child_back_cut_hole"])

    if pattern == "aborted_cut" and spec.false_cut_prop:
        test_cmds = [f"STEP @0 : {spec.false_cut_prop} := ?1"]
        if _fuzz_fails_on_candidate(setup, [], test_cmds, "CALL _ := O_FUZZ ?1"):
            cmds.extend(test_cmds)
            cmds.append("CALL _ := O_FUZZ ?1")
            cmds.append("BACK ?1")
        cmds.append(f"STEP @0 : {code_ty} := ?1")
        cmds.append(f"TRY ?1 := {spec.cut_outer_hole_template}")
        cmds.append(f"TRY ?2 := {spec.cut_hole_inner_good}")
        if rng.random() < eval_prob:
            cmds.append("EVAL (cost @0)")
        cmds.append("TRY ?0 := (pair @0 (pair ?3 ?4))")
        if rng.random() < pass_fuzz_prob:
            cmds.append("CALL _ := O_FUZZ ?3")
        cmds.append("CALL ?3 := O_SMT")
        cmds.append("TRY ?4 := decide")
        cmds.append("QED")
        return cmds

    if pattern == "child_back_slot" and spec.cut_outer_slot_mistakes:
        # Earlier Zone-3 STEP @0 (and optional EVAL) SURVIVES across child BACK @1!
        prefix: list[str] = []
        if rng.random() < eval_prob:
            prefix.append(f"EVAL (L0 {spec.eval_sample_input})")
        prefix.append(f"STEP @0 : {mid_code_ty} := {spec.cut_slot_inner_good}")
        cmds.extend(prefix)

        n_mistakes = 2 if (len(spec.cut_outer_slot_mistakes) >= 2 and rng.random() < 0.25) else 1
        cands = list(spec.cut_outer_slot_mistakes)
        rng.shuffle(cands)
        added = 0
        for m_outer in cands:
            if added >= n_mistakes:
                break
            test_cmds = [
                f"STEP @1 : {code_ty} := {m_outer}",
                "TRY ?0 := (pair @1 (pair ?1 ?2))",
            ]
            if rng.random() < smt_mistake_prob and _smt_fails_on_candidate(
                setup, prefix, test_cmds, "CALL ?1 := O_SMT"
            ):
                cmds.extend(test_cmds)
                cmds.append("CALL ?1 := O_SMT")
                cmds.append("BACK @1")
                added += 1
            elif _fuzz_fails_on_candidate(setup, prefix, test_cmds, "CALL _ := O_FUZZ ?1"):
                cmds.extend(test_cmds)
                cmds.append("CALL _ := O_FUZZ ?1")
                cmds.append("BACK @1")
                added += 1

        cmds.append(f"STEP @1 : {code_ty} := {spec.cut_outer_slot_good}")
        if rng.random() < eval_prob:
            cmds.append("EVAL (cost @1)")
        cmds.append("TRY ?0 := (pair @1 (pair ?1 ?2))")
        if rng.random() < pass_fuzz_prob:
            cmds.append("CALL _ := O_FUZZ ?1")
        cmds.append("CALL ?1 := O_SMT")
        cmds.append("TRY ?2 := decide")
        cmds.append("QED")
        return cmds

    # Pattern `child_back_cut_hole`: STEP @0 := ?1 and TRY ?1 SURVIVE across BACK ?2!
    prefix = [
        f"STEP @0 : {code_ty} := ?1",
        f"TRY ?1 := {spec.cut_outer_hole_template}",
    ]
    cmds.extend(prefix)
    cands = list(spec.cut_hole_inner_mistakes)
    rng.shuffle(cands)
    for m_inner in cands:
        test_cmds = [
            f"TRY ?2 := {m_inner}",
            "TRY ?0 := (pair @0 (pair ?3 ?4))",
        ]
        if rng.random() < smt_mistake_prob and _smt_fails_on_candidate(
            setup, prefix, test_cmds, "CALL ?3 := O_SMT"
        ):
            cmds.extend(test_cmds)
            cmds.append("CALL ?3 := O_SMT")
            cmds.append("BACK ?2")
            break
        if _fuzz_fails_on_candidate(setup, prefix, test_cmds, "CALL _ := O_FUZZ ?3"):
            cmds.extend(test_cmds)
            cmds.append("CALL _ := O_FUZZ ?3")
            cmds.append("BACK ?2")
            break
    cmds.append(f"TRY ?2 := {spec.cut_hole_inner_good}")
    cmds.append("TRY ?0 := (pair @0 (pair ?3 ?4))")
    if rng.random() < pass_fuzz_prob:
        cmds.append("CALL _ := O_FUZZ ?3")
    cmds.append("CALL ?3 := O_SMT")
    cmds.append("TRY ?4 := decide")
    cmds.append("QED")
    return cmds


# ---------------------------------------------------------------------------
# Stage-1 Mutation-Boundary Prefix-Deduplicated Segment Extractor
# ---------------------------------------------------------------------------

@dataclass
class _ZoneEntry:
    eid: int
    kind: str  # "turn" | "ban"
    cmd_toks: list[int]
    rep_toks: list[int]
    is_diagnostic: bool = False


def _entry_tokens(entry: _ZoneEntry) -> list[int]:
    if entry.kind == "ban":
        return entry.rep_toks + [TOK_NEWLINE]
    return entry.cmd_toks + [TOK_NEWLINE] + entry.rep_toks + [TOK_NEWLINE]


def _build_snapshot(
    z1: Sequence[_ZoneEntry],
    z2: Sequence[_ZoneEntry],
    z3: Sequence[_ZoneEntry],
    *,
    include_eos: bool = False,
) -> list[int]:
    out = [TOK_BOS]
    for e in z1:
        out.extend(_entry_tokens(e))
    out.append(TOK_Z2)
    for e in z2:
        out.extend(_entry_tokens(e))
    out.append(TOK_Z3)
    for e in z3:
        out.extend(_entry_tokens(e))
    if include_eos:
        out.append(TOK_EOS)
    return out


def _is_lemma_token(tok: int) -> bool:
    return (TOK_LEM0 <= tok <= TOK_LEM15) or tok == TOK_LEM_PLUS


def _is_diagnostic_cmd(cmd_toks: Sequence[int]) -> bool:
    """Return True for diagnostic calls: `EVAL ...` or `CALL _ := O_FUZZ ...` / `CALL _ := O_SMT ...`."""
    if not cmd_toks:
        return False
    if cmd_toks[0] == TOK_EVAL:
        return True
    if cmd_toks[0] == TOK_CALL and len(cmd_toks) >= 2 and cmd_toks[1] == TOK_UNDERSCORE:
        return True
    return False


def _is_mid_branch_lemma_cmd(cmd_toks: Sequence[int]) -> bool:
    """Return True for `LEARN Lk ...` or `CALL Lk := ...`."""
    if not cmd_toks:
        return False
    if cmd_toks[0] == TOK_LEARN:
        return True
    if cmd_toks[0] == TOK_CALL and len(cmd_toks) >= 2 and _is_lemma_token(cmd_toks[1]):
        return True
    return False


def _strip_wit_tokens_and_weights(
    toks: list[int],
    wts: list[float],
) -> tuple[list[int], list[float]]:
    """Strip `WIT [ ... ]` spans from `(toks, wts)` while preserving exact alignment."""
    out_t: list[int] = []
    out_w: list[float] = []
    i = 0
    n = len(toks)
    while i < n:
        if toks[i] == TOK_WIT and i + 1 < n and toks[i + 1] == TOK_LBRACK:
            assert wts[i] == 0.0, "WIT token must always live in a weight-0 kernel reply"
            depth = 0
            i += 1
            while i < n:
                assert wts[i] == 0.0, "WIT payload must always have weight 0.0"
                if toks[i] == TOK_LBRACK:
                    depth += 1
                elif toks[i] == TOK_RBRACK:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            continue
        out_t.append(toks[i])
        out_w.append(wts[i])
        i += 1
    return out_t, out_w


TRACE_FORMATS: tuple[str, ...] = ("three_zone", "three_zone_no_wit", "flat_cot")


def extract_sft_segments(
    cmds: list[str],
    rolled_back_weight: float = 0.0,
    trace_format: str = "three_zone",
    backend: str = "track_a",
    wit_policy: str = "all",
) -> list[tuple[list[int], list[float]]]:
    """Replay `cmds` through a fresh `tracett_core.Session` and extract Stage-1 SFT segments.

    Verifies 100% logit-mask validity for every token (plus terminating `\\n`) of every
    command, asserts `session.succeeded == True`, and serializes according to `trace_format`:
      - `three_zone`: splits at `BACK`/mid-branch `LEARN` mutations with exact prefix-dedup masking.
      - `three_zone_no_wit`: identical to `three_zone`, stripping `WIT [ ... ]` from replies.
      - `flat_cot`: single continuous chronological `<BOS> ... <EOS>` transcript with no Zone-3
        truncation and identical per-command loss weights (`0.0` on framing/Z1/replies/rolled-back).
    Supports `backend="track_a"` or `"lean"` and `wit_policy="all"|"latest_<k>"|"none"`.
    """
    if trace_format not in TRACE_FORMATS:
        raise ValueError(f"Unknown trace_format: {trace_format!r}; expected one of {TRACE_FORMATS}")
    latest_k: int | None = None
    if wit_policy == "all":
        pass
    elif wit_policy == "none":
        pass
    elif wit_policy.startswith("latest_") and wit_policy[7:].isdigit():
        latest_k = int(wit_policy[7:])
    else:
        raise ValueError(f"Unknown wit_policy: {wit_policy!r}")

    sess = tracett_core.Session(backend=backend)
    z1: list[_ZoneEntry] = []
    z2: list[_ZoneEntry] = []
    z3: list[_ZoneEntry] = []

    goal_started = False
    next_eid = 0
    rolled_back_eids: set[int] = set()
    # Chronological post-GOAL events for `flat_cot`: `(eid, kind, cmd_toks, rep_toks, is_diag, is_rec_back)`
    chrono_post_goal: list[tuple[int, str, list[int], list[int], bool, bool]] = []

    # Pass 1: replay commands, verify logit mask + kernel snapshots, record segment boundaries.
    # Each recorded event is `(z1_snap, z2_snap, z3_snap, tail_cmd_toks | None, tail_weight, is_eos)`.
    raw_segments: list[
        tuple[list[_ZoneEntry], list[_ZoneEntry], list[_ZoneEntry], list[int] | None, float, bool]
    ] = []

    for cmd in cmds:
        cmd_toks = list(tracett_core.py_tokenize(cmd))
        # Assert every token + terminating newline is allowed by the LL(2)+scope logit mask.
        for i in range(len(cmd_toks)):
            mask = sess.logit_mask(cmd_toks[:i])
            if not mask[cmd_toks[i]]:
                raise AssertionError(
                    f"logit_mask blocked token {cmd_toks[i]} at pos {i} in command: {cmd}"
                )
        if not sess.logit_mask(cmd_toks)[TOK_NEWLINE]:
            raise AssertionError(f"logit_mask blocked newline at end of command: {cmd}")

        snap_before = list(sess.snapshot_tokens())
        expected_before = _build_snapshot(z1, z2, z3, include_eos=False)
        if snap_before != expected_before:
            raise AssertionError(
                f"Mirrored snapshot mismatch before command {cmd!r}: "
                f"len(actual)={len(snap_before)} vs len(expected)={len(expected_before)}"
            )

        rep_toks_u8, rep_str = sess.step_tokens(cmd_toks)
        rep_toks = list(rep_toks_u8)
        snap_after = list(sess.snapshot_tokens())

        # Case 1: Pre-GOAL Zone-1 setup commands
        if not goal_started:
            if rep_toks and rep_toks[0] == TOK_OK:
                z1.append(_ZoneEntry(next_eid, "turn", cmd_toks, rep_toks))
                next_eid += 1
                if cmd_toks and cmd_toks[0] == TOK_GOAL:
                    goal_started = True
            # Verify mirror matches kernel
            if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
                raise AssertionError(f"Mirrored snapshot mismatch after pre-GOAL command: {cmd!r}")
            continue

        # Case 2: Successful `BACK` mutation (`BAN` reply)
        if cmd_toks and cmd_toks[0] == TOK_BACK and rep_toks and rep_toks[0] == TOK_BAN:
            # Recovery BACK iff truncated suffix contained a FAIL -> kernel includes TOK_FAIL in BAN reply
            is_recovery = TOK_FAIL in rep_toks
            raw_segments.append(
                (list(z1), list(z2), list(z3), list(cmd_toks), 1.0 if is_recovery else 0.0, False)
            )
            chrono_post_goal.append((next_eid, "back", list(cmd_toks), list(rep_toks), False, is_recovery))

            # Determine exact cut_idx in z3 directly from snap_after
            z3_marker_pos = snap_after.index(TOK_Z3)
            z3_after_toks = snap_after[z3_marker_pos + 1 :]
            ban_entry = _ZoneEntry(next_eid, "ban", [], rep_toks)
            next_eid += 1

            if len(z3_after_toks) == 0:
                # Root-emptying BACK: all of z3 truncated, BAN appended to Zone 2
                for e in z3:
                    rolled_back_eids.add(e.eid)
                z3 = []
                z2.append(ban_entry)
            else:
                ban_toks_nl = _entry_tokens(ban_entry)
                if z3_after_toks[-len(ban_toks_nl) :] != ban_toks_nl:
                    raise AssertionError(f"Expected child BAN at tail of Zone 3 after {cmd!r}")
                surviving_z3_toks = z3_after_toks[: -len(ban_toks_nl)]
                # Match prefix of z3 entries
                acc: list[int] = []
                cut_idx = -1
                if len(surviving_z3_toks) == 0:
                    cut_idx = 0
                else:
                    for idx, e in enumerate(z3):
                        acc.extend(_entry_tokens(e))
                        if acc == surviving_z3_toks:
                            cut_idx = idx + 1
                            break
                if cut_idx < 0:
                    raise AssertionError(f"Could not locate exact Zone-3 cut index after {cmd!r}")
                for e in z3[cut_idx:]:
                    rolled_back_eids.add(e.eid)
                z3 = z3[:cut_idx] + [ban_entry]

            if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
                raise AssertionError(f"Mirrored snapshot mismatch after BACK command: {cmd!r}")
            continue

        # Case 3: Mid-branch `LEARN` / `CALL Lk` mutation into Zone 2
        if _is_mid_branch_lemma_cmd(cmd_toks) and rep_toks and rep_toks[0] == TOK_OK:
            raw_segments.append((list(z1), list(z2), list(z3), list(cmd_toks), 1.0, False))
            chrono_post_goal.append((next_eid, "learn", list(cmd_toks), list(rep_toks), False, False))
            z2.append(_ZoneEntry(next_eid, "turn", cmd_toks, rep_toks))
            next_eid += 1
            if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
                raise AssertionError(f"Mirrored snapshot mismatch after mid-branch LEARN: {cmd!r}")
            continue

        # Case 4: Normal Zone-3 turn (STEP, TRY, CALL, EVAL, FOCUS, QED, or non-mutating FAIL)
        is_diag = _is_diagnostic_cmd(cmd_toks)
        chrono_post_goal.append((next_eid, "turn", list(cmd_toks), list(rep_toks), is_diag, False))
        z3.append(
            _ZoneEntry(
                eid=next_eid,
                kind="turn",
                cmd_toks=cmd_toks,
                rep_toks=rep_toks,
                is_diagnostic=is_diag,
            )
        )
        next_eid += 1
        if snap_after != _build_snapshot(z1, z2, z3, include_eos=sess.succeeded):
            raise AssertionError(
                f"Mirrored snapshot mismatch after Zone-3 command {cmd!r} (reply={rep_str!r})"
            )

    if not sess.succeeded:
        raise AssertionError(f"Trace did not succeed (terminated={sess.terminated}, focus={sess.focus})")

    if trace_format == "flat_cot":
        toks_fc: list[int] = [TOK_BOS]
        wts_fc: list[float] = [0.0]
        # Exact initial snapshot matching collect_batched_rollouts(flat_cot=True):
        # <BOS> [Z1 setup] <Z2> <Z3> (all weight 0.0)
        for e in z1:
            et = _entry_tokens(e)
            toks_fc.extend(et)
            wts_fc.extend([0.0] * len(et))
        toks_fc.extend([TOK_Z2, TOK_Z3])
        wts_fc.extend([0.0, 0.0])

        for eid, kind, c_toks, r_toks, is_diag, is_rec_back in chrono_post_goal:
            if kind == "back":
                cmd_w = 1.0 if is_rec_back else 0.0
            elif kind == "learn":
                cmd_w = 1.0
            elif is_diag:
                cmd_w = 1.0
            elif eid in rolled_back_eids:
                cmd_w = float(rolled_back_weight)
            elif r_toks and r_toks[0] == TOK_FAIL:
                cmd_w = float(rolled_back_weight)
            else:
                cmd_w = 1.0
            cmd_part = c_toks + [TOK_NEWLINE]
            rep_part = r_toks + [TOK_NEWLINE]
            toks_fc.extend(cmd_part)
            wts_fc.extend([cmd_w] * len(cmd_part))
            toks_fc.extend(rep_part)
            wts_fc.extend([0.0] * len(rep_part))

        toks_fc.append(TOK_EOS)
        wts_fc.append(1.0)
        assert len(toks_fc) == len(wts_fc)
        assert toks_fc[0] == TOK_BOS
        assert all(0 <= t < tracett_core.USED_VOCAB_SIZE for t in toks_fc)
        return [(toks_fc, wts_fc)]

    # Final segment ending with QED\nOK\n<EOS>
    raw_segments.append((list(z1), list(z2), list(z3), None, 0.0, True))

    # Pass 2: assign exact prefix-deduplicated loss weights across segments.
    seen_eids: set[int] = set()
    segments: list[tuple[list[int], list[float]]] = []

    for seg_z1, seg_z2, seg_z3, tail_cmd, tail_w, is_eos in raw_segments:
        toks: list[int] = [TOK_BOS]
        wts: list[float] = [0.0]

        # Zone 1: problem setup (all weight 0.0)
        for e in seg_z1:
            et = _entry_tokens(e)
            toks.extend(et)
            wts.extend([0.0] * len(et))

        # <Z2> + Zone 2 (root BANs and previously trained mid-branch LEARNs: all weight 0.0)
        toks.append(TOK_Z2)
        wts.append(0.0)
        total_bans = sum(1 for e in seg_z2 if e.kind == "ban") + sum(
            1 for e in seg_z3 if e.kind == "ban"
        )
        ban_seen = 0
        for e in seg_z2:
            et = _entry_tokens(e)
            ew = [0.0] * len(et)
            if e.kind == "ban":
                ban_idx = ban_seen
                ban_seen += 1
                if latest_k is not None and ban_idx + latest_k < total_bans:
                    et, ew = _strip_wit_tokens_and_weights(et, ew)
            toks.extend(et)
            wts.extend(ew)

        # <Z3> + Zone 3
        toks.append(TOK_Z3)
        wts.append(0.0)
        for e in seg_z3:
            if e.kind == "ban":
                et = _entry_tokens(e)
                ew = [0.0] * len(et)
                ban_idx = ban_seen
                ban_seen += 1
                if latest_k is not None and ban_idx + latest_k < total_bans:
                    et, ew = _strip_wit_tokens_and_weights(et, ew)
                toks.extend(et)
                wts.extend(ew)
                continue

            if e.eid in seen_eids:
                cmd_w = 0.0
            else:
                seen_eids.add(e.eid)
                if e.is_diagnostic:
                    cmd_w = 1.0
                elif e.eid in rolled_back_eids:
                    cmd_w = float(rolled_back_weight)
                elif e.rep_toks and e.rep_toks[0] == TOK_FAIL:
                    cmd_w = float(rolled_back_weight)
                else:
                    cmd_w = 1.0

            cmd_part = e.cmd_toks + [TOK_NEWLINE]
            rep_part = e.rep_toks + [TOK_NEWLINE]
            toks.extend(cmd_part)
            wts.extend([cmd_w] * len(cmd_part))
            toks.extend(rep_part)
            wts.extend([0.0] * len(rep_part))

        if tail_cmd is not None:
            tail_part = tail_cmd + [TOK_NEWLINE]
            toks.extend(tail_part)
            wts.extend([float(tail_w)] * len(tail_part))

        if is_eos:
            toks.append(TOK_EOS)
            wts.append(1.0)

        if trace_format == "three_zone_no_wit" or wit_policy == "none":
            toks, wts = _strip_wit_tokens_and_weights(toks, wts)

        assert len(toks) == len(wts)
        assert toks[0] == TOK_BOS
        assert all(0 <= t < tracett_core.USED_VOCAB_SIZE for t in toks)
        segments.append((toks, wts))

    return segments


# ---------------------------------------------------------------------------
# Disjoint Split Generator & Shard Writer
# ---------------------------------------------------------------------------

def _split_counts(total: int, n_buckets: int) -> list[int]:
    base, rem = divmod(total, n_buckets)
    return [base + (1 if i < rem else 0) for i in range(n_buckets)]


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


def _sample_unique_specs(
    n_train: int,
    n_val: int,
    n_eval: int,
    rng: random.Random,
    *,
    exclude_keys: set[tuple[str, str]] | None = None,
) -> tuple[list[ProblemSpec], list[ProblemSpec], list[ProblemSpec]]:
    """Sample strictly disjoint ProblemSpecs stratified evenly across all 4 families."""
    tr_counts = _split_counts(n_train, len(FAMILIES))
    va_counts = _split_counts(n_val, len(FAMILIES))
    ev_counts = _split_counts(n_eval, len(FAMILIES))

    global_seen: set[tuple[str, str]] = set(exclude_keys or ())
    train_specs: list[ProblemSpec] = []
    val_specs: list[ProblemSpec] = []
    eval_specs: list[ProblemSpec] = []

    for fam, n_tr, n_va, n_ev in zip(FAMILIES, tr_counts, va_counts, ev_counts):
        needed = n_tr + n_va + n_ev
        fam_specs: list[ProblemSpec] = []
        attempts = 0
        max_attempts = max(1000, needed * 50)
        while len(fam_specs) < needed:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Could only sample {len(fam_specs)}/{needed} unique problems for family {fam!r}"
                )
            spec = sample_problem(fam, rng)
            key = spec.problem_key
            if key in global_seen:
                continue
            global_seen.add(key)
            fam_specs.append(spec)

        rng.shuffle(fam_specs)
        train_specs.extend(fam_specs[:n_tr])
        val_specs.extend(fam_specs[n_tr : n_tr + n_va])
        eval_specs.extend(fam_specs[n_tr + n_va : needed])

    rng.shuffle(train_specs)
    rng.shuffle(val_specs)
    rng.shuffle(eval_specs)
    return train_specs, val_specs, eval_specs


def _write_sft_shard(
    out_path: Path,
    split_name: str,
    specs: Sequence[ProblemSpec],
    rng: random.Random,
    *,
    seed: int,
    mistake_prob: float,
    rolled_back_weight: float,
    smt_mistake_prob: float = 0.50,
    use_fold_eval: bool = True,
    trace_format: str = "three_zone",
    wit_eval_prob: float = 0.0,
    chained_eval_prob: float = 0.0,
) -> dict:
    all_tokens: list[int] = []
    all_weights: list[float] = []
    offsets: list[int] = [0]
    family_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    num_mistake_traces = 0

    for spec in specs:
        with_mistake = rng.random() < mistake_prob
        cmds = build_trace(
            spec,
            rng,
            with_mistake=with_mistake,
            smt_mistake_prob=smt_mistake_prob,
            use_fold_eval=use_fold_eval,
            wit_eval_prob=wit_eval_prob,
            chained_eval_prob=chained_eval_prob,
        )
        segs = extract_sft_segments(
            cmds,
            rolled_back_weight=rolled_back_weight,
            trace_format=trace_format,
        )
        if any(c.startswith("BACK ") for c in cmds):
            num_mistake_traces += 1
        family_counts[spec.family] += 1
        for seg_toks, seg_wts in segs:
            all_tokens.extend(seg_toks)
            all_weights.extend(seg_wts)
            offsets.append(len(all_tokens))

    tok_t = torch.tensor(all_tokens, dtype=torch.uint8)
    wt_t = torch.tensor(all_weights, dtype=torch.float32)
    off_t = torch.tensor(offsets, dtype=torch.int64)
    meta = {
        "split": split_name,
        "trace_format": trace_format,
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


def generate_dataset(
    out_dir: str | Path,
    n_train: int,
    n_val: int,
    n_eval: int,
    seed: int = 42,
    mistake_prob: float = 0.55,
    rolled_back_weight: float = 0.0,
    smt_mistake_prob: float = 0.50,
    use_fold_eval: bool = True,
    exclude_eval_paths: Sequence[str | Path] | None = None,
    n_ood_eval: int = 0,
    trace_format: str = "three_zone",
    wit_eval_prob: float = 0.0,
    chained_eval_prob: float = 0.0,
) -> dict:
    """Generate strictly disjoint `train.pt`, `val.pt`, and `eval_problems.jsonl`."""
    if trace_format not in TRACE_FORMATS:
        raise ValueError(f"Unknown trace_format: {trace_format!r}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    file_exclude_keys = _load_exclude_keys(exclude_eval_paths)
    exclude_keys = set(file_exclude_keys)
    # Wire through canonical zero-contamination firewall (Spec 9 + Souper 52 + frozen evals)
    from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys

    for fkey in load_all_eval_exclusion_keys(
        extra_jsonl_paths=exclude_eval_paths,
        include_default_jsonls=False,
    ):
        parts = fkey.split("\n")
        if len(parts) == 2:
            exclude_keys.add((parts[0], parts[1]))
    train_specs, val_specs, eval_specs = _sample_unique_specs(
        n_train, n_val, n_eval, rng, exclude_keys=exclude_keys
    )

    # Assert strict disjointness across all splits and any frozen external eval sets
    tr_keys = {s.problem_key for s in train_specs}
    va_keys = {s.problem_key for s in val_specs}
    ev_keys = {s.problem_key for s in eval_specs}
    assert tr_keys.isdisjoint(va_keys), "train/val overlap detected!"
    assert tr_keys.isdisjoint(ev_keys), "train/eval overlap detected!"
    assert va_keys.isdisjoint(ev_keys), "val/eval overlap detected!"
    assert tr_keys.isdisjoint(exclude_keys), "train/excluded-eval overlap detected!"
    assert va_keys.isdisjoint(exclude_keys), "val/excluded-eval overlap detected!"

    train_meta = _write_sft_shard(
        out_path / "train.pt",
        "train",
        train_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        smt_mistake_prob=smt_mistake_prob,
        use_fold_eval=use_fold_eval,
        trace_format=trace_format,
        wit_eval_prob=wit_eval_prob,
        chained_eval_prob=chained_eval_prob,
    )
    val_meta = _write_sft_shard(
        out_path / "val.pt",
        "val",
        val_specs,
        rng,
        seed=seed,
        mistake_prob=mistake_prob,
        rolled_back_weight=rolled_back_weight,
        smt_mistake_prob=smt_mistake_prob,
        use_fold_eval=use_fold_eval,
        trace_format=trace_format,
        wit_eval_prob=wit_eval_prob,
        chained_eval_prob=chained_eval_prob,
    )

    eval_path = out_path / "eval_problems.jsonl"
    eval_family_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    with eval_path.open("w", encoding="utf-8") as fh:
        for idx, spec in enumerate(eval_specs):
            gold_cmds = build_gold_solver_cmds(spec, rng)
            # Verify every eval problem's gold trace cleanly passes the kernel & logit mask
            extract_sft_segments(spec.setup_cmds + gold_cmds, rolled_back_weight=0.0)
            row = {
                "id": f"eval_{idx:04d}",
                "family": spec.family,
                "setup_cmds": spec.setup_cmds,
                "gold_cmds": gold_cmds,
            }
            fh.write(json.dumps(row) + "\n")
            eval_family_counts[spec.family] += 1

    result: dict = {
        "out_dir": str(out_path),
        "excluded_eval_count": len(file_exclude_keys),
        "firewall_excluded_count": len(exclude_keys),
        "train": train_meta,
        "val": val_meta,
        "eval": {
            "num_problems": len(eval_specs),
            "family_counts": eval_family_counts,
            "path": str(eval_path),
        },
    }
    if n_ood_eval > 0:
        all_used = exclude_keys | tr_keys | va_keys | ev_keys
        result["ood_eval"] = generate_ood_eval_problems(
            out_path / "ood_eval_problems.jsonl",
            n_ood_eval,
            seed=seed + 1000,
            exclude_keys=all_used,
        )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate TraceTT Track-A BV superoptimization SFT shards & held-out eval benchmark."
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for shards and JSONL.")
    parser.add_argument("--n-train", type=int, default=2000, help="Number of training problems.")
    parser.add_argument("--n-val", type=int, default=200, help="Number of validation problems.")
    parser.add_argument("--n-eval", type=int, default=200, help="Number of held-out eval problems.")
    parser.add_argument("--n-ood-eval", type=int, default=0, help="Number of OOD composed-circuit eval problems.")
    parser.add_argument(
        "--exclude-eval",
        action="append",
        default=[],
        help="Path(s) to frozen eval_problems.jsonl to exclude from train/val splits.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--mistake-prob",
        type=float,
        default=0.55,
        help="Fraction of train/val traces containing realistic O_FUZZ/O_SMT/BACK mistakes.",
    )
    parser.add_argument(
        "--smt-mistake-prob",
        type=float,
        default=0.50,
        help="Fraction of mistake branches using O_SMT FAIL E_CONF (vs O_FUZZ FAIL E_TEST).",
    )
    parser.add_argument(
        "--no-fold-eval",
        action="store_true",
        help="Disable deterministic EVAL constant-folding offloading before STEP @0.",
    )
    parser.add_argument(
        "--trace-format",
        type=str,
        default="three_zone",
        choices=list(TRACE_FORMATS),
        help="Trace serialization format: three_zone (default), three_zone_no_wit, or flat_cot.",
    )
    parser.add_argument(
        "--rolled-back-weight",
        type=float,
        default=0.0,
        help="Loss weight assigned to rolled-back STEP/TRY commands (default: 0.0).",
    )
    parser.add_argument(
        "--wit-eval-prob",
        type=float,
        default=0.0,
        help="Fraction of mistake traces emitting witness-driven `EVAL (L0 <wit>)` before BACK @0.",
    )
    parser.add_argument(
        "--chained-eval-prob",
        type=float,
        default=0.0,
        help="Fraction of constant-folding traces using 2-step chained / `EVAL (L0 0)` probes.",
    )
    args = parser.parse_args(argv)
    summary = generate_dataset(
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_eval=args.n_eval,
        seed=args.seed,
        mistake_prob=args.mistake_prob,
        rolled_back_weight=args.rolled_back_weight,
        smt_mistake_prob=args.smt_mistake_prob,
        use_fold_eval=not args.no_fold_eval,
        exclude_eval_paths=args.exclude_eval or None,
        n_ood_eval=args.n_ood_eval,
        trace_format=args.trace_format,
        wit_eval_prob=args.wit_eval_prob,
        chained_eval_prob=args.chained_eval_prob,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
