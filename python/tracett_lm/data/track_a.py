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
from concurrent.futures import ProcessPoolExecutor
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import torch
import tracett_core

from tracett_lm.session import make_session, replay_session
from tracett_lm.tokens import NEWLINE_ID, fmt_nat_tok as fmt_nat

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
    cut_slot_inner_mistakes: list[str] = field(default_factory=list)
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
        "id_var_zero_op",
        "id_var_involution",
        "id_const_cancel",
        "id_const_fold_cancel",
        "ite_neg_relu_fold",
        "ite_abs_fold",
        "ite_sign_mask_fold",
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

    elif kind == "id_var_zero_op":
        # Cost == 0 variable identities (`Lt (cost ^0) N1`) -> gold is `(c_var N0)`
        sub = rng.choice(["add0", "sub0", "bor0", "bxor0", "band_all", "mul1", "div1", "shl0", "lshr0", "ashr0"])
        if sub == "add0":
            spec = f"(add ^0 {fmt_bv(w, 0)})" if rng.random() < 0.5 else f"(add {fmt_bv(w, 0)} ^0)"
        elif sub == "sub0":
            spec = f"(sub ^0 {fmt_bv(w, 0)})"
        elif sub == "bor0":
            spec = f"(bor ^0 {fmt_bv(w, 0)})" if rng.random() < 0.5 else f"(bor {fmt_bv(w, 0)} ^0)"
        elif sub == "bxor0":
            spec = f"(bxor ^0 {fmt_bv(w, 0)})" if rng.random() < 0.5 else f"(bxor {fmt_bv(w, 0)} ^0)"
        elif sub == "band_all":
            spec = f"(band ^0 {fmt_bv(w, mask)})" if rng.random() < 0.5 else f"(band {fmt_bv(w, mask)} ^0)"
        elif sub == "mul1":
            spec = f"(mul ^0 {fmt_bv(w, 1)})" if rng.random() < 0.5 else f"(mul {fmt_bv(w, 1)} ^0)"
        elif sub == "div1":
            spec = f"(div ^0 {fmt_bv(w, 1)})"
        elif sub == "shl0":
            spec = f"(shl ^0 {fmt_bv(w, 0)})"
        elif sub == "lshr0":
            spec = f"(lshr ^0 {fmt_bv(w, 0)})"
        else:
            spec = f"(ashr ^0 {fmt_bv(w, 0)})"
        gold = "(c_var N0)"
        mistakes = [
            f"(c_op bnot (c_var N0))",
            f"(c_op add (c_var N0) {c_const_bv(w, 1)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, 1)})",
        ]
        bound = 1

    elif kind == "id_var_involution":
        # 2-step cancellations to `(c_var N0)` with `cost == 0` (`Lt (cost ^0) N1`)
        sub = rng.choice(["double_bnot", "double_neg", "add_sub_c", "sub_add_c", "bxor_c_c", "or_self", "and_self"])
        c = _rand_const(rng, w)
        if sub == "double_bnot":
            spec = "(bnot (bnot ^0))"
        elif sub == "double_neg":
            spec = f"(sub {fmt_bv(w, 0)} (sub {fmt_bv(w, 0)} ^0))"
        elif sub == "add_sub_c":
            spec = f"(sub (add ^0 {fmt_bv(w, c)}) {fmt_bv(w, c)})"
            fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c)} {fmt_bv(w, c)})"]
        elif sub == "sub_add_c":
            spec = f"(add (sub ^0 {fmt_bv(w, c)}) {fmt_bv(w, c)})"
            fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c)} {fmt_bv(w, c)})"]
        elif sub == "bxor_c_c":
            spec = f"(bxor (bxor ^0 {fmt_bv(w, c)}) {fmt_bv(w, c)})"
            fold_eval_cmds = [f"EVAL (bxor {fmt_bv(w, c)} {fmt_bv(w, c)})"]
        elif sub == "or_self":
            spec = "(bor ^0 ^0)"
        else:
            spec = "(band ^0 ^0)"
        gold = "(c_var N0)"
        mistakes = [
            f"(c_op bnot (c_var N0))",
            f"(c_op add (c_var N0) {c_const_bv(w, c)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, c)})",
        ]
        bound = 1

    elif kind == "id_const_cancel":
        # Cost == 0 constant cancellations (`Lt (cost ^0) N1`) -> gold is `(c_const (bv W ...))`
        sub = rng.choice(["xor_self", "sub_self", "and_zero", "mul_zero", "and_not_self", "or_all", "or_not_self"])
        if sub == "xor_self":
            spec = "(bxor ^0 ^0)"
            c_out = 0
        elif sub == "sub_self":
            spec = "(sub ^0 ^0)"
            c_out = 0
        elif sub == "and_zero":
            spec = f"(band ^0 {fmt_bv(w, 0)})" if rng.random() < 0.5 else f"(band {fmt_bv(w, 0)} ^0)"
            c_out = 0
        elif sub == "mul_zero":
            spec = f"(mul ^0 {fmt_bv(w, 0)})" if rng.random() < 0.5 else f"(mul {fmt_bv(w, 0)} ^0)"
            c_out = 0
        elif sub == "and_not_self":
            spec = "(band ^0 (bnot ^0))"
            c_out = 0
        elif sub == "or_all":
            spec = f"(bor ^0 {fmt_bv(w, mask)})" if rng.random() < 0.5 else f"(bor {fmt_bv(w, mask)} ^0)"
            c_out = mask
        else:
            spec = "(bor ^0 (bnot ^0))"
            c_out = mask
        gold = c_const_bv(w, c_out)
        mistakes = [
            f"(c_op bnot (c_var N0))",
            f"(c_op add (c_var N0) {c_const_bv(w, 1)})",
            c_const_bv(w, (c_out ^ 1) & mask),
        ]
        bound = 1

    elif kind == "id_const_fold_cancel":
        # Variable cancels leaving a folded non-zero constant -> gold is `(c_const (bv W folded))`, cost == 0!
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        sub = rng.choice(["sub_add_cancel", "xor_xor_cancel", "add_sub_cancel"])
        if sub == "sub_add_cancel":
            folded = (c1 - c2) & mask
            spec = f"(sub (add ^0 {fmt_bv(w, c1)}) (add ^0 {fmt_bv(w, c2)}))"
            fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        elif sub == "xor_xor_cancel":
            folded = c1 ^ c2
            spec = f"(bxor (bxor ^0 {fmt_bv(w, c1)}) (bxor ^0 {fmt_bv(w, c2)}))"
            fold_eval_cmds = [f"EVAL (bxor {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        else:
            folded = (c1 + c2) & mask
            spec = f"(add (sub {fmt_bv(w, c1)} ^0) (add ^0 {fmt_bv(w, c2)}))"
            fold_eval_cmds = [f"EVAL (add {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        gold = c_const_bv(w, folded)
        mistakes = [
            c_const_bv(w, _mutate_const(rng, w, folded)),
            f"(c_op add (c_var N0) {c_const_bv(w, folded)})",
            f"(c_op bxor (c_var N0) {c_const_bv(w, folded)})",
        ]
        bound = 1

    elif kind == "ite_neg_relu_fold":
        # `ite` + constant-fold composition (distinct from frozen `ood_relu_plus_fold`)
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        while ((c1 - c2) & mask) == 0:
            c2 = _rand_const(rng, w)
        folded = (c1 - c2) & mask
        spec = f"(sub (add (ite (sltb ^0 {fmt_bv(w, 0)}) ^0 {fmt_bv(w, 0)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op add (c_op band (c_var N0) (c_op ashr (c_var N0) {c_const_bv(w, w - 1)})) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (sub {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_op add (c_op band (c_var N0) (c_op lshr (c_var N0) {c_const_bv(w, w - 1)})) {c_const_bv(w, folded)})",
            f"(c_op add (c_op band (c_var N0) (c_op ashr (c_var N0) {c_const_bv(w, w - 1)})) {c_const_bv(w, (c1 + c2) & mask)})",
        ]
        bound = 4

    elif kind == "ite_abs_fold":
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        while ((c1 + c2) & mask) == 0:
            c2 = _rand_const(rng, w)
        folded = (c1 + c2) & mask
        spec = f"(add (add (ite (sltb ^0 {fmt_bv(w, 0)}) (sub {fmt_bv(w, 0)} ^0) ^0) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = (
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) "
            f"(c_op add (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {c_const_bv(w, folded)}))"
        )
        fold_eval_cmds = [f"EVAL (add {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_let (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}) (c_op add (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {c_const_bv(w, folded)}))",
            f"(c_let (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) (c_op add (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {c_const_bv(w, _mutate_const(rng, w, folded))}))",
        ]
        bound = 5

    elif kind == "ite_sign_mask_fold":
        c1 = _rand_const(rng, w)
        c2 = _rand_const(rng, w)
        while (c1 ^ c2) == 0:
            c2 = _rand_const(rng, w)
        folded = c1 ^ c2
        spec = f"(bxor (bxor (ite (sltb ^0 {fmt_bv(w, 0)}) {fmt_bv(w, mask)} {fmt_bv(w, 0)}) {fmt_bv(w, c1)}) {fmt_bv(w, c2)})"
        gold = f"(c_op bxor (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, folded)})"
        fold_eval_cmds = [f"EVAL (bxor {fmt_bv(w, c1)} {fmt_bv(w, c2)})"]
        mistakes = [
            f"(c_op bxor (c_op lshr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, folded)})",
            f"(c_op bxor (c_op ashr (c_var N0) {c_const_bv(w, w - 1)}) {c_const_bv(w, _mutate_const(rng, w, folded))})",
        ]
        bound = 3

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
        slot_inner_mistakes = [bswap_bad]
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
        slot_inner_mistakes = [bad_op1]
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
        slot_inner_mistakes = list(inner_mistakes)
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
        cut_slot_inner_mistakes=slot_inner_mistakes,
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
    try:
        sess = replay_session(
            setup_cmds,
            list(prefix_cmds) + list(test_cmds),
            check_setup=True,
            check_history=True,
        )
    except ValueError:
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
    try:
        sess = replay_session(
            setup_cmds,
            list(prefix_cmds) + list(test_cmds),
            check_setup=True,
            check_history=True,
        )
    except ValueError:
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
    sess = replay_session(setup_cmds, prior_cmds, check_setup=False)
    toks = list(tracett_core.py_tokenize(eval_cmd))
    for i, t in enumerate(toks):
        if not sess.logit_mask(toks[:i])[t]:
            return None
    if not sess.logit_mask(toks)[NEWLINE_ID]:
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

    pattern = rng.choice(["aborted_cut", "child_back_slot", "child_back_cut_hole", "root_back_multi_slot"])

    if pattern == "root_back_multi_slot" and spec.cut_slot_inner_mistakes:
        # Phase 7.3: Multi-slot root BACK @0 recovery!
        # When STEP @0 itself is buggy inside a 2-step STEP @0 / STEP @1 chain, the model must
        # roll back the root slot (`BACK @0`) instead of looping on `BACK @1`.
        cands = list(spec.cut_slot_inner_mistakes)
        rng.shuffle(cands)
        for m_inner in cands:
            test_cmds = [
                f"STEP @0 : {mid_code_ty} := {m_inner}",
                f"STEP @1 : {code_ty} := {spec.cut_outer_slot_good}",
                "TRY ?0 := (pair @1 (pair ?1 ?2))",
            ]
            if rng.random() < smt_mistake_prob and _smt_fails_on_candidate(
                setup, [], test_cmds, "CALL ?1 := O_SMT"
            ):
                cmds.extend(test_cmds)
                cmds.append("CALL ?1 := O_SMT")
                cmds.append("BACK @0")
                break
            if _fuzz_fails_on_candidate(setup, [], test_cmds, "CALL _ := O_FUZZ ?1"):
                cmds.extend(test_cmds)
                cmds.append("CALL _ := O_FUZZ ?1")
                cmds.append("BACK @0")
                break
        cmds.append(f"STEP @0 : {mid_code_ty} := {spec.cut_slot_inner_good}")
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


from tracett_lm.data.segmenter import (
    TRACE_FORMATS,
    extract_sft_segments,
    strip_wit_from_tokens,
    trace_to_segments,
    write_shard,
)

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


def _build_track_a_chunk(
    args: tuple[
        list[ProblemSpec],
        int,
        float,
        float,
        float,
        bool,
        str,
        str,
        float,
        float,
    ]
) -> tuple[bytes, list[float], list[int], dict[str, int], int]:
    """Worker helper for parallel Track-A shard verification & serialization."""
    (
        chunk_specs,
        chunk_seed,
        mistake_prob,
        rolled_back_weight,
        smt_mistake_prob,
        use_fold_eval,
        trace_format,
        wit_policy,
        wit_eval_prob,
        chained_eval_prob,
    ) = args
    rng = random.Random(chunk_seed)
    toks = bytearray()
    wts: list[float] = []
    seg_lens: list[int] = []
    fam_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    n_mist = 0
    for spec in chunk_specs:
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
        try:
            segs = extract_sft_segments(
                cmds,
                rolled_back_weight=rolled_back_weight,
                trace_format=trace_format,
                wit_policy=wit_policy,
            )
        except (AssertionError, ValueError):
            # Rare transient Z3 timeout under multi-core load: retry clean trace once, else skip
            cmds = build_trace(
                spec,
                rng,
                with_mistake=False,
                smt_mistake_prob=smt_mistake_prob,
                use_fold_eval=use_fold_eval,
                wit_eval_prob=wit_eval_prob,
                chained_eval_prob=chained_eval_prob,
            )
            try:
                segs = extract_sft_segments(
                    cmds,
                    rolled_back_weight=rolled_back_weight,
                    trace_format=trace_format,
                    wit_policy=wit_policy,
                )
            except (AssertionError, ValueError):
                continue
        if any(c.startswith("BACK ") for c in cmds):
            n_mist += 1
        fam_counts[spec.family] += 1
        for seg_toks, seg_wts in segs:
            toks.extend(seg_toks)
            wts.extend(seg_wts)
            seg_lens.append(len(seg_toks))
    return bytes(toks), wts, seg_lens, fam_counts, n_mist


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
    wit_policy: str = "all",
    wit_eval_prob: float = 0.0,
    chained_eval_prob: float = 0.0,
    workers: int = 1,
) -> dict:
    family_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    num_mistake_traces = 0

    if workers > 1 and len(specs) >= workers * 4:
        # Split into 4*workers chunks for smooth progress & balanced Z3 load
        n_chunks = min(len(specs), max(workers * 4, 16))
        chunk_sz = (len(specs) + n_chunks - 1) // n_chunks
        jobs = []
        for ci in range(0, len(specs), chunk_sz):
            sub_specs = list(specs[ci : ci + chunk_sz])
            jobs.append((
                sub_specs,
                rng.randrange(1 << 30),
                mistake_prob,
                rolled_back_weight,
                smt_mistake_prob,
                use_fold_eval,
                trace_format,
                wit_policy,
                wit_eval_prob,
                chained_eval_prob,
            ))
        tok_buf = bytearray()
        wt_chunks: list[torch.Tensor] = []
        offsets: list[int] = [0]
        cur = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done_i, (b_toks, c_wts, c_lens, c_fams, c_mist) in enumerate(
                pool.map(_build_track_a_chunk, jobs), 1
            ):
                tok_buf.extend(b_toks)
                wt_chunks.append(torch.tensor(c_wts, dtype=torch.float32))
                for sl in c_lens:
                    cur += sl
                    offsets.append(cur)
                for k, v in c_fams.items():
                    family_counts[k] += v
                num_mistake_traces += c_mist
                if done_i % 4 == 0 or done_i == len(jobs):
                    print(
                        f"    [track_a {split_name}] chunk {done_i}/{len(jobs)} | {cur:,} tokens",
                        flush=True,
                    )
        tok_t = torch.frombuffer(tok_buf, dtype=torch.uint8).clone()
        wt_t = torch.cat(wt_chunks, dim=0) if wt_chunks else torch.empty(0, dtype=torch.float32)
        off_t = torch.tensor(offsets, dtype=torch.int64)
        n_toks = len(tok_buf)
    else:
        all_tokens: list[int] = []
        all_weights: list[float] = []
        offsets = [0]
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
                wit_policy=wit_policy,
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
        n_toks = len(all_tokens)

    meta = {
        "split": split_name,
        "trace_format": trace_format,
        "wit_policy": wit_policy,
        "num_problems": len(specs),
        "num_segments": len(offsets) - 1,
        "num_mistake_traces": num_mistake_traces,
        "num_tokens": n_toks,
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
    wit_policy: str = "all",
    wit_eval_prob: float = 0.0,
    chained_eval_prob: float = 0.0,
    workers: int = 1,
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
        wit_policy=wit_policy,
        wit_eval_prob=wit_eval_prob,
        chained_eval_prob=chained_eval_prob,
        workers=workers,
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
        wit_policy=wit_policy,
        wit_eval_prob=wit_eval_prob,
        chained_eval_prob=chained_eval_prob,
        workers=workers,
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
        "--wit-policy",
        type=str,
        default="all",
        help="WIT retention policy during serialization (`all`, `latest_1`, `none`).",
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
        wit_policy=args.wit_policy,
        wit_eval_prob=args.wit_eval_prob,
        chained_eval_prob=args.chained_eval_prob,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
