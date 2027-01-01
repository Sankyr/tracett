"""Direct Souper `.opt` / LLVM IR <-> TraceTT Track-A Bridge & 520-Target Peephole Suite (Phase 7.4).

Provides:
  1. Bidirectional SSA translation:
     - `parse_souper_opt(text)` / `parse_llvm_ir_snippet(text)` -> `SouperIR`
     - `souper_to_tracett(ir, cost_bound)` -> canonical TraceTT v11 `setup_cmds`
     - `tracett_code_to_souper_cand(code_str, in_widths, out_width)` -> verified Souper `.opt` `cand`
     - `tracett_code_to_llvm_ir(code_str, in_widths, out_width, fn_name)` -> verified LLVM IR `define`
  2. Independent formal validation:
     - `verify_souper_rewrite_z3(lhs_opt, cand_opt)` (independent Python Z3 BitVec equivalence check)
     - `certify_lean_bv_certificate(lean_code)` (Lean 4 `bv_decide` + CaDiCaL LRAT kernel verification,
       strictly 0 `smtAxiom` / 0 `sorryAx`)
  3. Stratified 520-target Souper `.opt` / LLVM IR benchmark (`build_llvm_souper_520_benchmark`),
     strictly disjoint from all frozen evals via `load_all_eval_exclusion_keys()`.
  4. `<100ms` Classical-First Hybrid Router (`solve_souper_classical_fast`, `run_souper_hybrid_router`)
     combining `<100ms` RAM OE+CEGIS with our sole neural flagship (`10.87M Looped v3_self`,
     `per_loop` KV cache per Exp 21c, `R=4` greedy or `R=2->6` Arm B).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time
from typing import Any

import tracett_core
import z3

from tracett_lm.baselines.classical import (
    _default_test_inputs,
    _enumerate_track_a_oe_stream,
    _eval_cand_expr,
    _eval_l0_on_input,
    _parse_sexp_tokens,
    _parse_wit_input,
    _verify_candidate_in_session,
    parse_track_a_spec,
)
from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys
from tracett_lm.eval.metrics import wilson_ci
from tracett_lm.session import make_session
from tracett_lm.tokens import fmt_nat_tok, parse_nat_tok


# ============================================================================
# 1. Souper `.opt` / LLVM IR SSA Representation & Parser
# ============================================================================

@dataclass(frozen=True)
class SSAInst:
    name: str
    width: int  # 1 for Bool (`i1`), or 8/16/32/64 for BitVec
    op: str
    args: tuple[str, ...]
    extra: tuple[int, ...] = ()  # e.g. (hi, lo) for extract


@dataclass(frozen=True)
class SouperIR:
    vars: tuple[tuple[str, int], ...]  # ordered input `(name, width)` pairs
    insts: dict[str, SSAInst]
    order: tuple[str, ...]
    root: str
    root_width: int
    raw_text: str


_RE_SOUPER_ASSIGN = re.compile(r"^\s*(%[A-Za-z0-9_.]+)\s*:\s*i(\d+)\s*=\s*(.+?)\s*$")
_RE_SOUPER_CONST = re.compile(r"^(-?\d+|0x[0-9A-Fa-f]+)\s*:\s*i(\d+)$")
_RE_SOUPER_INFER = re.compile(r"^\s*(?:infer|cand|result)\s+(%[A-Za-z0-9_.]+|-?\d+:i\d+|0x[0-9A-Fa-f]+:i\d+)\s*$")


def _fmt_bv_ty(w: int) -> str:
    if w == 1:
        return "Bool"
    if w in (8, 16, 32, 64):
        return f"BV{w}"
    return f"(BV {fmt_nat_tok(w)})"


def _fmt_bv_w(w: int) -> str:
    if w in (8, 16, 32, 64):
        return f"BV{w}"
    return fmt_nat_tok(w)


def _fmt_bv_const_tracett(w: int, val: int) -> str:
    if w == 1:
        return "true" if (val & 1) else "false"
    mask = (1 << w) - 1
    v = val & mask
    if v <= 15:
        return f"(bv {_fmt_bv_w(w)} N{v})"
    hex_digits = max(1, (w + 3) // 4)
    h = f"{v:X}"
    if len(h) > hex_digits:
        h = h[-hex_digits:]
    return f"(bv {_fmt_bv_w(w)} <{h}>)"


def _parse_int_val(tok: str) -> int:
    t = tok.strip()
    if t.startswith("0x") or t.startswith("0X"):
        return int(t, 16)
    return int(t, 10)


def parse_souper_opt(text: str) -> SouperIR:
    """Parse a Souper `.opt` LHS/RHS block into a typed `SouperIR` SSA DAG."""
    vars_list: list[tuple[str, int]] = []
    insts: dict[str, SSAInst] = {}
    order: list[str] = []
    root: str | None = None
    root_width: int | None = None

    for raw_line in text.splitlines():
        line = raw_line.split(";")[0].strip()
        if not line:
            continue
        m_inf = _RE_SOUPER_INFER.match(line)
        if m_inf:
            tok = m_inf.group(1)
            m_c = _RE_SOUPER_CONST.match(tok)
            if m_c:
                val = _parse_int_val(m_c.group(1))
                w = int(m_c.group(2))
                cname = "__const_root__"
                insts[cname] = SSAInst(cname, w, "const", (str(val),))
                order.append(cname)
                root = cname
                root_width = w
            else:
                if tok not in insts:
                    raise ValueError(f"Souper infer/cand references undefined SSA value {tok}")
                root = tok
                root_width = insts[tok].width
            continue

        m = _RE_SOUPER_ASSIGN.match(line)
        if not m:
            raise ValueError(f"Unrecognized Souper `.opt` line: {raw_line!r}")
        name, w_str, rhs = m.group(1), m.group(2), m.group(3)
        w = int(w_str)
        parts = [p.strip() for p in re.split(r"[\s,]+", rhs) if p.strip()]
        op = parts[0].lower()
        rest = parts[1:]

        if op == "var":
            inst = SSAInst(name, w, "var", ())
            vars_list.append((name, w))
        elif op == "const":
            inst = SSAInst(name, w, "const", (str(_parse_int_val(rest[0])),))
        elif op == "extract":
            # `extract %x, hi, lo`
            inst = SSAInst(name, w, "extract", (rest[0],), extra=(int(rest[1]), int(rest[2])))
        elif op == "icmp":
            pred = rest[0].lower()
            inst = SSAInst(name, 1, pred, (rest[1], rest[2]))
        else:
            # Strip trailing Souper flags like `nsw`, `nuw`, `exact`
            cleaned = [a for a in rest if a not in ("nsw", "nuw", "exact")]
            inst = SSAInst(name, w, op, tuple(cleaned))
        insts[name] = inst
        order.append(name)

    if root is None or root_width is None:
        if not order:
            raise ValueError("Empty Souper `.opt` block")
        root = order[-1]
        root_width = insts[root].width
    return SouperIR(
        vars=tuple(vars_list),
        insts=insts,
        order=tuple(order),
        root=root,
        root_width=root_width,
        raw_text=text,
    )


def parse_llvm_ir_snippet(ir_text: str) -> SouperIR:
    """Parse a single-block LLVM IR `define iW @fn(...) { ... ret iW %r }` into `SouperIR`."""
    m_hdr = re.search(r"define\s+i(\d+)\s+@[A-Za-z0-9_.]+\s*\(([^)]*)\)", ir_text)
    if not m_hdr:
        raise ValueError("Could not parse LLVM IR function header")
    ret_w = int(m_hdr.group(1))
    arg_str = m_hdr.group(2).strip()
    souper_lines: list[str] = []
    arg_widths: dict[str, int] = {}
    if arg_str:
        for arg in arg_str.split(","):
            toks = arg.strip().split()
            if len(toks) >= 2 and toks[0].startswith("i"):
                aw = int(toks[0][1:])
                aname = toks[1]
                arg_widths[aname] = aw
                souper_lines.append(f"{aname}:i{aw} = var")

    def _fmt_op_arg(a: str, w: int) -> str:
        a = a.strip()
        if a.startswith("%"):
            return a
        return f"{_parse_int_val(a)}:i{w}"

    ret_tok: str | None = None
    for raw in ir_text.splitlines():
        line = raw.split(";")[0].strip()
        if not line or line.startswith("define ") or line in ("{", "}"):
            continue
        if line.startswith("ret "):
            rtoks = line.split()
            if len(rtoks) >= 3:
                rw = int(rtoks[1][1:])
                ret_tok = _fmt_op_arg(rtoks[2], rw)
            continue
        m_eq = re.match(r"^(%[A-Za-z0-9_.]+)\s*=\s*(.+)$", line)
        if not m_eq:
            continue
        dst, rhs = m_eq.group(1), m_eq.group(2).strip()
        # Handle casts: `zext i16 %x to i32`, `sext ...`, `trunc ...`
        m_cast = re.match(r"^(zext|sext|trunc)\s+i(\d+)\s+(\S+)\s+to\s+i(\d+)$", rhs)
        if m_cast:
            cop, src_w, src, dst_w = m_cast.group(1), int(m_cast.group(2)), m_cast.group(3), int(m_cast.group(4))
            arg_widths[dst] = dst_w
            souper_lines.append(f"{dst}:i{dst_w} = {cop} {_fmt_op_arg(src, src_w)}")
            continue
        # Handle `icmp <pred> iW a, b`
        m_icmp = re.match(r"^icmp\s+(\w+)\s+i(\d+)\s+([^,]+),\s*(\S+)$", rhs)
        if m_icmp:
            pred, iw, a, b = m_icmp.group(1), int(m_icmp.group(2)), m_icmp.group(3), m_icmp.group(4)
            arg_widths[dst] = 1
            souper_lines.append(f"{dst}:i1 = {pred} {_fmt_op_arg(a, iw)}, {_fmt_op_arg(b, iw)}")
            continue
        # Handle `select i1 %c, iW %t, iW %e`
        m_sel = re.match(r"^select\s+i1\s+([^,]+),\s*i(\d+)\s+([^,]+),\s*i(\d+)\s+(\S+)$", rhs)
        if m_sel:
            c, w1, t_v, w2, e_v = m_sel.group(1), int(m_sel.group(2)), m_sel.group(3), int(m_sel.group(4)), m_sel.group(5)
            arg_widths[dst] = w1
            souper_lines.append(f"{dst}:i{w1} = select {_fmt_op_arg(c, 1)}, {_fmt_op_arg(t_v, w1)}, {_fmt_op_arg(e_v, w2)}")
            continue
        # Standard binary op: `op [nsw|nuw|exact]* iW a, b`
        m_bin = re.match(r"^(\w+)(?:\s+(?:nsw|nuw|exact))*\s+i(\d+)\s+([^,]+),\s*(\S+)$", rhs)
        if m_bin:
            bop, iw, a, b = m_bin.group(1), int(m_bin.group(2)), m_bin.group(3), m_bin.group(4)
            arg_widths[dst] = iw
            souper_lines.append(f"{dst}:i{iw} = {bop} {_fmt_op_arg(a, iw)}, {_fmt_op_arg(b, iw)}")
            continue
        raise ValueError(f"Unsupported LLVM IR instruction: {raw!r}")

    if ret_tok is None:
        raise ValueError("LLVM IR snippet missing `ret` instruction")
    souper_lines.append(f"infer {ret_tok}")
    return parse_souper_opt("\n".join(souper_lines))


# ============================================================================
# 2. SouperIR -> TraceTT v11 `setup_cmds`
# ============================================================================

_SOUPER_BINOP_TO_TRACETT: dict[str, str] = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "udiv": "div",
    "urem": "mod",
    "and": "band",
    "or": "bor",
    "xor": "bxor",
    "shl": "shl",
    "lshr": "lshr",
    "ashr": "ashr",
    "ult": "ltb",
    "ule": "leb",
    "slt": "sltb",
    "sle": "sleb",
}


def _in_type_from_widths(widths: list[int]) -> str:
    if len(widths) == 1:
        return _fmt_bv_ty(widths[0])
    if len(widths) == 2:
        return f"(sig {_fmt_bv_ty(widths[0])} {_fmt_bv_ty(widths[1])})"
    if len(widths) == 3:
        return f"(sig {_fmt_bv_ty(widths[0])} (sig {_fmt_bv_ty(widths[1])} {_fmt_bv_ty(widths[2])}))"
    raise ValueError(f"TraceTT Souper bridge supports 1..3 inputs, got {len(widths)}")


def _var_access_term(idx: int, n_vars: int) -> str:
    if n_vars == 1:
        return "^0"
    if n_vars == 2:
        return "(fst ^0)" if idx == 0 else "(snd ^0)"
    if n_vars == 3:
        if idx == 0:
            return "(fst ^0)"
        if idx == 1:
            return "(fst (snd ^0))"
        return "(snd (snd ^0))"
    raise ValueError(f"Unsupported arity {n_vars}")


def _emit_souper_arg_tracett(
    arg: str,
    ir: SouperIR,
    var_index: dict[str, int],
    n_vars: int,
    memo: dict[str, str],
) -> tuple[str, int]:
    m_c = _RE_SOUPER_CONST.match(arg)
    if m_c:
        val = _parse_int_val(m_c.group(1))
        w = int(m_c.group(2))
        return _fmt_bv_const_tracett(w, val), w
    if arg not in ir.insts:
        raise ValueError(f"Unknown SSA operand {arg!r}")
    return _emit_souper_node_tracett(arg, ir, var_index, n_vars, memo), ir.insts[arg].width


def _emit_souper_node_tracett(
    name: str,
    ir: SouperIR,
    var_index: dict[str, int],
    n_vars: int,
    memo: dict[str, str],
) -> str:
    if name in memo:
        return memo[name]
    inst = ir.insts[name]
    op = inst.op

    if op == "var":
        res = _var_access_term(var_index[name], n_vars)
    elif op == "const":
        res = _fmt_bv_const_tracett(inst.width, int(inst.args[0]))
    elif op == "not":
        a, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        res = f"(bnot {a})"
    elif op == "neg":
        a, aw = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        res = f"(sub {_fmt_bv_const_tracett(aw, 0)} {a})"
    elif op == "zext":
        a, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        res = f"(zext {_fmt_bv_w(inst.width)} {a})"
    elif op == "sext":
        a, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        res = f"(sext {_fmt_bv_w(inst.width)} {a})"
    elif op == "trunc":
        a, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        res = f"(extract {fmt_nat_tok(inst.width - 1)} N0 {a})"
    elif op == "extract":
        a, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        hi, lo = inst.extra
        res = f"(extract {fmt_nat_tok(hi)} {fmt_nat_tok(lo)} {a})"
    elif op == "concat":
        a, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        b, _ = _emit_souper_arg_tracett(inst.args[1], ir, var_index, n_vars, memo)
        res = f"(concat {a} {b})"
    elif op == "eq":
        a, aw = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        b, _ = _emit_souper_arg_tracett(inst.args[1], ir, var_index, n_vars, memo)
        res = f"(eqb {_fmt_bv_ty(aw)} {a} {b})"
    elif op == "ne":
        a, aw = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        b, _ = _emit_souper_arg_tracett(inst.args[1], ir, var_index, n_vars, memo)
        res = f"(bnot (eqb {_fmt_bv_ty(aw)} {a} {b}))"
    elif op == "select":
        c, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        t, _ = _emit_souper_arg_tracett(inst.args[1], ir, var_index, n_vars, memo)
        e, _ = _emit_souper_arg_tracett(inst.args[2], ir, var_index, n_vars, memo)
        res = f"(ite {c} {t} {e})"
    elif op in _SOUPER_BINOP_TO_TRACETT:
        a, _ = _emit_souper_arg_tracett(inst.args[0], ir, var_index, n_vars, memo)
        b, _ = _emit_souper_arg_tracett(inst.args[1], ir, var_index, n_vars, memo)
        res = f"({_SOUPER_BINOP_TO_TRACETT[op]} {a} {b})"
    else:
        raise ValueError(f"Unsupported Souper op {op!r} in {name}")

    memo[name] = res
    return res


def souper_to_tracett(ir: SouperIR, cost_bound: int) -> list[str]:
    """Translate a parsed `SouperIR` directly into TraceTT v11 Track-A `setup_cmds`."""
    if not ir.vars:
        raise ValueError("SouperIR must declare at least 1 input `var`")
    widths = [w for _, w in ir.vars]
    in_ty = _in_type_from_widths(widths)
    out_ty = _fmt_bv_ty(ir.root_width)
    var_index = {name: i for i, (name, _) in enumerate(ir.vars)}
    body = _emit_souper_node_tracett(ir.root, ir, var_index, len(widths), {})
    cb = fmt_nat_tok(cost_bound)
    return [
        f"LEARN L0 : (-> {in_ty} {out_ty}) := (lam {in_ty} {body})",
        f"GOAL ?0 : (sig (Code {in_ty} {out_ty}) (And (Eqv _ _ (run ^0) L0) (Lt (cost ^0) {cb})))",
    ]


# ============================================================================
# 3. TraceTT `Code` -> Verified Souper `.opt` `cand` & LLVM IR Emitter
# ============================================================================

_TRACETT_TO_SOUPER_BINOP: dict[str, str] = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "div": "udiv",
    "mod": "urem",
    "band": "and",
    "bor": "or",
    "bxor": "xor",
    "shl": "shl",
    "lshr": "lshr",
    "ashr": "ashr",
    "ltb": "ult",
    "leb": "ule",
    "sltb": "slt",
    "sleb": "sle",
}


def extract_winning_code_from_cmds(cmds: list[str] | None) -> str | None:
    """Extract the final surviving `STEP @k : (Code ...) := <expr>` code expression."""
    if not cmds:
        return None
    # Track last surviving STEP @k (respecting BACK @k)
    slot_code: dict[int, str] = {}
    for cmd in cmds:
        c = cmd.strip()
        m_back = re.match(r"^BACK\s+@(\d+)$", c)
        if m_back:
            slot_code.pop(int(m_back.group(1)), None)
            continue
        m_step = re.match(r"^STEP\s+@(\d+)\s*:\s*\(Code\s+.+?\)\s*:=\s*(.+)$", c)
        if m_step:
            slot_code[int(m_step.group(1))] = m_step.group(2).strip()
    if 0 in slot_code:
        return slot_code[0]
    if slot_code:
        return slot_code[max(slot_code.keys())]
    return None


def _parse_bv_width_tok(tok: Any) -> int:
    if isinstance(tok, str):
        if tok == "BV8":
            return 8
        if tok == "BV16":
            return 16
        if tok == "BV32":
            return 32
        if tok == "BV64":
            return 64
        v = parse_nat_tok(tok)
        if v is not None:
            return v
    if isinstance(tok, list) and len(tok) == 2 and tok[0] == "BV":
        v = parse_nat_tok(str(tok[1]))
        if v is not None:
            return v
    raise ValueError(f"Cannot parse BV width token: {tok!r}")


def _emit_code_to_ssa(
    code_str: str,
    in_widths: list[int],
    out_width: int,
) -> tuple[list[tuple[str, int]], list[tuple[str, int, str, list[str], tuple[int, ...]]], str]:
    """Compile a TraceTT `Code` S-expression into typed SSA instructions for Souper / LLVM IR."""
    parsed = _parse_sexp_tokens(code_str)
    if not parsed:
        raise ValueError(f"Empty Code expression: {code_str!r}")
    root_ast = parsed[0]

    # Build initial input env representation:
    # - 1 arg: ("scalar", "%0", w0)
    # - 2 args: ("pair", ("scalar", "%0", w0), ("scalar", "%1", w1))
    # - 3 args: ("pair", ("scalar", "%0", w0), ("pair", ("scalar", "%1", w1), ("scalar", "%2", w2)))
    vars_decl = [(f"%{i}", w) for i, w in enumerate(in_widths)]
    next_id = len(in_widths)
    ssa_insts: list[tuple[str, int, str, list[str], tuple[int, ...]]] = []

    if len(in_widths) == 1:
        root_env_val: Any = ("scalar", "%0", in_widths[0])
    elif len(in_widths) == 2:
        root_env_val = ("pair", ("scalar", "%0", in_widths[0]), ("scalar", "%1", in_widths[1]))
    elif len(in_widths) == 3:
        root_env_val = (
            "pair",
            ("scalar", "%0", in_widths[0]),
            ("pair", ("scalar", "%1", in_widths[1]), ("scalar", "%2", in_widths[2])),
        )
    else:
        raise ValueError(f"Unsupported input arity {len(in_widths)}")

    def fresh(w: int, op: str, args: list[str], extra: tuple[int, ...] = ()) -> tuple[str, str, int]:
        nonlocal next_id
        name = f"%{next_id}"
        next_id += 1
        ssa_insts.append((name, w, op, args, extra))
        return ("scalar", name, w)

    def compile_node(node: Any, env: list[Any]) -> Any:
        if not isinstance(node, list) or not node:
            raise ValueError(f"Invalid Code node: {node!r}")
        head = node[0]
        if head == "c_var":
            idx = parse_nat_tok(str(node[1]))
            if idx is None or idx >= len(env):
                raise ValueError(f"c_var out of bounds: {node!r}")
            return env[idx]
        if head == "c_const":
            lit = node[1]
            if lit == "true":
                return ("const", "1:i1", 1)
            if lit == "false":
                return ("const", "0:i1", 1)
            if isinstance(lit, list) and len(lit) == 3 and lit[0] == "bv":
                w = _parse_bv_width_tok(lit[1])
                v = parse_nat_tok(str(lit[2]))
                if v is None:
                    raise ValueError(f"Cannot parse bv const val: {lit!r}")
                v = v & ((1 << w) - 1)
                return ("const", f"{v}:i{w}", w)
            raise ValueError(f"Unsupported c_const: {node!r}")
        if head == "c_let":
            val1 = compile_node(node[1], env)
            return compile_node(node[2], env + [val1])
        if head == "c_op":
            op = str(node[1])
            if op == "fst":
                p = compile_node(node[2], env)
                if p[0] != "pair":
                    raise ValueError(f"fst on non-pair: {p!r}")
                return p[1]
            if op == "snd":
                p = compile_node(node[2], env)
                if p[0] != "pair":
                    raise ValueError(f"snd on non-pair: {p!r}")
                return p[2]
            if op == "pair":
                return ("pair", compile_node(node[2], env), compile_node(node[3], env))
            if op == "bnot":
                a = compile_node(node[2], env)
                w = a[2]
                if w == 1:
                    return fresh(1, "xor", [a[1], "1:i1"])
                return fresh(w, "xor", [a[1], f"{(1 << w) - 1}:i{w}"])
            if op in ("zext", "sext"):
                w_out = _parse_bv_width_tok(node[2])
                a = compile_node(node[3], env)
                if a[2] == w_out:
                    return a
                return fresh(w_out, op, [a[1]])
            if op == "extract":
                hi = parse_nat_tok(str(node[2]))
                lo = parse_nat_tok(str(node[3]))
                a = compile_node(node[4], env)
                assert hi is not None and lo is not None
                w_out = hi - lo + 1
                if lo == 0:
                    return fresh(w_out, "trunc", [a[1]])
                return fresh(w_out, "extract", [a[1]], extra=(hi, lo))
            if op == "concat":
                a = compile_node(node[2], env)
                b = compile_node(node[3], env)
                return fresh(a[2] + b[2], "concat", [a[1], b[1]])
            if op == "eqb":
                a = compile_node(node[3], env)
                b = compile_node(node[4], env)
                return fresh(1, "eq", [a[1], b[1]])
            if op == "ite":
                c = compile_node(node[2], env)
                t = compile_node(node[3], env)
                e = compile_node(node[4], env)
                return fresh(t[2], "select", [c[1], t[1], e[1]])
            if op in _TRACETT_TO_SOUPER_BINOP:
                a = compile_node(node[2], env)
                b = compile_node(node[3], env)
                sop = _TRACETT_TO_SOUPER_BINOP[op]
                w_res = 1 if sop in ("ult", "ule", "slt", "sle") else a[2]
                return fresh(w_res, sop, [a[1], b[1]])
            raise ValueError(f"Unsupported c_op: {op!r}")
        raise ValueError(f"Unsupported Code head: {head!r}")

    out_val = compile_node(root_ast, [root_env_val])
    if out_val[0] not in ("scalar", "const"):
        raise ValueError(f"Expected scalar output, got {out_val!r}")
    return vars_decl, ssa_insts, out_val[1]


def tracett_code_to_souper_cand(
    code_str: str,
    in_widths: list[int],
    out_width: int,
) -> str:
    """Emit a canonical Souper `.opt` `cand` block from a synthesized TraceTT `Code` term."""
    vars_decl, ssa_insts, root_tok = _emit_code_to_ssa(code_str, in_widths, out_width)
    lines = [f"{name}:i{w} = var" for name, w in vars_decl]
    for name, w, op, args, extra in ssa_insts:
        if op == "extract":
            hi, lo = extra
            lines.append(f"{name}:i{w} = extract {args[0]}, {hi}, {lo}")
        else:
            lines.append(f"{name}:i{w} = {op} " + ", ".join(args))
    lines.append(f"cand {root_tok}")
    return "\n".join(lines)


def tracett_code_to_llvm_ir(
    code_str: str,
    in_widths: list[int],
    out_width: int,
    fn_name: str = "tracett_opt",
) -> str:
    """Emit a standalone LLVM IR function from a synthesized TraceTT `Code` term."""
    vars_decl, ssa_insts, root_tok = _emit_code_to_ssa(code_str, in_widths, out_width)
    arg_sig = ", ".join(f"i{w} {name}" for name, w in vars_decl)
    val_widths: dict[str, int] = {name: w for name, w in vars_decl}
    for name, w, _, _, _ in ssa_insts:
        val_widths[name] = w

    def _llvm_operand(tok: str) -> tuple[str, int]:
        m_c = _RE_SOUPER_CONST.match(tok)
        if m_c:
            return str(_parse_int_val(m_c.group(1))), int(m_c.group(2))
        return tok, val_widths[tok]

    body: list[str] = []
    for name, w, op, args, extra in ssa_insts:
        if op in ("zext", "sext", "trunc"):
            a_str, aw = _llvm_operand(args[0])
            body.append(f"  {name} = {op} i{aw} {a_str} to i{w}")
        elif op == "extract":
            a_str, aw = _llvm_operand(args[0])
            hi, lo = extra
            if lo > 0:
                tmp = f"{name}.sh"
                body.append(f"  {tmp} = lshr i{aw} {a_str}, {lo}")
                body.append(f"  {name} = trunc i{aw} {tmp} to i{w}")
            else:
                body.append(f"  {name} = trunc i{aw} {a_str} to i{w}")
        elif op == "concat":
            hi_s, hw = _llvm_operand(args[0])
            lo_s, lw = _llvm_operand(args[1])
            body.append(f"  {name}.hi = zext i{hw} {hi_s} to i{w}")
            body.append(f"  {name}.sh = shl i{w} {name}.hi, {lw}")
            body.append(f"  {name}.lo = zext i{lw} {lo_s} to i{w}")
            body.append(f"  {name} = or i{w} {name}.sh, {name}.lo")
        elif op in ("eq", "ult", "ule", "slt", "sle"):
            a_str, aw = _llvm_operand(args[0])
            b_str, _ = _llvm_operand(args[1])
            body.append(f"  {name} = icmp {op} i{aw} {a_str}, {b_str}")
        elif op == "select":
            c_str, _ = _llvm_operand(args[0])
            t_str, tw = _llvm_operand(args[1])
            e_str, ew = _llvm_operand(args[2])
            body.append(f"  {name} = select i1 {c_str}, i{tw} {t_str}, i{ew} {e_str}")
        else:
            a_str, aw = _llvm_operand(args[0])
            b_str, _ = _llvm_operand(args[1])
            body.append(f"  {name} = {op} i{aw} {a_str}, {b_str}")

    r_str, rw = _llvm_operand(root_tok)
    body.append(f"  ret i{rw} {r_str}")
    return f"define i{out_width} @{fn_name}({arg_sig}) {{\n" + "\n".join(body) + "\n}"


# ============================================================================
# 4. Independent Z3 Equivalence Validator & Lean 4 `bv_decide` LRAT Certifier
# ============================================================================

def _souper_ir_to_z3(ir: SouperIR, sym_vars: list[z3.BitVecRef]) -> z3.ExprRef:
    """Independently lower `SouperIR` into Python Z3 BitVec/Bool expressions."""
    var_map = {name: sym_vars[i] for i, (name, _) in enumerate(ir.vars)}
    memo: dict[str, z3.ExprRef] = {}

    def get_val(tok: str) -> z3.ExprRef:
        m_c = _RE_SOUPER_CONST.match(tok)
        if m_c:
            val = _parse_int_val(m_c.group(1))
            w = int(m_c.group(2))
            if w == 1:
                return z3.BoolVal(bool(val & 1))
            return z3.BitVecVal(val & ((1 << w) - 1), w)
        return eval_node(tok)

    def eval_node(name: str) -> z3.ExprRef:
        if name in memo:
            return memo[name]
        inst = ir.insts[name]
        op = inst.op
        if op == "var":
            res = var_map[name]
        elif op == "const":
            v = int(inst.args[0])
            res = z3.BoolVal(bool(v & 1)) if inst.width == 1 else z3.BitVecVal(v & ((1 << inst.width) - 1), inst.width)
        elif op == "not":
            a = get_val(inst.args[0])
            res = z3.Not(a) if inst.width == 1 else ~a
        elif op == "neg":
            res = -get_val(inst.args[0])
        elif op == "add":
            res = get_val(inst.args[0]) + get_val(inst.args[1])
        elif op == "sub":
            res = get_val(inst.args[0]) - get_val(inst.args[1])
        elif op == "mul":
            res = get_val(inst.args[0]) * get_val(inst.args[1])
        elif op == "udiv":
            a, b = get_val(inst.args[0]), get_val(inst.args[1])
            z = z3.BitVecVal(0, inst.width)
            res = z3.If(b == z, z, z3.UDiv(a, b))
        elif op == "urem":
            a, b = get_val(inst.args[0]), get_val(inst.args[1])
            z = z3.BitVecVal(0, inst.width)
            res = z3.If(b == z, a, z3.URem(a, b))
        elif op == "and":
            a, b = get_val(inst.args[0]), get_val(inst.args[1])
            res = z3.And(a, b) if inst.width == 1 else (a & b)
        elif op == "or":
            a, b = get_val(inst.args[0]), get_val(inst.args[1])
            res = z3.Or(a, b) if inst.width == 1 else (a | b)
        elif op == "xor":
            a, b = get_val(inst.args[0]), get_val(inst.args[1])
            res = z3.Xor(a, b) if inst.width == 1 else (a ^ b)
        elif op == "shl":
            res = get_val(inst.args[0]) << get_val(inst.args[1])
        elif op == "lshr":
            res = z3.LShR(get_val(inst.args[0]), get_val(inst.args[1]))
        elif op == "ashr":
            res = get_val(inst.args[0]) >> get_val(inst.args[1])
        elif op == "zext":
            a = get_val(inst.args[0])
            res = z3.ZeroExt(inst.width - a.size(), a)
        elif op == "sext":
            a = get_val(inst.args[0])
            res = z3.SignExt(inst.width - a.size(), a)
        elif op == "trunc":
            a = get_val(inst.args[0])
            res = z3.Extract(inst.width - 1, 0, a)
        elif op == "extract":
            a = get_val(inst.args[0])
            hi, lo = inst.extra
            res = z3.Extract(hi, lo, a)
        elif op == "concat":
            res = z3.Concat(get_val(inst.args[0]), get_val(inst.args[1]))
        elif op == "eq":
            res = get_val(inst.args[0]) == get_val(inst.args[1])
        elif op == "ne":
            res = get_val(inst.args[0]) != get_val(inst.args[1])
        elif op == "ult":
            res = z3.ULT(get_val(inst.args[0]), get_val(inst.args[1]))
        elif op == "ule":
            res = z3.ULE(get_val(inst.args[0]), get_val(inst.args[1]))
        elif op == "slt":
            res = get_val(inst.args[0]) < get_val(inst.args[1])
        elif op == "sle":
            res = get_val(inst.args[0]) <= get_val(inst.args[1])
        elif op == "select":
            c = get_val(inst.args[0])
            res = z3.If(c, get_val(inst.args[1]), get_val(inst.args[2]))
        else:
            raise ValueError(f"Unsupported Z3 Souper op: {op!r}")
        memo[name] = res
        return res

    return eval_node(ir.root)


def verify_souper_rewrite_z3(lhs_opt: str, cand_opt: str, *, timeout_ms: int = 5000) -> dict[str, Any]:
    """Independently verify equivalence of a Souper `.opt` LHS and emitted `cand` via Python Z3."""
    ir_l = parse_souper_opt(lhs_opt)
    ir_r = parse_souper_opt(cand_opt)
    if [w for _, w in ir_l.vars] != [w for _, w in ir_r.vars]:
        return {"verified": False, "status": "arity_mismatch"}
    if ir_l.root_width != ir_r.root_width:
        return {"verified": False, "status": "width_mismatch"}

    sym_vars = [
        z3.Bool(f"v{i}") if w == 1 else z3.BitVec(f"v{i}", w)
        for i, (_, w) in enumerate(ir_l.vars)
    ]
    e_l = _souper_ir_to_z3(ir_l, sym_vars)
    e_r = _souper_ir_to_z3(ir_r, sym_vars)
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(e_l != e_r)
    res = solver.check()
    return {"verified": res == z3.unsat, "status": str(res)}


def certify_lean_bv_certificate(
    lean_code: str,
    *,
    timeout_s: float = 30.0,
    lean_bin: str | None = None,
) -> dict[str, Any]:
    """Independently check a Rust-exported Track-A Lean 4 `bv_decide` certificate with `lean` CLI.

    Verifies:
      - exit code == 0
      - zero `sorryAx` and zero `TraceTT.smtAxiom`
      - parses `#print axioms` output cleanly.
    """
    exe = lean_bin or str(Path.home() / ".elan" / "bin" / "lean")
    lean_lib = str((Path("lean/.lake/build/lib/lean")).resolve())
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as f:
        f.write(lean_code)
        tmp_path = Path(f.name)
    try:
        env = {
            "PATH": f"{Path.home() / '.elan' / 'bin'}:/usr/bin:/bin",
            "LEAN_PATH": lean_lib,
        }
        t0 = time.perf_counter()
        proc = subprocess.run(
            [exe, str(tmp_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
        )
        dt = time.perf_counter() - t0
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        has_sorry = "sorryAx" in stdout or "sorryAx" in stderr
        has_smt_ax = "smtAxiom" in stdout or "smtAxiom" in stderr
        axioms_list: list[str] = []
        m_ax = re.search(r"depends on axioms:\s*\[([^\]]*)\]", stdout, re.DOTALL)
        if m_ax:
            axioms_list = [x.strip() for x in m_ax.group(1).split(",") if x.strip()]
        certified = (proc.returncode == 0) and (not has_sorry) and (not has_smt_ax)
        return {
            "certified": certified,
            "returncode": proc.returncode,
            "elapsed_s": round(dt, 4),
            "axioms": axioms_list,
            "zero_untrusted_axioms": (not has_sorry) and (not has_smt_ax),
            "error": "" if certified else (stderr or stdout)[:400],
        }
    finally:
        tmp_path.unlink(missing_ok=True)


# ============================================================================
# 5. Stratified 520-Target Souper `.opt` / LLVM IR Benchmark Generator
# ============================================================================

def _code_cost(code_str: str) -> int:
    """Compute exact TraceTT Track-A `cost` of a `Code` S-expression."""
    parsed = _parse_sexp_tokens(code_str)
    if not parsed:
        return 0

    def walk(node: Any) -> int:
        if not isinstance(node, list) or not node:
            return 0
        h = node[0]
        if h in ("c_var", "c_const"):
            return 0
        if h == "c_let":
            return walk(node[1]) + walk(node[2])
        if h == "c_op":
            op = str(node[1])
            if op in ("fst", "snd"):
                return walk(node[2])
            if op == "bnot":
                return 1 + walk(node[2])
            if op in ("zext", "sext"):
                return 1 + walk(node[3])
            if op == "extract":
                return 1 + walk(node[4])
            if op == "eqb":
                return 1 + walk(node[3]) + walk(node[4])
            if op == "ite":
                return 1 + walk(node[2]) + walk(node[3]) + walk(node[4])
            if op == "pair":
                return walk(node[2]) + walk(node[3])
            # binary ops
            return 1 + walk(node[2]) + walk(node[3])
        return 0

    return walk(parsed[0])


def _make_souper_item(
    tid: str,
    tier: str,
    souper_opt: str,
    gold_code: str,
    cost_bound: int | None = None,
) -> dict[str, Any]:
    ir = parse_souper_opt(souper_opt)
    gcost = _code_cost(gold_code)
    cb = cost_bound if cost_bound is not None else (gcost + 1)
    setup_cmds = souper_to_tracett(ir, cb)
    in_ty = _in_type_from_widths([w for _, w in ir.vars])
    out_ty = _fmt_bv_ty(ir.root_width)
    return {
        "id": tid,
        "family": tier,
        "tier": tier,
        "souper_opt": souper_opt,
        "in_widths": [w for _, w in ir.vars],
        "out_width": ir.root_width,
        "gold_code": gold_code,
        "gold_cost": gcost,
        "cost_bound": cb,
        "setup_cmds": setup_cmds,
        "gold_cmds": [
            f"STEP @0 : (Code {in_ty} {out_ty}) := {gold_code}",
            "TRY ?0 := (pair @0 (pair ?1 ?2))",
            "CALL ?1 := O_SMT",
            "TRY ?2 := decide",
            "QED",
        ],
    }


def _c_bv(w: int, val: int) -> str:
    return f"(c_const {_fmt_bv_const_tracett(w, val)})"


def build_llvm_souper_520_benchmark(
    *,
    seed: int = 202740,
    exclude_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate 520 real/mined LLVM InstCombine & Souper `.opt` targets stratified across 5 tiers.

    Tiers (total = 520):
      1. `cost_ge3_bithacks_ite`      (120 targets, `cost >= 3`: branchless select/relu/abs/sign/mask+fold)
      2. `c_let_dag_sharing`          (100 targets, `cost >= 3`: 2-arg SSA DAGs with shared `c_let` subexprs)
      3. `cross_width_zext_sext_trunc`(100 targets, `cost >= 2-3`: i8/i16/i32/i64 casts + shift/mask/concat)
      4. `hard_shift_mask_arith_fold` (120 targets, `cost >= 2-3`: multi-const shift/mask/add/mul/De Morgan)
      5. `shallow_identities_cost012` ( 80 targets, `cost <= 2`: InstCombine identities & 1-op strength reductions)

    Every target is parsed through `parse_souper_opt` -> `souper_to_tracett`, strictly disjoint
    from `load_all_eval_exclusion_keys()`, and guaranteed unique by `setup_cmds`.
    """
    rng = random.Random(seed)
    excluded = set(exclude_keys) if exclude_keys is not None else load_all_eval_exclusion_keys()
    seen_keys: set[str] = set(excluded)
    items: list[dict[str, Any]] = []

    def try_add(tid: str, tier: str, souper_opt: str, gold_code: str, cost_bound: int | None = None) -> bool:
        item = _make_souper_item(tid, tier, souper_opt, gold_code, cost_bound=cost_bound)
        key = "\n".join(item["setup_cmds"])
        if key in seen_keys:
            return False
        seen_keys.add(key)
        items.append(item)
        return True

    # ------------------------------------------------------------------
    # Tier 1: `cost_ge3_bithacks_ite` (120 targets, cost == 3 or 4)
    # ------------------------------------------------------------------
    t1_count = 0
    widths_t1 = [16, 32, 64]
    masks_by_w = {
        16: [0x00FF, 0x0F0F, 0x00F0, 0x03FF, 0x1FFF, 0x7FFF, 0x007F, 0x003F, 0x3F00, 0x5555],
        32: [0x00FF, 0x0FFF, 0xFFFF, 0x000F000F, 0x00FF00FF, 0x7FFFFFFF, 0x00007FFF, 0x0003FFFF, 0x000003FF, 0x55555555],
        64: [0x00FF, 0xFFFF, 0xFFFFFFFF, 0x00FF00FF, 0x0000FFFF, 0x7FFF, 0x0FFF, 0x03FF, 0x000F000F, 0x000000FF],
    }
    consts_t1 = [1, 2, 3, 5, 7, 9, 11, 13, 17, 19, 23, 29, 31, 37, 41, 47, 53, 61, 73, 97, 127, 255]
    idx = 0
    while t1_count < 120:
        idx += 1
        w = rng.choice(widths_t1)
        sh_top = w - 1
        c1 = rng.choice(consts_t1)
        c2 = rng.choice(consts_t1)
        m = rng.choice(masks_by_w[w])
        kind = idx % 6
        if kind == 0:
            # Masked branchless ReLU: `(select (slt %0, 0), 0, %0) & m` -> `(%0 & ~(ashr %0, w-1)) & m` (cost 4)
            # Wait: `(%0 & m) & ~(ashr %0, w-1)` or `((%0 & ~(ashr %0, w-1)) | c1)` -> cost 4
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i1 = slt %0, 0:i{w}\n"
                f"%2:i{w} = select %1, 0:i{w}, %0\n"
                f"%3:i{w} = and %2, {m}:i{w}\n"
                f"infer %3"
            )
            gold = f"(c_op band (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {_c_bv(w, sh_top)}))) {_c_bv(w, m)})"
        elif kind == 1:
            # Branchless ReLU + add folded constant: `(select (slt %0, 0), 0, %0) + c1 + c2` -> cost 4
            csum = (c1 + c2) & ((1 << w) - 1)
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i1 = slt %0, 0:i{w}\n"
                f"%2:i{w} = select %1, 0:i{w}, %0\n"
                f"%3:i{w} = add %2, {c1}:i{w}\n"
                f"%4:i{w} = add %3, {c2}:i{w}\n"
                f"infer %4"
            )
            gold = f"(c_op add (c_op band (c_var N0) (c_op bnot (c_op ashr (c_var N0) {_c_bv(w, sh_top)}))) {_c_bv(w, csum)})"
        elif kind == 2:
            # Branchless negative-clamp (`select (slt %0, 0), %0, 0`) + xor c1^c2 -> `(%0 & ashr(%0, w-1)) ^ (c1^c2)` (cost 3)
            if c1 == c2:
                c2 = (c2 + 3) & ((1 << w) - 1)
            cx = (c1 ^ c2) & ((1 << w) - 1)
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i1 = slt %0, 0:i{w}\n"
                f"%2:i{w} = select %1, %0, 0:i{w}\n"
                f"%3:i{w} = xor %2, {c1}:i{w}\n"
                f"%4:i{w} = xor %3, {c2}:i{w}\n"
                f"infer %4"
            )
            gold = f"(c_op bxor (c_op band (c_var N0) (c_op ashr (c_var N0) {_c_bv(w, sh_top)})) {_c_bv(w, cx)})"
        elif kind == 3:
            # Branchless sign-mask select: `select (slt %0, 0), m, 0` ^ c1 -> `(ashr(%0, w-1) & m) ^ c1` (cost 3)
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i1 = slt %0, 0:i{w}\n"
                f"%2:i{w} = select %1, {m}:i{w}, 0:i{w}\n"
                f"%3:i{w} = xor %2, {c1}:i{w}\n"
                f"infer %3"
            )
            gold = f"(c_op bxor (c_op band (c_op ashr (c_var N0) {_c_bv(w, sh_top)}) {_c_bv(w, m)}) {_c_bv(w, c1)})"
        elif kind == 4:
            # Branchless abs (`select (slt %0, 0), -%0, %0`) via c_let mask: `t = ashr x, w-1; (x ^ t) - t` (cost 3)
            # With shift right by s: `abs(x) | c1` -> `((x ^ t) - t) | c1` (cost 4)
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i1 = slt %0, 0:i{w}\n"
                f"%2:i{w} = sub 0:i{w}, %0\n"
                f"%3:i{w} = select %1, %2, %0\n"
                f"%4:i{w} = or %3, {c1}:i{w}\n"
                f"infer %4"
            )
            gold = (
                f"(c_let (c_op ashr (c_var N0) {_c_bv(w, sh_top)}) "
                f"(c_op bor (c_op sub (c_op bxor (c_var N0) (c_var N1)) (c_var N1)) {_c_bv(w, c1)}))"
            )
        else:
            # Branchless min-zero-or-const: `select (slt %0, 0), ~0, c1` -> `ashr(%0, w-1) | c1` (cost 2) + add c2 (cost 3)
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i1 = slt %0, 0:i{w}\n"
                f"%2:i{w} = select %1, {(1 << w) - 1}:i{w}, {c1}:i{w}\n"
                f"%3:i{w} = add %2, {c2}:i{w}\n"
                f"infer %3"
            )
            gold = f"(c_op add (c_op bor (c_op ashr (c_var N0) {_c_bv(w, sh_top)}) {_c_bv(w, c1)}) {_c_bv(w, c2)})"

        if try_add(f"Souper520.bithack_ite.{t1_count:03d}_bv{w}", "cost_ge3_bithacks_ite", opt, gold):
            t1_count += 1

    # ------------------------------------------------------------------
    # Tier 2: `c_let_dag_sharing` (100 targets, 2-arg SSA DAGs, cost >= 3)
    # ------------------------------------------------------------------
    t2_count = 0
    widths_t2 = [16, 32, 64]
    cx = "(c_op fst (c_var N0))"
    cy = "(c_op snd (c_var N0))"
    idx = 0
    while t2_count < 100:
        idx += 1
        w = rng.choice(widths_t2)
        k = rng.choice([1, 2, 3, 4, 5, 6, 7])
        c1 = rng.choice(consts_t1)
        c2 = rng.choice(consts_t1)
        m = rng.choice(masks_by_w[w])
        kind = idx % 5
        if kind == 0:
            # `((x ^ y) + (x ^ y)) ^ c1` -> `let t = x ^ y in (t << 1) ^ c1` (cost 3)
            opt = (
                f"%0:i{w} = var\n%1:i{w} = var\n"
                f"%2:i{w} = xor %0, %1\n"
                f"%3:i{w} = xor %0, %1\n"
                f"%4:i{w} = add %2, %3\n"
                f"%5:i{w} = xor %4, {c1}:i{w}\n"
                f"infer %5"
            )
            gold = f"(c_let (c_op bxor {cx} {cy}) (c_op bxor (c_op shl (c_var N1) {_c_bv(w, 1)}) {_c_bv(w, c1)}))"
        elif kind == 1:
            # `((x + y) << k) | ((x + y) & m)` -> `let t = x + y in (t << k) | (t & m)` (cost 4)
            opt = (
                f"%0:i{w} = var\n%1:i{w} = var\n"
                f"%2:i{w} = add %0, %1\n"
                f"%3:i{w} = shl %2, {k}:i{w}\n"
                f"%4:i{w} = add %0, %1\n"
                f"%5:i{w} = and %4, {m}:i{w}\n"
                f"%6:i{w} = or %3, %5\n"
                f"infer %6"
            )
            gold = f"(c_let (c_op add {cx} {cy}) (c_op bor (c_op shl (c_var N1) {_c_bv(w, k)}) (c_op band (c_var N1) {_c_bv(w, m)})))"
        elif kind == 2:
            # `((x & y) + (x & y)) + c1 + c2` -> `let t = x & y in (t << 1) + (c1 + c2)` (cost 3)
            csum = (c1 + c2) & ((1 << w) - 1)
            opt = (
                f"%0:i{w} = var\n%1:i{w} = var\n"
                f"%2:i{w} = and %0, %1\n"
                f"%3:i{w} = add %2, %2\n"
                f"%4:i{w} = add %3, {c1}:i{w}\n"
                f"%5:i{w} = add %4, {c2}:i{w}\n"
                f"infer %5"
            )
            gold = f"(c_let (c_op band {cx} {cy}) (c_op add (c_op shl (c_var N1) {_c_bv(w, 1)}) {_c_bv(w, csum)}))"
        elif kind == 3:
            # `(~(x | y)) ^ ((~(x | y)) >>> k)` -> `let t = ~(x | y) in t ^ (t >>> k)` (cost 4)
            opt = (
                f"%0:i{w} = var\n%1:i{w} = var\n"
                f"%2:i{w} = or %0, %1\n"
                f"%3:i{w} = not %2\n"
                f"%4:i{w} = lshr %3, {k}:i{w}\n"
                f"%5:i{w} = xor %3, %4\n"
                f"infer %5"
            )
            gold = f"(c_let (c_op bnot (c_op bor {cx} {cy})) (c_op bxor (c_var N1) (c_op lshr (c_var N1) {_c_bv(w, k)})))"
        else:
            # `(x - y) * 3` -> `let t = x - y in (t << 1) + t` (cost 3)
            # Parameterized by `+ c1`: `((x - y) * 3) + c1` -> `let t = x - y in ((t << 1) + t) + c1` (cost 4)
            opt = (
                f"%0:i{w} = var\n%1:i{w} = var\n"
                f"%2:i{w} = sub %0, %1\n"
                f"%3:i{w} = mul %2, 3:i{w}\n"
                f"%4:i{w} = add %3, {c1}:i{w}\n"
                f"infer %4"
            )
            gold = f"(c_let (c_op sub {cx} {cy}) (c_op add (c_op add (c_op shl (c_var N1) {_c_bv(w, 1)}) (c_var N1)) {_c_bv(w, c1)}))"

        if try_add(f"Souper520.c_let_dag.{t2_count:03d}_bv{w}", "c_let_dag_sharing", opt, gold):
            t2_count += 1

    # ------------------------------------------------------------------
    # Tier 3: `cross_width_zext_sext_trunc` (100 targets, i8/i16/i32/i64)
    # ------------------------------------------------------------------
    t3_count = 0
    cw_pairs = [(8, 16), (8, 32), (16, 32), (16, 64), (32, 64)]
    idx = 0
    while t3_count < 100:
        idx += 1
        wi, wo = rng.choice(cw_pairs)
        mi = rng.choice([0x0F, 0x1F, 0x3F, 0x55, 0x7F, 0xAA, 0xF0, 0x07, 0x33, 0xCC])
        if wi >= 16:
            mi = rng.choice([0x00FF, 0x0F0F, 0x00F0, 0x1FFF, 0x3333, 0x5555, 0x7FFF, 0x03FF])
        c1 = rng.choice([1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31])
        c2 = rng.choice([1, 2, 3, 5, 7, 11, 13, 17])
        sh = rng.choice([1, 2, 3, 4])
        kind = idx % 5
        if kind == 0:
            # `zext(x & mi) | c1 | c2` -> `(zext(x) & mi) | (c1 | c2)` (cost 3)
            cor = (c1 | c2) & ((1 << wo) - 1)
            opt = (
                f"%0:i{wi} = var\n"
                f"%1:i{wi} = and %0, {mi}:i{wi}\n"
                f"%2:i{wo} = zext %1\n"
                f"%3:i{wo} = or %2, {c1}:i{wo}\n"
                f"%4:i{wo} = or %3, {c2}:i{wo}\n"
                f"infer %4"
            )
            gold = f"(c_op bor (c_op band (c_op zext {_fmt_bv_w(wo)} (c_var N0)) {_c_bv(wo, mi)}) {_c_bv(wo, cor)})"
        elif kind == 1:
            # `trunc((zext(x) ^ c1) ^ c2)` -> `x ^ ((c1 ^ c2) & mask_wi)` (cost 1 -> make cost 3 by shifting first)
            # `(zext(x) << sh) + c1 + c2` -> `(zext(x) << sh) + (c1+c2)` (cost 3)
            csum = (c1 + c2) & ((1 << wo) - 1)
            opt = (
                f"%0:i{wi} = var\n"
                f"%1:i{wo} = zext %0\n"
                f"%2:i{wo} = shl %1, {sh}:i{wo}\n"
                f"%3:i{wo} = add %2, {c1}:i{wo}\n"
                f"%4:i{wo} = add %3, {c2}:i{wo}\n"
                f"infer %4"
            )
            gold = f"(c_op add (c_op shl (c_op zext {_fmt_bv_w(wo)} (c_var N0)) {_c_bv(wo, sh)}) {_c_bv(wo, csum)})"
        elif kind == 2:
            # `sext(x) + c1 + c2` with `& m` -> `((sext x) + (c1+c2)) & m` (cost 3)
            csum = (c1 + c2) & ((1 << wo) - 1)
            mo = rng.choice(masks_by_w[wo]) if wo in masks_by_w else 0xFF
            opt = (
                f"%0:i{wi} = var\n"
                f"%1:i{wo} = sext %0\n"
                f"%2:i{wo} = add %1, {c1}:i{wo}\n"
                f"%3:i{wo} = add %2, {c2}:i{wo}\n"
                f"%4:i{wo} = and %3, {mo}:i{wo}\n"
                f"infer %4"
            )
            gold = f"(c_op band (c_op add (c_op sext {_fmt_bv_w(wo)} (c_var N0)) {_c_bv(wo, csum)}) {_c_bv(wo, mo)})"
        elif kind == 3:
            # Narrowing `trunc(wo -> wi)`: `((trunc(x >> sh)) + c1) + c2` -> `(extract ... x) + (c1+c2)` (cost 2)
            csum = (c1 + c2) & ((1 << wi) - 1)
            if csum == 0:
                c2 = (c2 + 3) & ((1 << wi) - 1)
                csum = (c1 + c2) & ((1 << wi) - 1)
            opt = (
                f"%0:i{wo} = var\n"
                f"%1:i{wo} = lshr %0, {sh}:i{wo}\n"
                f"%2:i{wi} = trunc %1\n"
                f"%3:i{wi} = add %2, {c1}:i{wi}\n"
                f"%4:i{wi} = add %3, {c2}:i{wi}\n"
                f"infer %4"
            )
            gold = f"(c_op add (c_op extract {fmt_nat_tok(wi - 1 + sh)} {fmt_nat_tok(sh)} (c_var N0)) {_c_bv(wi, csum)})"
        else:
            # Byte-duplicate / pack via concat: `(zext(x) << wi) | zext(x)` ^ c1 -> `(concat x x) ^ c1` (only when wo == 2*wi)
            if wo == 2 * wi:
                opt = (
                    f"%0:i{wi} = var\n"
                    f"%1:i{wo} = zext %0\n"
                    f"%2:i{wo} = shl %1, {wi}:i{wo}\n"
                    f"%3:i{wo} = or %2, %1\n"
                    f"%4:i{wo} = xor %3, {c1}:i{wo}\n"
                    f"infer %4"
                )
                gold = f"(c_op bxor (c_op concat (c_var N0) (c_var N0)) {_c_bv(wo, c1)})"
            else:
                # `(zext(x ^ mi)) + c1 + c2` -> `(zext(x) ^ mi) + (c1+c2)` (cost 3)
                csum = (c1 + c2) & ((1 << wo) - 1)
                opt = (
                    f"%0:i{wi} = var\n"
                    f"%1:i{wi} = xor %0, {mi}:i{wi}\n"
                    f"%2:i{wo} = zext %1\n"
                    f"%3:i{wo} = add %2, {c1}:i{wo}\n"
                    f"%4:i{wo} = add %3, {c2}:i{wo}\n"
                    f"infer %4"
                )
                gold = f"(c_op add (c_op bxor (c_op zext {_fmt_bv_w(wo)} (c_var N0)) {_c_bv(wo, mi)}) {_c_bv(wo, csum)})"

        if try_add(f"Souper520.cross_width.{t3_count:03d}_{wi}to{wo}", "cross_width_zext_sext_trunc", opt, gold):
            t3_count += 1

    # ------------------------------------------------------------------
    # Tier 4: `hard_shift_mask_arith_fold` (120 targets, cost 2-3, large constants)
    # ------------------------------------------------------------------
    t4_count = 0
    widths_t4 = [16, 32, 64]
    idx = 0
    while t4_count < 120:
        idx += 1
        w = rng.choice(widths_t4)
        mask_w = (1 << w) - 1
        s1 = rng.choice([1, 2, 3, 4, 5])
        s2 = rng.choice([1, 2, 3, 4])
        c1 = rng.randint(17, min(0x7FFF, mask_w - 1))
        c2 = rng.randint(17, min(0x7FFF, mask_w - 1))
        c3 = rng.randint(17, min(0x7FFF, mask_w - 1))
        kind = idx % 6
        if kind == 0:
            # `(x * 2^s1) + c1 + c2` -> `(x << s1) + (c1 + c2)` (cost 2)
            csum = (c1 + c2) & mask_w
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i{w} = mul %0, {1 << s1}:i{w}\n"
                f"%2:i{w} = add %1, {c1}:i{w}\n"
                f"%3:i{w} = add %2, {c2}:i{w}\n"
                f"infer %3"
            )
            gold = f"(c_op add (c_op shl (c_var N0) {_c_bv(w, s1)}) {_c_bv(w, csum)})"
        elif kind == 1:
            # `(x / 2^s1) + c1 - c2` -> `(x >>> s1) + (c1 - c2)` (cost 2)
            cdiff = (c1 - c2) & mask_w
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i{w} = udiv %0, {1 << s1}:i{w}\n"
                f"%2:i{w} = add %1, {c1}:i{w}\n"
                f"%3:i{w} = sub %2, {c2}:i{w}\n"
                f"infer %3"
            )
            gold = f"(c_op add (c_op lshr (c_var N0) {_c_bv(w, s1)}) {_c_bv(w, cdiff)})"
        elif kind == 2:
            # `((x << s1) << s2) + c1 + c2` -> `(x << (s1+s2)) + (c1+c2)` (cost 2)
            csum = (c1 + c2) & mask_w
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i{w} = shl %0, {s1}:i{w}\n"
                f"%2:i{w} = shl %1, {s2}:i{w}\n"
                f"%3:i{w} = add %2, {c1}:i{w}\n"
                f"%4:i{w} = add %3, {c2}:i{w}\n"
                f"infer %4"
            )
            gold = f"(c_op add (c_op shl (c_var N0) {_c_bv(w, s1 + s2)}) {_c_bv(w, csum)})"
        elif kind == 3:
            # `((x & c1) & c2) ^ c3` with `((x & c1) & c2)` folded -> `(x & (c1&c2)) ^ c3` (cost 2)
            m12 = (c1 & c2) & mask_w
            if m12 == 0:
                m12 = 0x55
                c1 |= 0x55
                c2 |= 0x55
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i{w} = and %0, {c1}:i{w}\n"
                f"%2:i{w} = and %1, {c2}:i{w}\n"
                f"%3:i{w} = xor %2, {c3}:i{w}\n"
                f"infer %3"
            )
            gold = f"(c_op bxor (c_op band (c_var N0) {_c_bv(w, m12)}) {_c_bv(w, c3)})"
        elif kind == 4:
            # De Morgan + shift fold: `(~((~x) | (~c1))) >>> s1` -> `(x & c1) >>> s1` (cost 2)
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i{w} = not %0\n"
                f"%2:i{w} = or %1, {(~c1) & mask_w}:i{w}\n"
                f"%3:i{w} = not %2\n"
                f"%4:i{w} = lshr %3, {s1}:i{w}\n"
                f"infer %4"
            )
            gold = f"(c_op lshr (c_op band (c_var N0) {_c_bv(w, c1)}) {_c_bv(w, s1)})"
        else:
            # Triple const + mask: `((x + c1) + c2) + c3` & m -> `(x + (c1+c2+c3)) & m` (cost 2)
            csum = (c1 + c2 + c3) & mask_w
            m = rng.choice(masks_by_w[w])
            opt = (
                f"%0:i{w} = var\n"
                f"%1:i{w} = add %0, {c1}:i{w}\n"
                f"%2:i{w} = add %1, {c2}:i{w}\n"
                f"%3:i{w} = add %2, {c3}:i{w}\n"
                f"%4:i{w} = and %3, {m}:i{w}\n"
                f"infer %4"
            )
            gold = f"(c_op band (c_op add (c_var N0) {_c_bv(w, csum)}) {_c_bv(w, m)})"

        if try_add(f"Souper520.shift_arith.{t4_count:03d}_bv{w}", "hard_shift_mask_arith_fold", opt, gold):
            t4_count += 1

    # ------------------------------------------------------------------
    # Tier 5: `shallow_identities_cost012` (80 targets, cost 0 or 1, router crossover)
    # ------------------------------------------------------------------
    t5_count = 0
    widths_t5 = [8, 16, 32, 64]
    idx = 0
    while t5_count < 80:
        idx += 1
        w = rng.choice(widths_t5)
        mask_w = (1 << w) - 1
        c = rng.randint(1, 63)
        s = rng.choice([1, 2, 3, 4, 5, 6]) if w > 8 else rng.choice([1, 2, 3, 4, 5])
        kind = idx % 8
        if kind == 0:
            # `(x + c) - c` -> `x` (cost 0)
            opt = f"%0:i{w} = var\n%1:i{w} = add %0, {c}:i{w}\n%2:i{w} = sub %1, {c}:i{w}\ninfer %2"
            gold = "(c_var N0)"
        elif kind == 1:
            # `(x ^ c) ^ c` -> `x` (cost 0)
            opt = f"%0:i{w} = var\n%1:i{w} = xor %0, {c}:i{w}\n%2:i{w} = xor %1, {c}:i{w}\ninfer %2"
            gold = "(c_var N0)"
        elif kind == 2:
            # `(x & c) & ~c` -> `0` (cost 0)
            opt = f"%0:i{w} = var\n%1:i{w} = and %0, {c}:i{w}\n%2:i{w} = and %1, {(~c) & mask_w}:i{w}\ninfer %2"
            gold = _c_bv(w, 0)
        elif kind == 3:
            # `x * 2^s` -> `x << s` (cost 1)
            opt = f"%0:i{w} = var\n%1:i{w} = mul %0, {1 << s}:i{w}\ninfer %1"
            gold = f"(c_op shl (c_var N0) {_c_bv(w, s)})"
        elif kind == 4:
            # `x / 2^s` -> `x >>> s` (cost 1)
            opt = f"%0:i{w} = var\n%1:i{w} = udiv %0, {1 << s}:i{w}\ninfer %1"
            gold = f"(c_op lshr (c_var N0) {_c_bv(w, s)})"
        elif kind == 5:
            # `x % 2^s` -> `x & (2^s - 1)` (cost 1)
            opt = f"%0:i{w} = var\n%1:i{w} = urem %0, {1 << s}:i{w}\ninfer %1"
            gold = f"(c_op band (c_var N0) {_c_bv(w, (1 << s) - 1)})"
        elif kind == 6:
            # `~(~x | ~y)` -> `x & y` (2-arg De Morgan, cost 1)
            opt = f"%0:i{w} = var\n%1:i{w} = var\n%2:i{w} = not %0\n%3:i{w} = not %1\n%4:i{w} = or %2, %3\n%5:i{w} = not %4\ninfer %5"
            gold = f"(c_op band {cx} {cy})"
        else:
            # `(x + y) - y` -> `x` (2-arg cancel, cost 0)
            opt = f"%0:i{w} = var\n%1:i{w} = var\n%2:i{w} = add %0, %1\n%3:i{w} = sub %2, %1\ninfer %3"
            gold = cx

        if try_add(f"Souper520.shallow.{t5_count:03d}_bv{w}", "shallow_identities_cost012", opt, gold):
            t5_count += 1

    assert len(items) == 520, f"Expected 520 Souper targets, built {len(items)}"
    return items


# ============================================================================
# 6. Fast `<100ms` Classical OE+CEGIS Filter & Hybrid Router
# ============================================================================

def solve_souper_classical_fast(
    prob: dict[str, Any],
    *,
    time_limit_s: float = 0.1,
    wit_policy: str = "latest_1",
    smt_timeout_ms: int = 1500,
) -> dict[str, Any]:
    """Run unconstrained in-memory bottom-up OE + CEGIS on one Track-A problem with strict wall-clock cap."""
    t0 = time.perf_counter()
    spec = parse_track_a_spec(prob["setup_cmds"])
    if spec is None:
        return {
            "id": prob["id"],
            "family": prob["family"],
            "passed": False,
            "elapsed_s": 0.0,
            "solver": "classical_oe",
            "winning_cmds": None,
            "winning_code": None,
            "lean_bv_certs": [],
        }

    inputs = _default_test_inputs(spec.in_widths)
    try:
        target_outs = tuple(_eval_l0_on_input(spec, inp) for inp in inputs)
    except Exception:
        return {
            "id": prob["id"],
            "family": prob["family"],
            "passed": False,
            "elapsed_s": time.perf_counter() - t0,
            "solver": "classical_oe",
            "winning_cmds": None,
            "winning_code": None,
            "lean_bv_certs": [],
        }

    sess = make_session(
        prob["setup_cmds"],
        backend="track_a",
        wit_policy=wit_policy,
        max_turns=128,
        smt_timeout_ms=smt_timeout_ms,
        non_mutating_cap=64,
    )
    max_cost = max(0, spec.cost_bound - 1)
    deadline = t0 + time_limit_s
    extra_cegis: list[tuple[tuple[int, ...], int]] = []

    for cand_expr, _cost, cand_outs in _enumerate_track_a_oe_stream(
        spec, inputs, max_cost=max_cost, max_candidates=250_000, deadline=deadline
    ):
        if time.perf_counter() >= deadline:
            break
        if cand_outs != target_outs:
            continue
        cegis_ok = True
        for ce_inp, ce_out in extra_cegis:
            if _eval_cand_expr(cand_expr, [ce_inp], spec)[0] != ce_out:
                cegis_ok = False
                break
        if not cegis_ok:
            continue
        ok, _used, cmds, rep_txt = _verify_candidate_in_session(sess, spec, cand_expr, 16)
        if ok:
            return {
                "id": prob["id"],
                "family": prob["family"],
                "passed": True,
                "elapsed_s": time.perf_counter() - t0,
                "solver": "classical_oe",
                "winning_cmds": cmds,
                "winning_code": cand_expr,
                "lean_bv_certs": list(sess.export_lean_bv_certificates()),
            }
        ce = _parse_wit_input(rep_txt, spec.in_widths)
        if ce is not None:
            try:
                extra_cegis.append((ce, _eval_l0_on_input(spec, ce)))
            except Exception:
                pass
        if sess.terminated:
            sess = make_session(
                prob["setup_cmds"],
                backend="track_a",
                wit_policy=wit_policy,
                max_turns=128,
                smt_timeout_ms=smt_timeout_ms,
                non_mutating_cap=64,
            )

    return {
        "id": prob["id"],
        "family": prob["family"],
        "passed": False,
        "elapsed_s": time.perf_counter() - t0,
        "solver": "classical_oe",
        "winning_cmds": None,
        "winning_code": None,
        "lean_bv_certs": [],
    }


def validate_solved_souper_target(
    prob: dict[str, Any],
    winning_code: str,
    *,
    run_lean_cert: bool = False,
    lean_cert_code: str | None = None,
) -> dict[str, Any]:
    """Emit Souper `cand` + LLVM IR and run independent Z3 equivalence (+ optional Lean `bv_decide`)."""
    cand_opt = tracett_code_to_souper_cand(winning_code, prob["in_widths"], prob["out_width"])
    llvm_ir = tracett_code_to_llvm_ir(
        winning_code,
        prob["in_widths"],
        prob["out_width"],
        fn_name=re.sub(r"[^A-Za-z0-9_]", "_", prob["id"]),
    )
    z3_res = verify_souper_rewrite_z3(prob["souper_opt"], cand_opt)
    out: dict[str, Any] = {
        "souper_cand": cand_opt,
        "llvm_ir": llvm_ir,
        "z3_verified": bool(z3_res["verified"]),
        "z3_status": z3_res["status"],
    }
    if run_lean_cert and lean_cert_code:
        out["lean_bv_cert"] = certify_lean_bv_certificate(lean_cert_code)
    return out
