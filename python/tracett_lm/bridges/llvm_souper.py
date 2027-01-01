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

from pathlib import Path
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
from tracett_lm.eval.metrics import wilson_ci
from tracett_lm.session import make_session
from tracett_lm.tokens import fmt_nat_tok, parse_nat_tok


from tracett_lm.eval.benchmarks.souper_520 import (  # noqa: F401
    SSAInst,
    SouperIR,
    _RE_SOUPER_ASSIGN,
    _RE_SOUPER_CONST,
    _RE_SOUPER_INFER,
    _SOUPER_BINOP_TO_TRACETT,
    _c_bv,
    _code_cost,
    _emit_souper_arg_tracett,
    _emit_souper_node_tracett,
    _fmt_bv_const_tracett,
    _fmt_bv_ty,
    _fmt_bv_w,
    _in_type_from_widths,
    _make_souper_item,
    _parse_int_val,
    _var_access_term,
    build_llvm_souper_520_benchmark,
    parse_souper_opt,
    souper_to_tracett,
)


# ============================================================================
# 1. LLVM IR Snippet Frontend (wraps `parse_souper_opt` from `eval.benchmarks.souper_520`)
# ============================================================================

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
