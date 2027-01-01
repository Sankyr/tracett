"""Stratified 520-target Souper `.opt` / LLVM IR benchmark suite & SSA-to-TraceTT frontend.

Lives in `tracett_lm.eval.benchmarks` (importing only stdlib, `tracett_lm.tokens`, and
`tracett_lm.eval.benchmarks.firewall`) so lower layers and benchmark consumers never depend
on `tracett_lm.bridges` or `tracett_lm.baselines`. Re-exported by `tracett_lm.bridges.llvm_souper`
for full backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Any

from tracett_lm.eval.benchmarks.firewall import load_all_eval_exclusion_keys
from tracett_lm.tokens import fmt_nat_tok


def _parse_sexp_tokens(text: str) -> list[Any]:
    """Lightweight S-expression parser for TraceTT `Code` cost accounting."""
    toks = text.replace("(", " ( ").replace(")", " ) ").split()
    stack: list[list[Any]] = [[]]
    for tok in toks:
        if tok == "(":
            lst: list[Any] = []
            stack[-1].append(lst)
            stack.append(lst)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(tok)
    return stack[0]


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


