"""Classical non-neural & uniform mask-legal random baselines (Milestone 7 Phase 7.1, Exp 16).

Implements three non-neural oracle baselines emitting the shared `SearchReport` schema
(`tracett_lm.search.types`):
  1. Track-A Cost-Ordered Bottom-Up Enumerative Synthesizer (Souper / SyGuS-style):
     - `run_classical_track_a_budgeted`: exact verifier-step budgeted (`B ∈ {16, 64, 256}`),
       measuring pure sample efficiency per `tracett_core.Session` call.
     - `run_classical_track_a_oe_wallclock`: unconstrained in-memory bottom-up Observational
       Equivalence (OE) + CEGIS loop at matched wall-clock budgets (`T ∈ {0.5s, 2.0s, 10.0s}`),
       invoking Z3 (`tracett_core.Session`) only on local I/O test-vector survivors.
  2. Track-B Deterministic Rule-Based Tactic BFS (`run_classical_track_b_bfs`):
     - Standard non-neural tactic heuristics (`INTRO`, `refl`, `decide`, ctx vars/projections,
       `UNFOLD`, `RW`, `IND` across binders; strict 0-axiom on `PURE_LEAN_TRANSFER_FAMILIES`,
       `O_SMT` only on hybrid families) tracked at both `B ∈ {16, 64, 256}` and `T ∈ {0.5s, 2.0s, 10.0s}`.
  3. Uniform Mask-Legal Random Search (`run_random_mask_search`):
     - Uniformly samples tokens from `session.logit_mask(...)` up to `B = 256` kernel steps,
       isolating `syntax/mask.rs` + verifiers alone.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import re
import time
from typing import Any

import tracett_core

from tracett_lm.eval.benchmarks.lean_transfer import PURE_LEAN_TRANSFER_FAMILIES
from tracett_lm.eval.metrics import wilson_ci
from tracett_lm.model.decode import apply_turn0_mask_guards
from tracett_lm.search.types import (
    DEFAULT_BUDGETS,
    SearchReport,
    summarize_budget_outcomes,
)
from tracett_lm.session import make_session, replay_session
from tracett_lm.tokens import (
    CALL_ID,
    NEWLINE_ID,
    O_SMT_ID,
    Z3_ID,
    fmt_nat_tok,
    parse_nat_tok,
)


DEFAULT_WALLCLOCK_LIMITS: tuple[float, ...] = (0.5, 2.0, 10.0)


# ============================================================================
# S-expression helpers & Track-A BV Evaluator (for in-memory OE / CEGIS)
# ============================================================================

def _parse_sexp_tokens(text: str) -> list[Any]:
    """Minimal S-expression parser over canonical TraceTT v11 surface syntax."""
    tokens = re.findall(r"\(|\)|<[^>]+>|[^\s()]+", text)
    pos = 0

    def parse_one() -> Any:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected EOF")
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            items: list[Any] = []
            while pos < len(tokens) and tokens[pos] != ")":
                items.append(parse_one())
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
            return items
        return tok

    out: list[Any] = []
    while pos < len(tokens):
        out.append(parse_one())
    return out


def _width_from_tok(tok: Any) -> int | None:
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
        return v
    if isinstance(tok, list) and len(tok) == 2 and tok[0] == "BV":
        return parse_nat_tok(str(tok[1]))
    return None


def _fmt_bv_type(w: int) -> str:
    if w in (8, 16, 32, 64):
        return f"BV{w}"
    return f"(BV {fmt_nat_tok(w)})"


def _fmt_bv_width_arg(w: int) -> str:
    if w in (8, 16, 32, 64):
        return f"BV{w}"
    return fmt_nat_tok(w)


def _fmt_bv_lit(w: int, val: int) -> str:
    mask = (1 << w) - 1
    return f"(bv {_fmt_bv_width_arg(w)} {fmt_nat_tok(val & mask)})"


def _to_signed(val: int, w: int) -> int:
    mask = (1 << w) - 1
    v = val & mask
    sign = 1 << (w - 1)
    return v - (1 << w) if (v & sign) else v


def _eval_bv_sexp(expr: Any, env: list[Any]) -> Any:
    """Pure Python evaluator for Track-A `L0` lambda body on BV / pair values."""
    if isinstance(expr, str):
        if expr == "true":
            return True
        if expr == "false":
            return False
        if expr.startswith("^"):
            idx = int(expr[1:]) if expr[1:].isdigit() else parse_nat_tok(expr[2:]) or 0
            return env[len(env) - 1 - idx]
        n = parse_nat_tok(expr)
        if n is not None:
            return n
        raise ValueError(f"Unsupported atom in L0: {expr!r}")

    if not isinstance(expr, list) or not expr:
        raise ValueError(f"Invalid expr: {expr!r}")

    head = expr[0]
    if head == "bv" and len(expr) == 3:
        w = _width_from_tok(expr[1])
        v = parse_nat_tok(str(expr[2]))
        if w is None or v is None:
            raise ValueError(f"Bad bv literal: {expr!r}")
        return (w, v & ((1 << w) - 1))
    if head == "lam" and len(expr) == 3:
        return ("lam", expr[2], list(env))
    if head == "let" and len(expr) == 4:
        val = _eval_bv_sexp(expr[2], env)
        return _eval_bv_sexp(expr[3], env + [val])
    if head == "pair" and len(expr) == 3:
        return ("pair", _eval_bv_sexp(expr[1], env), _eval_bv_sexp(expr[2], env))
    if head == "fst" and len(expr) == 2:
        p = _eval_bv_sexp(expr[1], env)
        return p[1]
    if head == "snd" and len(expr) == 2:
        p = _eval_bv_sexp(expr[1], env)
        return p[2]
    if head == "ite" and len(expr) == 4:
        cond = _eval_bv_sexp(expr[1], env)
        return _eval_bv_sexp(expr[2] if cond else expr[3], env)
    if head == "bnot" and len(expr) == 2:
        w, a = _eval_bv_sexp(expr[1], env)
        return (w, (~a) & ((1 << w) - 1))
    if head == "zext" and len(expr) == 3:
        w_out = _width_from_tok(expr[1])
        _, a = _eval_bv_sexp(expr[2], env)
        assert w_out is not None
        return (w_out, a & ((1 << w_out) - 1))
    if head == "sext" and len(expr) == 3:
        w_out = _width_from_tok(expr[1])
        w_in, a = _eval_bv_sexp(expr[2], env)
        assert w_out is not None
        s = _to_signed(a, w_in)
        return (w_out, s & ((1 << w_out) - 1))
    if head == "extract" and len(expr) == 4:
        hi = parse_nat_tok(str(expr[1]))
        lo = parse_nat_tok(str(expr[2]))
        _, a = _eval_bv_sexp(expr[3], env)
        assert hi is not None and lo is not None
        w_out = hi - lo + 1
        return (w_out, (a >> lo) & ((1 << w_out) - 1))
    if head == "concat" and len(expr) == 3:
        w1, a = _eval_bv_sexp(expr[1], env)
        w2, b = _eval_bv_sexp(expr[2], env)
        return (w1 + w2, ((a << w2) | b) & ((1 << (w1 + w2)) - 1))

    # Binary BV operations
    if len(expr) == 3:
        w, a = _eval_bv_sexp(expr[1], env)
        _, b = _eval_bv_sexp(expr[2], env)
        mask = (1 << w) - 1
        if head == "add":
            return (w, (a + b) & mask)
        if head == "sub":
            return (w, (a - b) & mask)
        if head == "mul":
            return (w, (a * b) & mask)
        if head == "div":
            return (w, 0 if b == 0 else (a // b) & mask)
        if head == "mod":
            return (w, a if b == 0 else (a % b) & mask)
        if head == "band":
            return (w, a & b)
        if head == "bor":
            return (w, a | b)
        if head == "bxor":
            return (w, a ^ b)
        if head == "shl":
            return (w, 0 if b >= w else (a << b) & mask)
        if head == "lshr":
            return (w, 0 if b >= w else (a >> b) & mask)
        if head == "ashr":
            sa = _to_signed(a, w)
            if b >= w:
                return (w, mask if sa < 0 else 0)
            return (w, (sa >> b) & mask)
        if head == "ltb":
            return a < b
        if head == "leb":
            return a <= b
        if head == "sltb":
            return _to_signed(a, w) < _to_signed(b, w)
        if head == "sleb":
            return _to_signed(a, w) <= _to_signed(b, w)
        if head == "eqb":
            return a == b
    raise ValueError(f"Unsupported BV op in L0: {expr!r}")


@dataclass
class TrackASpec:
    in_type_str: str
    out_type_str: str
    in_widths: tuple[int, ...]  # (w,) for unary BVw, (w1, w2) for (sig BVw1 BVw2)
    out_width: int
    cost_bound: int  # strict `< cost_bound`
    l0_body: Any
    extracted_consts: list[int]


def _extract_consts_from_sexp(expr: Any, out: list[int]) -> None:
    if isinstance(expr, list) and expr:
        if expr[0] == "bv" and len(expr) == 3:
            v = parse_nat_tok(str(expr[2]))
            if v is not None:
                out.append(v)
            return
        for item in expr[1:]:
            _extract_consts_from_sexp(item, out)


def parse_track_a_spec(setup_cmds: list[str]) -> TrackASpec | None:
    """Parse `LEARN L0` and `GOAL ?0` from a Track-A BV synthesis problem."""
    l0_cmd = next((c for c in setup_cmds if c.startswith("LEARN L0 ")), None)
    goal_cmd = next((c for c in setup_cmds if c.startswith("GOAL ?0 ")), None)
    if not l0_cmd or not goal_cmd:
        return None
    m_cost = re.search(r"\(Lt \(cost \^0\) (N\d+|<[0-9A-F]+>)\)", goal_cmd)
    if not m_cost:
        return None
    cost_bound = parse_nat_tok(m_cost.group(1))
    if cost_bound is None:
        return None

    # Extract `(Code IN OUT)` from GOAL
    m_code = re.search(r"\(sig \(Code (.+?)\) \(And", goal_cmd)
    if not m_code:
        return None
    code_args = _parse_sexp_tokens(m_code.group(1))
    if len(code_args) != 2:
        return None
    in_ast, out_ast = code_args[0], code_args[1]

    out_w = _width_from_tok(out_ast)
    if out_w is None:
        return None

    if isinstance(in_ast, list) and len(in_ast) == 3 and in_ast[0] == "sig":
        w1 = _width_from_tok(in_ast[1])
        w2 = _width_from_tok(in_ast[2])
        if w1 is None or w2 is None:
            return None
        in_widths: tuple[int, ...] = (w1, w2)
        in_type_str = f"(sig {_fmt_bv_type(w1)} {_fmt_bv_type(w2)})"
    else:
        w1 = _width_from_tok(in_ast)
        if w1 is None:
            return None
        in_widths = (w1,)
        in_type_str = _fmt_bv_type(w1)

    out_type_str = _fmt_bv_type(out_w)

    # Parse L0 RHS `(lam IN_TY BODY)`
    if ":=" not in l0_cmd:
        return None
    rhs_str = l0_cmd.split(":=", 1)[1].strip()
    rhs_parsed = _parse_sexp_tokens(rhs_str)
    if not rhs_parsed or not isinstance(rhs_parsed[0], list) or rhs_parsed[0][0] != "lam":
        return None
    l0_body = rhs_parsed[0][2]
    consts: list[int] = []
    _extract_consts_from_sexp(l0_body, consts)

    return TrackASpec(
        in_type_str=in_type_str,
        out_type_str=out_type_str,
        in_widths=in_widths,
        out_width=out_w,
        cost_bound=cost_bound,
        l0_body=l0_body,
        extracted_consts=consts,
    )


def _eval_l0_on_input(spec: TrackASpec, inp: tuple[int, ...]) -> int:
    if len(spec.in_widths) == 1:
        arg: Any = (spec.in_widths[0], inp[0] & ((1 << spec.in_widths[0]) - 1))
    else:
        arg = (
            "pair",
            (spec.in_widths[0], inp[0] & ((1 << spec.in_widths[0]) - 1)),
            (spec.in_widths[1], inp[1] & ((1 << spec.in_widths[1]) - 1)),
        )
    _, out_val = _eval_bv_sexp(spec.l0_body, [arg])
    return int(out_val)


def _default_test_inputs(in_widths: tuple[int, ...]) -> list[tuple[int, ...]]:
    def _vals(w: int) -> list[int]:
        mask = (1 << w) - 1
        sign = 1 << (w - 1)
        alt = int("AA" * ((w + 7) // 8), 16) & mask
        alt2 = int("55" * ((w + 7) // 8), 16) & mask
        return [0, 1, mask, sign, 2, 7, alt, alt2]

    if len(in_widths) == 1:
        return [(v,) for v in _vals(in_widths[0])]
    v1 = _vals(in_widths[0])
    v2 = _vals(in_widths[1])
    # 8 paired inputs covering corners + distinct operands
    return [(v1[i], v2[(i * 3 + 1) % len(v2)]) for i in range(8)]


def _parse_wit_input(reply_text: str, in_widths: tuple[int, ...]) -> tuple[int, ...] | None:
    """Extract a concrete counterexample input from a `WIT [ ^0 := ... ; ]` reply."""
    if "WIT [" not in reply_text:
        return None
    m = re.search(r"WIT \[ \^0 := (.+?) ; \]", reply_text)
    if not m:
        return None
    try:
        parsed = _parse_sexp_tokens(m.group(1))
        if not parsed:
            return None
        val = _eval_bv_sexp(parsed[0], [])
        if len(in_widths) == 1 and isinstance(val, tuple) and len(val) == 2:
            return (int(val[1]),)
        if len(in_widths) == 2 and isinstance(val, tuple) and val[0] == "pair":
            return (int(val[1][1]), int(val[2][1]))
    except Exception:
        return None
    return None


def _build_const_pool(spec: TrackASpec, max_consts: int = 16) -> list[int]:
    """Build a domain-general SyGuS/Souper constant pool from `L0`'s constants + small canonicals."""
    w = spec.out_width
    mask = (1 << w) - 1
    seen: set[int] = set()
    pool: list[int] = []

    def add(v: int) -> None:
        vv = v & mask
        if vv not in seen and len(pool) < max_consts:
            seen.add(vv)
            pool.append(vv)

    # 1. Standard small canonicals (0, 1, -1, w-1, 2)
    for c in (0, 1, mask, w - 1, 2):
        add(c)
    # 2. Exact constants appearing in L0 + power-of-2 shift logs
    raw_c = [c & mask for c in spec.extracted_consts]
    for c in raw_c:
        add(c)
        if c > 0 and (c & (c - 1)) == 0:
            add(int(round(math.log2(c))))
    # 3. 2-constant folds of constants explicitly present in L0 (standard constant-folding seed)
    if len(raw_c) >= 2:
        for i in range(min(len(raw_c), 3)):
            for j in range(i + 1, min(len(raw_c), 4)):
                a, b = raw_c[i], raw_c[j]
                for f in ((a + b), (a - b), (b - a), (a & b), (a | b), (a ^ b)):
                    add(f)
    if len(raw_c) >= 3:
        a, b, c = raw_c[0], raw_c[1], raw_c[2]
        for f in (a + b + c, a - b + c, a + b - c):
            add(f)
    return pool


# ============================================================================
# Track-A Exact AST Cost-Tier Classifier (for Crossover Analysis)
# ============================================================================

def classify_track_a_cost_tier(problem: dict[str, Any]) -> dict[str, Any]:
    """Compute exact TraceTT kernel cost of `gold_cmds` and assign cost tier.

    Tiers (aligned with REVIEW_CRITIQUES7.md §1):
      - `cost<=2`: exact kernel cost <= 2 and no `c_let`/`c_app`/cross-width op
      - `cost==3`: exact kernel cost == 3 and no `c_let`/`c_app`/cross-width op
      - `cost>=4/let/app/cw`: exact kernel cost >= 4 OR uses `c_let`, `c_app`, or cross-width ops
    """
    gold = problem.get("gold_cmds") or []
    step_cmd = next((c for c in gold if c.startswith("STEP ")), "")
    has_let = "c_let" in step_cmd
    has_app = "c_app" in step_cmd
    has_cw = any(op in step_cmd for op in (" zext ", " sext ", " extract ", " concat "))

    # Compute exact cost via AST parse of STEP RHS (or fallback to goal bound - 1)
    exact_cost: int | None = None
    if ":=" in step_cmd:
        rhs = step_cmd.split(":=", 1)[1].strip()
        try:
            ast = _parse_sexp_tokens(rhs)[0]
            exact_cost = _code_ast_cost(ast)
        except Exception:
            exact_cost = None
    if exact_cost is None:
        spec = parse_track_a_spec(problem.get("setup_cmds", []))
        exact_cost = max(0, (spec.cost_bound - 1) if spec else 0)

    if exact_cost >= 4 or has_let or has_app or has_cw:
        tier = "cost>=4/let/app/cw"
    elif exact_cost == 3:
        tier = "cost==3"
    else:
        tier = "cost<=2"
    return {
        "exact_cost": exact_cost,
        "has_let": has_let,
        "has_app": has_app,
        "has_cross_width": has_cw,
        "tier": tier,
    }


def _code_ast_cost(node: Any) -> int:
    """Exact TraceTT v11 CodeExpr cost function (Spec §4.6: fst/snd/c_var/c_const/c_let=0, other c_op=1)."""
    if not isinstance(node, list) or not node:
        return 0
    head = node[0]
    if head in ("c_var", "c_const"):
        return 0
    if head == "c_let" and len(node) == 3:
        return _code_ast_cost(node[1]) + _code_ast_cost(node[2])
    if head == "c_op" and len(node) >= 3:
        op = node[1]
        if op in ("fst", "snd"):
            return _code_ast_cost(node[2])
        if op in ("zext", "sext") and len(node) == 4:
            return 1 + _code_ast_cost(node[3])
        if op == "extract" and len(node) == 5:
            return 1 + _code_ast_cost(node[4])
        return 1 + sum(_code_ast_cost(arg) for arg in node[2:])
    if head == "c_app" and len(node) == 3:
        return 1 + _code_ast_cost(node[2])
    return sum(_code_ast_cost(x) for x in node[1:])


# ============================================================================
# Track-A Bottom-Up OE Candidate Generator
# ============================================================================

@dataclass
class _Cand:
    expr: str
    cost: int
    width: int
    outputs: tuple[int, ...]  # evaluated across current test inputs


def _eval_cand_expr(expr: str, inputs: list[tuple[int, ...]], spec: TrackASpec) -> tuple[int, ...]:
    """Evaluate a `CodeExpr` string over all test `inputs`."""
    ast = _parse_sexp_tokens(expr)[0]
    out: list[int] = []
    for inp in inputs:
        if len(spec.in_widths) == 1:
            arg: Any = (spec.in_widths[0], inp[0] & ((1 << spec.in_widths[0]) - 1))
        else:
            arg = (
                "pair",
                (spec.in_widths[0], inp[0] & ((1 << spec.in_widths[0]) - 1)),
                (spec.in_widths[1], inp[1] & ((1 << spec.in_widths[1]) - 1)),
            )
        _, v = _eval_code_ast(ast, [arg])
        out.append(int(v))
    return tuple(out)


def _eval_code_ast(ast: Any, env: list[Any]) -> Any:
    head = ast[0]
    if head == "c_var":
        idx = parse_nat_tok(str(ast[1])) or 0
        return env[len(env) - 1 - idx]
    if head == "c_const":
        return _eval_bv_sexp(ast[1], [])
    if head == "c_let":
        v1 = _eval_code_ast(ast[1], env)
        return _eval_code_ast(ast[2], env + [v1])
    if head == "c_op":
        op = ast[1]
        if op == "fst":
            return _eval_code_ast(ast[2], env)[1]
        if op == "snd":
            return _eval_code_ast(ast[2], env)[2]
        if op == "bnot":
            w, a = _eval_code_ast(ast[2], env)
            return (w, (~a) & ((1 << w) - 1))
        if op == "zext":
            w_out = _width_from_tok(ast[2])
            _, a = _eval_code_ast(ast[3], env)
            assert w_out is not None
            return (w_out, a & ((1 << w_out) - 1))
        if op == "sext":
            w_out = _width_from_tok(ast[2])
            w_in, a = _eval_code_ast(ast[3], env)
            assert w_out is not None
            return (w_out, _to_signed(a, w_in) & ((1 << w_out) - 1))
        if op == "extract":
            hi = parse_nat_tok(str(ast[2])) or 0
            lo = parse_nat_tok(str(ast[3])) or 0
            _, a = _eval_code_ast(ast[4], env)
            w_out = hi - lo + 1
            return (w_out, (a >> lo) & ((1 << w_out) - 1))
        if op == "concat":
            w1, a = _eval_code_ast(ast[2], env)
            w2, b = _eval_code_ast(ast[3], env)
            return (w1 + w2, ((a << w2) | b) & ((1 << (w1 + w2)) - 1))
        w, a = _eval_code_ast(ast[2], env)
        _, b = _eval_code_ast(ast[3], env)
        mask = (1 << w) - 1
        if op == "add":
            return (w, (a + b) & mask)
        if op == "sub":
            return (w, (a - b) & mask)
        if op == "mul":
            return (w, (a * b) & mask)
        if op == "band":
            return (w, a & b)
        if op == "bor":
            return (w, a | b)
        if op == "bxor":
            return (w, a ^ b)
        if op == "shl":
            return (w, 0 if b >= w else (a << b) & mask)
        if op == "lshr":
            return (w, 0 if b >= w else (a >> b) & mask)
        if op == "ashr":
            sa = _to_signed(a, w)
            return (w, (mask if sa < 0 else 0) if b >= w else (sa >> b) & mask)
        if op == "div":
            return (w, 0 if b == 0 else (a // b) & mask)
        if op == "mod":
            return (w, a if b == 0 else (a % b) & mask)
    raise ValueError(f"Unsupported CodeExpr: {ast!r}")


def _verify_candidate_in_session(
    session: Any,
    spec: TrackASpec,
    cand_expr: str,
    steps_remaining: int,
) -> tuple[bool, int, list[str], str]:
    """Submit `cand_expr` into an active `tracett_core.Session` and return `(solved, steps_used, cmds, last_reply)`."""
    if steps_remaining <= 0:
        return False, 0, [], ""
    cmds: list[str] = []
    steps = 0

    def _do(c: str) -> str:
        nonlocal steps
        rep = session.step_str(c)
        steps += 1
        cmds.append(c)
        return rep

    step_cmd = f"STEP @0 : (Code {spec.in_type_str} {spec.out_type_str}) := {cand_expr}"
    rep = _do(step_cmd)
    if not rep.startswith("OK"):
        return False, steps, cmds, rep
    if steps >= steps_remaining:
        return False, steps, cmds, rep

    rep = _do("TRY ?0 := (pair @0 (pair ?1 ?2))")
    if not rep.startswith("OK"):
        if steps < steps_remaining:
            _do("BACK @0")
        return False, steps, cmds, rep
    if steps >= steps_remaining:
        return False, steps, cmds, rep

    # Fast O_FUZZ check before O_SMT (standard TraceTT protocol; saves Z3 time on mismatches)
    rep = _do("CALL _ := O_FUZZ ?1")
    if rep.startswith("FAIL"):
        if steps < steps_remaining:
            _do("BACK @0")
        return False, steps, cmds, rep
    if steps >= steps_remaining:
        return False, steps, cmds, rep

    rep = _do("CALL ?1 := O_SMT")
    if rep.startswith("FAIL"):
        if steps < steps_remaining:
            _do("BACK @0")
        return False, steps, cmds, rep
    if steps >= steps_remaining:
        return False, steps, cmds, rep

    rep = _do("TRY ?2 := decide")
    if rep.startswith("FAIL"):
        if steps < steps_remaining:
            _do("BACK @0")
        return False, steps, cmds, rep
    if steps >= steps_remaining:
        return False, steps, cmds, rep

    rep = _do("QED")
    return bool(session.succeeded), steps, cmds, rep


def _enumerate_track_a_oe_stream(
    spec: TrackASpec,
    inputs: list[tuple[int, ...]],
    *,
    max_cost: int,
    deadline: float | None = None,
    max_candidates: int = 200_000,
):
    """Yield `(cand_expr, cost, outputs_tuple)` in strictly increasing `(cost, size)` order with OE dedup."""
    w_out = spec.out_width
    mask_out = (1 << w_out) - 1
    consts = _build_const_pool(spec, max_consts=14)
    by_cost: dict[int, list[_Cand]] = {c: [] for c in range(max_cost + 1)}
    seen_sigs: set[tuple[int, tuple[int, ...]]] = set()
    emitted = 0

    def try_register(expr: str, cost: int, width: int, outs: tuple[int, ...]) -> _Cand | None:
        nonlocal emitted
        key = (width, outs)
        if key in seen_sigs:
            return None
        seen_sigs.add(key)
        cand = _Cand(expr=expr, cost=cost, width=width, outputs=outs)
        by_cost[cost].append(cand)
        emitted += 1
        return cand

    # --- Cost 0: input projections + constants ---
    if len(spec.in_widths) == 1:
        w0 = spec.in_widths[0]
        m0 = (1 << w0) - 1
        outs = tuple(inp[0] & m0 for inp in inputs)
        c = try_register("(c_var N0)", 0, w0, outs)
        if c and c.width == w_out:
            yield c.expr, c.cost, c.outputs
    else:
        w0, w1 = spec.in_widths
        m0, m1 = (1 << w0) - 1, (1 << w1) - 1
        outs0 = tuple(inp[0] & m0 for inp in inputs)
        c0 = try_register("(c_op fst (c_var N0))", 0, w0, outs0)
        if c0 and c0.width == w_out:
            yield c0.expr, c0.cost, c0.outputs
        outs1 = tuple(inp[1] & m1 for inp in inputs)
        c1 = try_register("(c_op snd (c_var N0))", 0, w1, outs1)
        if c1 and c1.width == w_out:
            yield c1.expr, c1.cost, c1.outputs

    for cv in consts:
        outs = tuple(cv for _ in inputs)
        c = try_register(f"(c_const {_fmt_bv_lit(w_out, cv)})", 0, w_out, outs)
        if c:
            yield c.expr, c.cost, c.outputs

    # --- Cost 1 .. max_cost ---
    comm_ops = ("add", "bor", "band", "bxor", "mul")
    noncomm_ops = ("sub", "shl", "lshr", "ashr")
    n_in = len(inputs)

    for target_cost in range(1, max_cost + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            return
        if emitted >= max_candidates:
            return

        # 1. Unary ops (`bnot`, plus cross-width `zext`/`sext`/`extract` when widths differ)
        for prev in list(by_cost[target_cost - 1]):
            if deadline is not None and time.perf_counter() >= deadline:
                return
            if emitted >= max_candidates:
                return
            if prev.width == w_out:
                outs = tuple((~v) & mask_out for v in prev.outputs)
                c = try_register(f"(c_op bnot {prev.expr})", target_cost, w_out, outs)
                if c:
                    yield c.expr, c.cost, c.outputs
            elif prev.width < w_out:
                outs_z = tuple(v & mask_out for v in prev.outputs)
                cz = try_register(
                    f"(c_op zext {_fmt_bv_width_arg(w_out)} {prev.expr})",
                    target_cost,
                    w_out,
                    outs_z,
                )
                if cz:
                    yield cz.expr, cz.cost, cz.outputs
                outs_s = tuple(_to_signed(v, prev.width) & mask_out for v in prev.outputs)
                cs = try_register(
                    f"(c_op sext {_fmt_bv_width_arg(w_out)} {prev.expr})",
                    target_cost,
                    w_out,
                    outs_s,
                )
                if cs:
                    yield cs.expr, cs.cost, cs.outputs
            elif prev.width > w_out:
                outs_e = tuple(v & mask_out for v in prev.outputs)
                ce = try_register(
                    f"(c_op extract {fmt_nat_tok(w_out - 1)} N0 {prev.expr})",
                    target_cost,
                    w_out,
                    outs_e,
                )
                if ce:
                    yield ce.expr, ce.cost, ce.outputs

        # 2. Binary ops: combine cost c1 + c2 == target_cost - 1
        rem_cost = target_cost - 1
        for c1 in range(rem_cost + 1):
            c2 = rem_cost - c1
            list1 = [x for x in by_cost[c1] if x.width == w_out]
            list2 = [x for x in by_cost[c2] if x.width == w_out]
            for i, a in enumerate(list1):
                if deadline is not None and time.perf_counter() >= deadline:
                    return
                if emitted >= max_candidates:
                    return
                ao = a.outputs
                j_start = i if c1 == c2 else 0
                # Commutative ops (only when c1 <= c2)
                if c1 <= c2:
                    for b in list2[j_start:]:
                        bo = b.outputs
                        for op in comm_ops:
                            if op == "add":
                                outs = tuple((ao[k] + bo[k]) & mask_out for k in range(n_in))
                            elif op == "bor":
                                outs = tuple(ao[k] | bo[k] for k in range(n_in))
                            elif op == "band":
                                outs = tuple(ao[k] & bo[k] for k in range(n_in))
                            elif op == "bxor":
                                outs = tuple(ao[k] ^ bo[k] for k in range(n_in))
                            else:
                                outs = tuple((ao[k] * bo[k]) & mask_out for k in range(n_in))
                            cand = try_register(
                                f"(c_op {op} {a.expr} {b.expr})", target_cost, w_out, outs
                            )
                            if cand:
                                yield cand.expr, cand.cost, cand.outputs
                                if emitted >= max_candidates:
                                    return
                # Non-commutative ops (all ordered pairs)
                for b in list2:
                    if deadline is not None and time.perf_counter() >= deadline:
                        return
                    bo = b.outputs
                    for op in noncomm_ops:
                        if op == "sub":
                            outs = tuple((ao[k] - bo[k]) & mask_out for k in range(n_in))
                        elif op == "shl":
                            outs = tuple(
                                0 if bo[k] >= w_out else (ao[k] << bo[k]) & mask_out
                                for k in range(n_in)
                            )
                        elif op == "lshr":
                            outs = tuple(
                                0 if bo[k] >= w_out else (ao[k] >> bo[k]) & mask_out
                                for k in range(n_in)
                            )
                        else:
                            outs = tuple(
                                (mask_out if _to_signed(ao[k], w_out) < 0 else 0)
                                if bo[k] >= w_out
                                else (_to_signed(ao[k], w_out) >> bo[k]) & mask_out
                                for k in range(n_in)
                            )
                        cand = try_register(
                            f"(c_op {op} {a.expr} {b.expr})", target_cost, w_out, outs
                        )
                        if cand:
                            yield cand.expr, cand.cost, cand.outputs
                            if emitted >= max_candidates:
                                return


def run_classical_track_a_budgeted(
    problems: list[dict[str, Any]],
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    wit_policy: str = "latest_1",
    smt_timeout_ms: int = 3000,
) -> SearchReport:
    """Track-A cost-ordered bottom-up enumerator capped strictly at `B ∈ budgets` kernel steps.

    Does NOT peek at `L0`'s I/O outputs in Python; submits each OE-deduplicated AST candidate
    in increasing `(cost, size)` order directly to `tracett_core.Session` (`STEP -> TRY -> O_FUZZ -> O_SMT -> decide -> QED`).
    """
    max_b = max(budgets)
    t0 = time.perf_counter()
    outcomes: list[dict[str, Any]] = []

    for prob in problems:
        spec = parse_track_a_spec(prob["setup_cmds"])
        tier_info = classify_track_a_cost_tier(prob)
        if spec is None:
            outcomes.append(
                {
                    "id": prob["id"],
                    "family": prob["family"],
                    "passed": False,
                    "steps_to_solve": None,
                    "total_steps": 0,
                    "total_gen_tokens": 0,
                    "cost_tier": tier_info["tier"],
                    "exact_cost": tier_info["exact_cost"],
                    "candidates_tried": 0,
                    "winning_cmds": None,
                }
            )
            continue

        inputs = _default_test_inputs(spec.in_widths)
        sess = make_session(
            prob["setup_cmds"],
            backend="track_a",
            wit_policy=wit_policy,
            max_turns=max_b + len(prob["setup_cmds"]) + 16,
            smt_timeout_ms=smt_timeout_ms,
            non_mutating_cap=max_b + 16,
        )
        total_steps = 0
        candidates_tried = 0
        solved = False
        steps_to_solve: int | None = None
        winning_cmds: list[str] | None = None
        winning_snap: str | None = None

        max_cost = max(0, spec.cost_bound - 1)
        for cand_expr, _cost, _outs in _enumerate_track_a_oe_stream(
            spec, inputs, max_cost=max_cost, max_candidates=2000
        ):
            if total_steps >= max_b or sess.terminated:
                break
            candidates_tried += 1
            ok, used, cmds, _rep = _verify_candidate_in_session(
                sess, spec, cand_expr, max_b - total_steps
            )
            total_steps += used
            if ok:
                solved = True
                steps_to_solve = total_steps
                winning_cmds = cmds
                winning_snap = sess.snapshot_text()
                break

        outcomes.append(
            {
                "id": prob["id"],
                "family": prob["family"],
                "passed": solved,
                "steps_to_solve": steps_to_solve,
                "total_steps": total_steps,
                "total_gen_tokens": 0,
                "cost_tier": tier_info["tier"],
                "exact_cost": tier_info["exact_cost"],
                "candidates_tried": candidates_tried,
                "winning_cmds": winning_cmds,
                "winning_snapshot": winning_snap,
            }
        )

    elapsed = time.perf_counter() - t0
    rep = summarize_budget_outcomes(outcomes, budgets=budgets, elapsed_s=elapsed, peak_vram_gb=0.0)
    rep["arm"] = "classical_track_a_budgeted"
    rep["per_cost_tier"] = _summarize_by_cost_tier(outcomes, budgets=budgets)
    return rep  # type: ignore[return-value]


def run_classical_track_a_oe_wallclock(
    problems: list[dict[str, Any]],
    *,
    time_limits_s: tuple[float, ...] = DEFAULT_WALLCLOCK_LIMITS,
    wit_policy: str = "latest_1",
    smt_timeout_ms: int = 3000,
) -> SearchReport:
    """Unconstrained in-memory bottom-up OE + CEGIS Track-A synthesizer at matched wall-clock limits.

    Evaluates thousands of candidates/sec in RAM against local I/O vectors of `L0` and calls
    Z3 (`tracett_core.Session`) ONLY on candidates matching all local test vectors (adding any
    Z3 counterexample `WIT` to the I/O set in a real CEGIS loop).
    """
    max_t = max(time_limits_s)
    t0_all = time.perf_counter()
    outcomes: list[dict[str, Any]] = []

    for prob in problems:
        spec = parse_track_a_spec(prob["setup_cmds"])
        tier_info = classify_track_a_cost_tier(prob)
        tp0 = time.perf_counter()
        if spec is None:
            outcomes.append(
                {
                    "id": prob["id"],
                    "family": prob["family"],
                    "passed": False,
                    "steps_to_solve": None,
                    "time_to_solve_s": None,
                    "elapsed_s": 0.0,
                    "total_steps": 0,
                    "total_gen_tokens": 0,
                    "cost_tier": tier_info["tier"],
                    "exact_cost": tier_info["exact_cost"],
                    "candidates_evaluated": 0,
                    "z3_checks": 0,
                    "winning_cmds": None,
                }
            )
            continue

        inputs = _default_test_inputs(spec.in_widths)
        try:
            target_outs = tuple(_eval_l0_on_input(spec, inp) for inp in inputs)
        except Exception:
            target_outs = ()

        deadline = tp0 + max_t
        max_cost = max(0, spec.cost_bound - 1)
        solved = False
        time_to_solve: float | None = None
        steps_to_solve: int | None = None
        total_steps = 0
        candidates_eval = 0
        z3_checks = 0
        winning_cmds: list[str] | None = None
        winning_snap: str | None = None

        if target_outs:
            sess = make_session(
                prob["setup_cmds"],
                backend="track_a",
                wit_policy=wit_policy,
                max_turns=256,
                smt_timeout_ms=smt_timeout_ms,
                non_mutating_cap=64,
            )
            # Single-pass OE enumeration with CEGIS filter on any extra Z3 counterexamples
            extra_cegis: list[tuple[tuple[int, ...], int]] = []
            for cand_expr, _cost, outs in _enumerate_track_a_oe_stream(
                spec, inputs, max_cost=max_cost, deadline=deadline, max_candidates=250_000
            ):
                candidates_eval += 1
                if time.perf_counter() >= deadline:
                    break
                if outs != target_outs:
                    continue
                # Check any accumulated CEGIS counterexamples before invoking Z3
                cegis_ok = True
                for ce_inp, ce_out in extra_cegis:
                    if _eval_cand_expr(cand_expr, [ce_inp], spec)[0] != ce_out:
                        cegis_ok = False
                        break
                if not cegis_ok:
                    continue

                # Candidate survived all I/O tests -> verify formally in tracett_core.Session (Z3)
                z3_checks += 1
                ok, used, cmds, rep_txt = _verify_candidate_in_session(
                    sess, spec, cand_expr, 256 - total_steps
                )
                total_steps += used
                if ok:
                    solved = True
                    time_to_solve = round(time.perf_counter() - tp0, 4)
                    steps_to_solve = total_steps
                    winning_cmds = cmds
                    winning_snap = sess.snapshot_text()
                    break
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
                        max_turns=256,
                        smt_timeout_ms=smt_timeout_ms,
                        non_mutating_cap=64,
                    )

        outcomes.append(
            {
                "id": prob["id"],
                "family": prob["family"],
                "passed": solved,
                "steps_to_solve": steps_to_solve,
                "time_to_solve_s": time_to_solve,
                "elapsed_s": round(time.perf_counter() - tp0, 4),
                "total_steps": total_steps,
                "total_gen_tokens": 0,
                "cost_tier": tier_info["tier"],
                "exact_cost": tier_info["exact_cost"],
                "candidates_evaluated": candidates_eval,
                "z3_checks": z3_checks,
                "winning_cmds": winning_cmds,
                "winning_snapshot": winning_snap,
            }
        )

    elapsed = time.perf_counter() - t0_all
    rep = summarize_budget_outcomes(outcomes, budgets=DEFAULT_BUDGETS, elapsed_s=elapsed, peak_vram_gb=0.0)
    rep["arm"] = "classical_track_a_oe_wallclock"
    rep["at_wallclock"] = _summarize_at_wallclock(outcomes, time_limits_s)
    rep["per_cost_tier_wallclock"] = _summarize_by_cost_tier_wallclock(outcomes, time_limits_s)
    rep["total_candidates_evaluated"] = sum(int(o["candidates_evaluated"]) for o in outcomes)
    rep["total_z3_checks"] = sum(int(o["z3_checks"]) for o in outcomes)
    return rep  # type: ignore[return-value]


def _summarize_at_wallclock(
    outcomes: list[dict[str, Any]],
    time_limits_s: tuple[float, ...],
) -> dict[str, Any]:
    n = len(outcomes)
    out: dict[str, Any] = {}
    for tl in time_limits_s:
        k = sum(
            1
            for o in outcomes
            if o["passed"] and o.get("time_to_solve_s") is not None and float(o["time_to_solve_s"]) <= tl
        )
        lo, hi = wilson_ci(k, n)
        out[f"{tl}s"] = {
            "time_limit_s": tl,
            "pass_count": k,
            "num_problems": n,
            "pass_rate": round(k / max(1, n), 6),
            "wilson_95": [round(lo, 6), round(hi, 6)],
        }
    return out


def _summarize_by_cost_tier(
    outcomes: list[dict[str, Any]],
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    tiers = ("cost<=2", "cost==3", "cost>=4/let/app/cw")
    out: dict[str, Any] = {}
    for tier in tiers:
        rows = [o for o in outcomes if o.get("cost_tier") == tier]
        if not rows:
            continue
        entry: dict[str, Any] = {"num_problems": len(rows)}
        for B in budgets:
            k = sum(1 for o in rows if o["passed"] and int(o["steps_to_solve"]) <= B)
            lo, hi = wilson_ci(k, len(rows))
            entry[str(B)] = {
                "pass_count": k,
                "pass_rate": round(k / len(rows), 6),
                "wilson_95": [round(lo, 4), round(hi, 4)],
            }
        out[tier] = entry
    return out


def _summarize_by_cost_tier_wallclock(
    outcomes: list[dict[str, Any]],
    time_limits_s: tuple[float, ...],
) -> dict[str, Any]:
    tiers = ("cost<=2", "cost==3", "cost>=4/let/app/cw")
    out: dict[str, Any] = {}
    for tier in tiers:
        rows = [o for o in outcomes if o.get("cost_tier") == tier]
        if not rows:
            continue
        entry: dict[str, Any] = {"num_problems": len(rows)}
        for tl in time_limits_s:
            k = sum(
                1
                for o in rows
                if o["passed"] and o.get("time_to_solve_s") is not None and float(o["time_to_solve_s"]) <= tl
            )
            lo, hi = wilson_ci(k, len(rows))
            entry[f"{tl}s"] = {
                "pass_count": k,
                "pass_rate": round(k / len(rows), 6),
                "wilson_95": [round(lo, 4), round(hi, 4)],
            }
        out[tier] = entry
    return out


# ============================================================================
# Track-B Deterministic Rule-Based Tactic BFS (Lean 4)
# ============================================================================

def _parse_goal_ctx_and_body(snapshot_text: str, focus_id: int | None) -> tuple[list[tuple[int, str]], str]:
    """Extract current `(ctx_idx, ctx_type)` list and active goal body for `?focus_id` from snapshot."""
    if focus_id is None:
        return [], ""
    # Find the most recent goal header for `?focus_id : ... ;` or Zone-1 `GOAL ?0 : ...`
    ctx_map: dict[int, str] = {}
    goal_body = ""
    pat_hdr = re.compile(r"\[\s*(.*?)\s*\]\s*\?(\d+)\s*:\s*(.+?)\s*;")
    for line in snapshot_text.splitlines():
        s = line.strip()
        if s.startswith(f"GOAL ?{focus_id} : "):
            goal_body = s[len(f"GOAL ?{focus_id} : ") :].strip()
        for m in pat_hdr.finditer(s):
            ctx_blob, hid_s, gty = m.group(1), m.group(2), m.group(3)
            hid = int(hid_s)
            # Track cumulative context entries in Zone 3
            if ctx_blob.strip():
                for cm in re.finditer(r"\$(\d+)\s*:\s*([^;]+);", ctx_blob):
                    ctx_map[int(cm.group(1))] = cm.group(2).strip()
            if hid == focus_id:
                goal_body = gty.strip()
    return sorted(ctx_map.items()), goal_body


def _extract_zone1_lemmas(setup_cmds: list[str]) -> list[str]:
    out: list[str] = []
    for c in setup_cmds:
        m = re.match(r"LEARN\s+(L\d+)\s*:", c.strip())
        if m:
            out.append(m.group(1))
    return out


def _extract_inv_pred(setup_cmds: list[str]) -> str | None:
    goal_cmd = next((c for c in setup_cmds if c.startswith("GOAL ?0 ")), "")
    m = re.search(r"\(Inv\s+_\s+L\d+\s+\S+\s+(\(lam Int .+\))\)\s*$", goal_cmd)
    if m:
        return m.group(1)
    # Also handle negative int init like `(int <-1>)`
    m2 = re.search(r"\(Inv\s+_\s+L\d+\s+\(int [^)]+\)\s+(\(lam Int .+\))\)\s*$", goal_cmd)
    return m2.group(1) if m2 else None


def _propose_lean_tactics(
    sess: Any,
    setup_cmds: list[str],
    *,
    allow_smt: bool,
    inv_pred: str | None,
) -> list[str]:
    """Deterministic domain-general tactic priority list for a Lean 4 focus goal."""
    focus = sess.focus
    if focus is None:
        return ["QED"]

    snap = sess.snapshot_text()
    ctx_list, goal_body = _parse_goal_ctx_and_body(snap, focus)
    lemmas = _extract_zone1_lemmas(setup_cmds)
    ctx_ids = [idx for idx, _ in ctx_list]
    # Also detect active ctx length from `IND` logit mask so we never miss a `$j`
    ind_id = tracett_core.py_tokenize("IND")[0]
    ctx0_id = tracett_core.py_tokenize("$0")[0]
    m_ind = sess.logit_mask([ind_id])
    mask_ctx_ids = [j for j in range(16) if m_ind[ctx0_id + j]]
    all_ctx_ids = sorted(set(ctx_ids) | set(mask_ctx_ids))
    ctx_ty_map = dict(ctx_list)

    cands: list[str] = []

    def add(cmd: str) -> None:
        if cmd not in cands:
            cands.append(cmd)

    # 1. Always peel `pi` / `->` / `Not` / `Inv` via INTRO first when head looks intro-able
    if goal_body.startswith(("(pi ", "(-> ", "(Not ", "(Inv ")):
        add("INTRO")

    # 2. Fast atomic closers: refl, decide, direct ctx vars, sym, absurd
    add(f"TRY ?{focus} := refl")
    add(f"TRY ?{focus} := decide")
    if allow_smt:
        add(f"CALL ?{focus} := O_SMT")
    for j in reversed(all_ctx_ids):
        add(f"TRY ?{focus} := ${j}")
        add(f"TRY ?{focus} := (sym ${j})")
        add(f"TRY ?{focus} := (absurd ${j})")
    # Standard pair/inl/inr/fst/snd/Iff structural rules
    if goal_body.startswith(("(And ", "(Iff ")):
        nh = focus + 1
        add(f"TRY ?{focus} := (pair ?{nh} ?{nh + 1})")
    if goal_body.startswith("(Or "):
        nh = focus + 1
        add(f"TRY ?{focus} := (inl ?{nh})")
        add(f"TRY ?{focus} := (inr ?{nh})")
    for j in reversed(all_ctx_ids):
        ty = ctx_ty_map.get(j, "")
        if ty.startswith(("(And ", "(Iff ", "(sig ")) or not ty:
            add(f"TRY ?{focus} := (fst ${j})")
            add(f"TRY ?{focus} := (snd ${j})")
        if ty.startswith(("(-> ", "(pi ", "(Not ")):
            for k in reversed(all_ctx_ids):
                if k != j:
                    add(f"TRY ?{focus} := (${j} ${k})")
    # Inv reachability induction step: `TRY ?h := ($j <inv_pred> ?a ?b)`
    if allow_smt and inv_pred and all_ctx_ids:
        nh = focus + 1
        for j in reversed(all_ctx_ids):
            add(f"TRY ?{focus} := (${j} {inv_pred} ?{nh} ?{nh + 1})")

    # 3. Rewrite with equality hypotheses (`RW $j`, `RW (sym $j)`)
    for j in reversed(all_ctx_ids):
        ty = ctx_ty_map.get(j, "")
        if ty.startswith("(Eq ") or not ty:
            add(f"RW ${j}")
            add(f"RW (sym ${j})")

    # 4. Unfold Zone-1 lemmas in goal (and in hypotheses)
    for lk in reversed(lemmas):
        add(f"UNFOLD {lk}")
    for lk in reversed(lemmas):
        for j in reversed(all_ctx_ids):
            add(f"UNFOLD {lk} ${j}")

    # 5. Induction / case-split (`IND $j`) across binders (rightmost first, then leftmost)
    for j in reversed(all_ctx_ids):
        add(f"IND ${j}")

    # 6. Fallback INTRO in case goal unfolds to Pi
    add("INTRO")

    return cands


def run_classical_track_b_bfs(
    problems: list[dict[str, Any]],
    *,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    time_limits_s: tuple[float, ...] = DEFAULT_WALLCLOCK_LIMITS,
    wit_policy: str = "latest_1",
    max_depth: int = 18,
    branch_cap: int = 8,
    smt_timeout_ms: int = 3000,
) -> SearchReport:
    """Deterministic rule-based tactic BFS over Lean 4 `tracett_core.Session`.

    Strictly enforces 0 tracked axioms on all `PURE_LEAN_TRANSFER_FAMILIES` (`O_SMT` never called
    on pure families). Tracks both kernel-step budgets (`B ∈ {16, 64, 256}`) and wall-clock limits
    (`T ∈ {0.5s, 2.0s, 10.0s}`) cleanly.
    """
    max_b = max(budgets)
    max_t = max(time_limits_s)
    t0_all = time.perf_counter()
    outcomes: list[dict[str, Any]] = []

    for prob in problems:
        fam = prob["family"]
        is_pure = fam in PURE_LEAN_TRANSFER_FAMILIES
        allow_smt = not is_pure
        inv_pred = _extract_inv_pred(prob["setup_cmds"]) if allow_smt else None

        tp0 = time.perf_counter()
        deadline = tp0 + max_t
        total_steps = 0
        solved = False
        steps_to_solve: int | None = None
        time_to_solve: float | None = None
        winning_cmds: list[str] | None = None
        winning_snap: str | None = None
        pure_axioms = 0

        # BFS queue of command-sequence prefixes `(cmds_list, depth)`
        queue: deque[list[str]] = deque([[]])
        visited_states: set[str] = set()

        while queue and total_steps < max_b and time.perf_counter() < deadline and not solved:
            prefix_cmds = queue.popleft()
            if len(prefix_cmds) >= max_depth:
                continue

            # Replay state for this frontier node (clean & exact)
            try:
                sess = replay_session(
                    prob["setup_cmds"],
                    prefix_cmds,
                    backend="lean",
                    wit_policy=wit_policy,
                    max_turns=max_depth + len(prob["setup_cmds"]) + 8,
                    smt_timeout_ms=smt_timeout_ms,
                    non_mutating_cap=32,
                )
            except Exception:
                continue
            if sess.terminated:
                continue

            cands = _propose_lean_tactics(
                sess,
                prob["setup_cmds"],
                allow_smt=allow_smt,
                inv_pred=inv_pred,
            )

            # Fast greedy-close path: if QED or INTRO-on-Pi or refl/decide/O_SMT closes cleanly, prioritize!
            children_added = 0
            for cmd in cands:
                if total_steps >= max_b or time.perf_counter() >= deadline:
                    break
                # Test `cmd` on a fresh replay if we already mutated `sess`
                test_sess = (
                    sess
                    if children_added == 0 and total_steps == 0 and not prefix_cmds
                    else replay_session(
                        prob["setup_cmds"],
                        prefix_cmds,
                        backend="lean",
                        wit_policy=wit_policy,
                        max_turns=max_depth + len(prob["setup_cmds"]) + 8,
                        smt_timeout_ms=smt_timeout_ms,
                        non_mutating_cap=32,
                    )
                )
                rep = test_sess.step_str(cmd)
                total_steps += 1
                if rep.startswith("FAIL"):
                    continue

                new_cmds = prefix_cmds + [cmd]
                if test_sess.succeeded:
                    ax = int(test_sess.tracked_axiom_count)
                    if (not is_pure) or ax == 0:
                        solved = True
                        steps_to_solve = total_steps
                        time_to_solve = round(time.perf_counter() - tp0, 4)
                        winning_cmds = new_cmds
                        winning_snap = test_sess.snapshot_text()
                        pure_axioms = ax if is_pure else 0
                        break
                    continue

                if test_sess.focus is None and total_steps < max_b:
                    # Immediately try QED!
                    rep_q = test_sess.step_str("QED")
                    total_steps += 1
                    if test_sess.succeeded:
                        ax = int(test_sess.tracked_axiom_count)
                        if (not is_pure) or ax == 0:
                            solved = True
                            steps_to_solve = total_steps
                            time_to_solve = round(time.perf_counter() - tp0, 4)
                            winning_cmds = new_cmds + ["QED"]
                            winning_snap = test_sess.snapshot_text()
                            pure_axioms = ax if is_pure else 0
                            break
                        continue

                # State dedup by focus + active Zone-3 goal headers
                snap_key = f"{test_sess.focus}|{rep}"
                if snap_key not in visited_states:
                    visited_states.add(snap_key)
                    # If INTRO or refl/decide/O_SMT/RW succeeded deterministically without spawning extra splits,
                    # push to front so deterministic peeling doesn't waste BFS breadth!
                    if cmd == "INTRO" or cmd.startswith(("TRY ", "CALL ", "RW ")):
                        queue.appendleft(new_cmds)
                        children_added += 1
                        # For deterministic INTRO or goal-closing TRY/CALL, no need to branch other tactics at same node
                        if cmd == "INTRO" or (cmd.startswith(("TRY ", "CALL ")) and test_sess.focus != sess.focus):
                            break
                    else:
                        queue.append(new_cmds)
                        children_added += 1
                        if children_added >= branch_cap:
                            break

        outcomes.append(
            {
                "id": prob["id"],
                "family": fam,
                "pure_lean": is_pure,
                "passed": solved,
                "steps_to_solve": steps_to_solve,
                "time_to_solve_s": time_to_solve,
                "elapsed_s": round(time.perf_counter() - tp0, 4),
                "total_steps": total_steps,
                "total_gen_tokens": 0,
                "pure_tracked_axioms": pure_axioms,
                "winning_cmds": winning_cmds,
                "winning_snapshot": winning_snap,
            }
        )

    elapsed = time.perf_counter() - t0_all
    rep = summarize_budget_outcomes(outcomes, budgets=budgets, elapsed_s=elapsed, peak_vram_gb=0.0)
    rep["arm"] = "classical_track_b_bfs"
    rep["at_wallclock"] = _summarize_at_wallclock(outcomes, time_limits_s)
    return rep  # type: ignore[return-value]


# ============================================================================
# Uniform Mask-Legal Random Search (Track A & Track B)
# ============================================================================

def run_random_mask_search(
    problems: list[dict[str, Any]],
    *,
    backend: str = "track_a",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    wit_policy: str = "latest_1",
    max_cmd_tokens: int = 64,
    max_turns_per_restart: int = 16,
    smt_timeout_ms: int = 2000,
    seed: int = 42,
) -> SearchReport:
    """Uniform mask-legal random search isolating `syntax/mask.rs` + Z3/Lean verifiers alone."""
    max_b = max(budgets)
    rng = random.Random(seed)
    t0_all = time.perf_counter()
    outcomes: list[dict[str, Any]] = []

    for prob in problems:
        fam = prob["family"]
        is_pure = backend == "lean" and fam in PURE_LEAN_TRANSFER_FAMILIES
        tier_info = classify_track_a_cost_tier(prob) if backend == "track_a" else None

        total_steps = 0
        total_gen_tokens = 0
        solved = False
        steps_to_solve: int | None = None
        winning_cmds: list[str] | None = None
        winning_snap: str | None = None
        pure_axioms = 0

        while total_steps < max_b and not solved:
            sess = make_session(
                prob["setup_cmds"],
                backend=backend,
                wit_policy=wit_policy,
                max_turns=max_turns_per_restart + len(prob["setup_cmds"]) + 4,
                smt_timeout_ms=smt_timeout_ms,
                non_mutating_cap=8,
            )
            ep_cmds: list[str] = []
            ep_turns = 0
            while total_steps < max_b and ep_turns < max_turns_per_restart and not sess.terminated:
                snap = list(sess.snapshot_tokens())
                z3_empty = bool(snap and snap[-1] == Z3_ID)
                prefix: list[int] = []
                for step_i in range(max_cmd_tokens):
                    mask = list(sess.logit_mask(prefix))
                    if step_i == 0:
                        apply_turn0_mask_guards(sess, mask, zone3_empty=z3_empty)
                        # Strictly enforce zero-axiom rule on pure Lean theorems
                        if is_pure:
                            mask[CALL_ID] = False
                    elif is_pure:
                        mask[O_SMT_ID] = False
                    if step_i == max_cmd_tokens - 1 and mask[NEWLINE_ID]:
                        break
                    legal = [tid for tid, ok in enumerate(mask) if ok]
                    if not legal:
                        break
                    tok = rng.choice(legal)
                    total_gen_tokens += 1
                    if tok == NEWLINE_ID:
                        break
                    prefix.append(tok)

                _, rep_str = sess.step_tokens(prefix)
                total_steps += 1
                ep_turns += 1
                if prefix:
                    try:
                        ep_cmds.append(tracett_core.py_detokenize(prefix))
                    except ValueError:
                        ep_cmds.append("")
                if sess.succeeded:
                    ax = int(sess.tracked_axiom_count)
                    if (not is_pure) or ax == 0:
                        solved = True
                        steps_to_solve = total_steps
                        winning_cmds = ep_cmds
                        winning_snap = sess.snapshot_text()
                        pure_axioms = ax if is_pure else 0
                        break

        row: dict[str, Any] = {
            "id": prob["id"],
            "family": fam,
            "pure_lean": is_pure,
            "passed": solved,
            "steps_to_solve": steps_to_solve,
            "total_steps": total_steps,
            "total_gen_tokens": total_gen_tokens,
            "pure_tracked_axioms": pure_axioms,
            "winning_cmds": winning_cmds,
            "winning_snapshot": winning_snap,
        }
        if tier_info is not None:
            row["cost_tier"] = tier_info["tier"]
            row["exact_cost"] = tier_info["exact_cost"]
        outcomes.append(row)

    elapsed = time.perf_counter() - t0_all
    rep = summarize_budget_outcomes(outcomes, budgets=budgets, elapsed_s=elapsed, peak_vram_gb=0.0)
    rep["arm"] = f"random_mask_{backend}"
    if backend == "track_a":
        rep["per_cost_tier"] = _summarize_by_cost_tier(outcomes, budgets=budgets)
    return rep  # type: ignore[return-value]
