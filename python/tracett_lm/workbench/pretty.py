"""General TraceTT v11 S-Expression Parser, Pretty-Printer, & 3-Zone Snapshot Parser."""

from __future__ import annotations

import re
from typing import Any

import tracett_core

from tracett_lm.tokens import (
    BAN_ID,
    BOS_ID,
    EOS_ID,
    FAIL_ID,
    NEWLINE_ID,
    PAD_ID,
    Z2_ID,
    Z3_ID,
)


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
