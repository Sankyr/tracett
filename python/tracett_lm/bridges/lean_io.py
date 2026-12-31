"""Live Lean 4 `.lean` File <-> TraceTT Track-B Bridge (Phase 7.4).

Provides:
  1. `lean_to_tracett(lean_source)`: Parses standard Mathlib-free Lean 4 `def` + `theorem`
     declarations into clean Zone-1 TraceTT v11 `setup_cmds` (`LEARN L0..` + `GOAL ?0 : ...`).
  2. `export_and_verify_lean_proof(setup_cmds, winning_cmds, theorem_name=...)`: Replays
     a solved TraceTT Track-B trace in `tracett_core.Session(backend="lean")`, extracts the
     kernel-checked proof & transitive axioms via `session.export_lean_proof()`, writes a
     standalone `.lean` file, and verifies it independently with the `lean` CLI (confirming
     exit code 0, zero `sorryAx`, and zero `TraceTT.smtAxiom`).
  3. `solve_lean_file_with_fallback(...)`: Implements the Exp 20 fallback-gated retrieval
     policy — ALWAYS runs clean Zone-1 Stage 1 first, and invokes `VerifiedLemmaBank`
     (`data/lemma_bank_v3.jsonl`) strictly as Stage-2 fallback on unsolved theorems (never
     unconditional turn-0 Zone-1 proof-term injection).
  4. `LIVE_LEAN_ROUNDTRIP_SUITE`: 16 Mathlib-free `.lean` files across `Prop`, `Nat`, `List`,
     `Bool`, `Int`, `miniF2F.Algebra`, and `StateSpace.Inv` for end-to-end CLI verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Callable, Sequence

import tracett_core

from tracett_lm.data.lemma_bank import VerifiedLemmaBank
from tracett_lm.session import make_session
from tracett_lm.tokens import fmt_nat_tok


# ============================================================================
# 1. Mathlib-Free Lean 4 Tokenizer & Recursive-Descent Parser -> TraceTT v11
# ============================================================================

@dataclass(frozen=True)
class ParsedLeanTheorem:
    name: str
    setup_cmds: list[str]
    raw_source: str


_LEAN_TOK_RE = re.compile(
    r"\s*(?:"
    r"--[^\n]*"
    r"|:=|=>|->|→|<->|↔|/\\|∧|\\/|∨|<=|≤|!=|≠|\+\+|::|&&|\|\||!|¬|∀|∃|λ|×"
    r"|\(|\)|\[|\]|:|,|\+|-|\*|/|%|=|<|>"
    r"|\.[A-Za-z0-9_]+"
    r"|[A-Za-z_][A-Za-z0-9_'.]*"
    r"|[0-9]+"
    r")"
)


def _tokenize_lean(expr: str) -> list[str]:
    toks: list[str] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _LEAN_TOK_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected token in Lean expression near: {expr[pos:pos + 30]!r}")
        tok = m.group(0).strip()
        pos = m.end()
        if tok and not tok.startswith("--"):
            toks.append(tok)
    return toks


def _format_nat_lit(n: int) -> str:
    return fmt_nat_tok(n)


def _format_int_lit(n: int) -> str:
    if n >= 0:
        return f"(int {fmt_nat_tok(n)})"
    return f"(int <{n}>)"


class _LeanExprParser:
    """Recursive-descent parser for Mathlib-free Lean 4 propositions and terms."""

    def __init__(
        self,
        tokens: list[str],
        env_names: list[str],
        env_types: list[str],
        defs_map: dict[str, str],
    ) -> None:
        self.toks = tokens
        self.pos = 0
        self.env_names = list(env_names)
        self.env_types = list(env_types)
        self.defs_map = dict(defs_map)

    def peek(self, offset: int = 0) -> str | None:
        idx = self.pos + offset
        return self.toks[idx] if idx < len(self.toks) else None

    def pop(self) -> str:
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def expect(self, expected: str) -> None:
        got = self.pop()
        if got != expected:
            raise ValueError(f"Expected {expected!r}, got {got!r}")

    def parse_expr(self, expected_ty: str | None = None) -> tuple[str, str]:
        return self.parse_quant_or_arrow(expected_ty)

    def _parse_binders(self) -> list[tuple[str, str]]:
        """Parse Lean binders like `(a b : Nat)` or `a b : Nat` up to `,`."""
        binders: list[tuple[str, str]] = []
        while self.peek() is not None and self.peek() not in (",", "=>"):
            if self.peek() == "(":
                self.pop()
                names: list[str] = []
                while self.peek() not in (":", ")", None):
                    names.append(self.pop())
                self.expect(":")
                ty_s, _ = self.parse_expr()
                self.expect(")")
                for nm in names:
                    binders.append((nm, ty_s))
            else:
                names = []
                while self.peek() not in (":", ",", "=>", None):
                    names.append(self.pop())
                if self.peek() == ":":
                    self.pop()
                    ty_s, _ = self.parse_expr()
                    for nm in names:
                        binders.append((nm, ty_s))
                else:
                    for nm in names:
                        binders.append((nm, "Nat"))
        return binders

    def parse_quant_or_arrow(self, expected_ty: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok in ("∀", "forall"):
            self.pop()
            binders = self._parse_binders()
            self.expect(",")
            saved_n = len(self.env_names)
            for nm, ty in binders:
                self.env_names.append(nm)
                self.env_types.append(ty)
            body, _ = self.parse_expr()
            del self.env_names[saved_n:]
            del self.env_types[saved_n:]
            out = body
            for _nm, ty in reversed(binders):
                out = f"(pi {ty} {out})"
            return out, "Prop"

        if tok in ("∃", "exists"):
            self.pop()
            binders = self._parse_binders()
            self.expect(",")
            saved_n = len(self.env_names)
            for nm, ty in binders:
                self.env_names.append(nm)
                self.env_types.append(ty)
            body, _ = self.parse_expr()
            del self.env_names[saved_n:]
            del self.env_types[saved_n:]
            out = body
            for _nm, ty in reversed(binders):
                out = f"(ex {ty} {out})"
            return out, "Prop"

        if tok in ("fun", "λ"):
            self.pop()
            binders = self._parse_binders()
            self.expect("=>")
            saved_n = len(self.env_names)
            for nm, ty in binders:
                self.env_names.append(nm)
                self.env_types.append(ty)
            body, body_ty = self.parse_expr()
            del self.env_names[saved_n:]
            del self.env_types[saved_n:]
            out = body
            out_ty = body_ty
            for _nm, ty in reversed(binders):
                out = f"(lam {ty} {out})"
                out_ty = f"(-> {ty} {out_ty})"
            return out, out_ty

        if tok == "if":
            self.pop()
            c_s, _ = self.parse_expr("Bool")
            self.expect("then")
            t_s, t_ty = self.parse_expr(expected_ty)
            self.expect("else")
            e_s, _ = self.parse_expr(t_ty)
            return f"(ite {c_s} {t_s} {e_s})", t_ty

        lhs, lhs_ty = self.parse_iff(expected_ty)
        if self.peek() in ("→", "->"):
            self.pop()
            rhs, rhs_ty = self.parse_quant_or_arrow(expected_ty)
            return f"(-> {lhs} {rhs})", "Prop" if rhs_ty == "Prop" else f"(-> {lhs} {rhs})"
        return lhs, lhs_ty

    def parse_iff(self, expected_ty: str | None = None) -> tuple[str, str]:
        lhs, lhs_ty = self.parse_or(expected_ty)
        while self.peek() in ("↔", "<->"):
            self.pop()
            rhs, _ = self.parse_or(expected_ty)
            lhs, lhs_ty = f"(Iff {lhs} {rhs})", "Prop"
        return lhs, lhs_ty

    def parse_or(self, expected_ty: str | None = None) -> tuple[str, str]:
        lhs, lhs_ty = self.parse_and(expected_ty)
        while self.peek() in ("∨", "\\/", "||"):
            op = self.pop()
            rhs, _ = self.parse_and(expected_ty)
            if op == "||" or lhs_ty == "Bool":
                lhs, lhs_ty = f"(bor {lhs} {rhs})", "Bool"
            else:
                lhs, lhs_ty = f"(Or {lhs} {rhs})", "Prop"
        return lhs, lhs_ty

    def parse_and(self, expected_ty: str | None = None) -> tuple[str, str]:
        lhs, lhs_ty = self.parse_cmp(expected_ty)
        while self.peek() in ("∧", "/\\", "&&"):
            op = self.pop()
            rhs, _ = self.parse_cmp(expected_ty)
            if op == "&&" or lhs_ty == "Bool":
                lhs, lhs_ty = f"(band {lhs} {rhs})", "Bool"
            else:
                lhs, lhs_ty = f"(And {lhs} {rhs})", "Prop"
        return lhs, lhs_ty

    def parse_cmp(self, expected_ty: str | None = None) -> tuple[str, str]:
        lhs, lhs_ty = self.parse_cons_append(expected_ty)
        tok = self.peek()
        if tok in ("=", "≠", "!=", "≤", "<=", "<"):
            op = self.pop()
            hint = lhs_ty if lhs_ty in ("Nat", "Int", "Bool") or lhs_ty.startswith("(List") else None
            rhs, rhs_ty = self.parse_cons_append(hint)
            # If LHS was an untyped literal and RHS is Int, promote LHS to Int
            if lhs_ty == "Nat" and rhs_ty == "Int" and lhs.startswith("N"):
                lhs = f"(int {lhs})"
            elif rhs_ty == "Nat" and lhs_ty == "Int" and rhs.startswith("N"):
                rhs = f"(int {rhs})"
            if op == "=":
                return f"(Eq _ {lhs} {rhs})", "Prop"
            if op in ("≠", "!="):
                return f"(Not (Eq _ {lhs} {rhs}))", "Prop"
            if op in ("≤", "<="):
                return f"(Le {lhs} {rhs})", "Prop"
            if op == "<":
                return f"(Lt {lhs} {rhs})", "Prop"
        return lhs, lhs_ty

    def parse_cons_append(self, expected_ty: str | None = None) -> tuple[str, str]:
        lhs, lhs_ty = self.parse_add_sub(expected_ty)
        if self.peek() == "::":
            self.pop()
            rhs, rhs_ty = self.parse_cons_append(expected_ty)
            return f"(cons _ {lhs} {rhs})", rhs_ty if rhs_ty.startswith("(List") else f"(List {lhs_ty})"
        while self.peek() == "++":
            self.pop()
            rhs, _ = self.parse_add_sub(expected_ty)
            lhs = f"(concat {lhs} {rhs})"
        return lhs, lhs_ty

    def parse_add_sub(self, expected_ty: str | None = None) -> tuple[str, str]:
        lhs, lhs_ty = self.parse_mul_div(expected_ty)
        while self.peek() in ("+", "-"):
            op = self.pop()
            hint = lhs_ty if lhs_ty in ("Nat", "Int") else expected_ty
            rhs, rhs_ty = self.parse_mul_div(hint)
            ty = "Int" if ("Int" in (lhs_ty, rhs_ty)) else (lhs_ty or "Nat")
            if ty == "Int":
                if lhs_ty == "Nat" and (lhs.startswith("N") or lhs.startswith("<")):
                    lhs = f"(int {lhs})"
                if rhs_ty == "Nat" and (rhs.startswith("N") or rhs.startswith("<")):
                    rhs = f"(int {rhs})"
            op_name = "add" if op == "+" else "sub"
            lhs, lhs_ty = f"({op_name} {lhs} {rhs})", ty
        return lhs, lhs_ty

    def parse_mul_div(self, expected_ty: str | None = None) -> tuple[str, str]:
        lhs, lhs_ty = self.parse_unary(expected_ty)
        while self.peek() in ("*", "/", "%"):
            op = self.pop()
            hint = lhs_ty if lhs_ty in ("Nat", "Int") else expected_ty
            rhs, rhs_ty = self.parse_unary(hint)
            ty = "Int" if ("Int" in (lhs_ty, rhs_ty)) else (lhs_ty or "Nat")
            if ty == "Int":
                if lhs_ty == "Nat" and (lhs.startswith("N") or lhs.startswith("<")):
                    lhs = f"(int {lhs})"
                if rhs_ty == "Nat" and (rhs.startswith("N") or rhs.startswith("<")):
                    rhs = f"(int {rhs})"
            op_name = {"*": "mul", "/": "div", "%": "mod"}[op]
            lhs, lhs_ty = f"({op_name} {lhs} {rhs})", ty
        return lhs, lhs_ty

    def parse_unary(self, expected_ty: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok in ("¬", "Not"):
            self.pop()
            arg, _ = self.parse_unary()
            return f"(Not {arg})", "Prop"
        if tok == "!":
            self.pop()
            arg, _ = self.parse_unary("Bool")
            return f"(bnot {arg})", "Bool"
        if tok == "-":
            self.pop()
            nxt = self.peek()
            if nxt is not None and nxt.isdigit():
                val = int(self.pop())
                return _format_int_lit(-val), "Int"
            arg, _ = self.parse_unary("Int")
            return f"(sub (int N0) {arg})", "Int"
        return self.parse_app(expected_ty)

    def _is_atom_start(self, tok: str | None) -> bool:
        if tok is None:
            return False
        if tok in ("(", "["):
            return True
        if tok in (
            ")", "]", ",", ":", ":=", "=>", "then", "else",
            "→", "->", "↔", "<->", "∧", "/\\", "∨", "\\/", "&&", "||",
            "=", "≠", "!=", "≤", "<=", "<", ">", "+", "-", "*", "/", "%", "++", "::",
        ) or tok.startswith("."):
            return False
        return True

    def parse_app(self, expected_ty: str | None = None) -> tuple[str, str]:
        head, head_ty = self.parse_atom(expected_ty)
        args: list[tuple[str, str]] = []
        while self._is_atom_start(self.peek()):
            args.append(self.parse_atom(None))
        if not args:
            return head, head_ty

        # Handle known Lean built-in heads cleanly
        if head == "List" and len(args) == 1:
            return f"(List {args[0][0]})", "Type"
        if head == "StepRel" and len(args) == 1:
            return f"(StepRel {args[0][0]})", "Type"
        if head in ("Nat.succ", "succ") and len(args) == 1:
            return f"(succ {args[0][0]})", "Nat"
        if head in ("Int.ofNat", "ipos") and len(args) == 1:
            return f"(ipos {args[0][0]})", "Int"
        if head in ("Int.negSucc", "ineg") and len(args) == 1:
            return f"(ineg {args[0][0]})", "Int"
        if head in ("List.length", "len") and len(args) == 1:
            return f"(len {args[0][0]})", "Nat"
        if head in ("List.map", "map") and len(args) == 2:
            return f"(map {args[0][0]} {args[1][0]})", "(List Nat)"
        if head in ("List.append", "concat") and len(args) == 2:
            return f"(concat {args[0][0]} {args[1][0]})", args[0][1]
        if head in ("Reach", "TraceTT.Reach") and len(args) == 3:
            return f"(Reach _ {args[0][0]} {args[1][0]} {args[2][0]})", "Prop"
        if head in ("Inv", "TraceTT.Inv") and len(args) == 3:
            return f"(Inv _ {args[0][0]} {args[1][0]} {args[2][0]})", "Prop"
        if head in ("And",) and len(args) == 2:
            return f"(And {args[0][0]} {args[1][0]})", "Prop"
        if head in ("Or",) and len(args) == 2:
            return f"(Or {args[0][0]} {args[1][0]})", "Prop"

        # Generic application
        out = "(" + " ".join([head] + [a[0] for a in args]) + ")"
        return out, head_ty

    def parse_atom(self, expected_ty: str | None = None) -> tuple[str, str]:
        expr, ety = self._parse_atom_core(expected_ty)
        while self.peek() is not None and str(self.peek()).startswith("."):
            proj = self.pop()[1:]
            if proj == "length":
                expr, ety = f"(len {expr})", "Nat"
            elif proj == "1":
                expr = f"(fst {expr})"
            elif proj == "2":
                expr = f"(snd {expr})"
            else:
                raise ValueError(f"Unsupported Lean dot projection .{proj}")
        return expr, ety

    def _parse_atom_core(self, expected_ty: str | None = None) -> tuple[str, str]:
        tok = self.pop()
        if tok == "(":
            # Check for type annotation `(0 : Int)`
            e, ety = self.parse_expr(expected_ty)
            if self.peek() == ":":
                self.pop()
                ann_ty, _ = self.parse_expr()
                self.expect(")")
                if ann_ty == "Int" and ety == "Nat" and (e.startswith("N") or e.startswith("<")):
                    return f"(int {e})", "Int"
                return e, ann_ty
            self.expect(")")
            return e, ety

        if tok == "[":
            if self.peek() == "]":
                self.pop()
                elem = "Nat"
                if expected_ty and expected_ty.startswith("(List ") and expected_ty.endswith(")"):
                    elem = expected_ty[len("(List "):-1]
                return f"(nil {elem})", f"(List {elem})"
            elems: list[tuple[str, str]] = []
            while True:
                elems.append(self.parse_expr(None))
                if self.peek() == ",":
                    self.pop()
                else:
                    break
            self.expect("]")
            elem_ty = elems[0][1] if elems else "Nat"
            acc = f"(nil {elem_ty})"
            for el_s, _ in reversed(elems):
                acc = f"(cons _ {el_s} {acc})"
            return acc, f"(List {elem_ty})"

        # Dot-projection syntax like `xs.length`
        if "." in tok and not tok.startswith(("Nat.", "Int.", "Bool.", "List.", "TraceTT.")):
            base_nm, field_nm = tok.split(".", 1)
            base_s, base_ty = self._resolve_ident(base_nm)
            if field_nm == "length":
                return f"(len {base_s})", "Nat"
            if field_nm == "1":
                return f"(fst {base_s})", base_ty
            if field_nm == "2":
                return f"(snd {base_s})", base_ty

        if tok.isdigit():
            val = int(tok)
            if expected_ty == "Int":
                return _format_int_lit(val), "Int"
            return _format_nat_lit(val), "Nat"

        if tok in ("true", "Bool.true"):
            return "true", "Bool"
        if tok in ("false", "Bool.false"):
            return "false", "Bool"
        if tok == "True":
            return "Top", "Prop"
        if tok == "False":
            return "Bot", "Prop"
        if tok in ("Nat", "Int", "Bool", "Prop"):
            return tok, "Type"
        if tok in ("List.nil",):
            elem = "Nat"
            if expected_ty and expected_ty.startswith("(List ") and expected_ty.endswith(")"):
                elem = expected_ty[len("(List "):-1]
            return f"(nil {elem})", f"(List {elem})"

        return self._resolve_ident(tok)

    def _resolve_ident(self, name: str) -> tuple[str, str]:
        # De Bruijn local binder lookup (innermost = ^0)
        for rev_idx, bound_name in enumerate(reversed(self.env_names)):
            if bound_name == name:
                ty = self.env_types[len(self.env_types) - 1 - rev_idx]
                return f"^{rev_idx}", ty
        if name in self.defs_map:
            return self.defs_map[name], "Prop"
        return name, "Prop"


def _parse_decl_binders(binder_text: str) -> list[tuple[str, str]]:
    s = binder_text.strip()
    if not s:
        return []
    toks = _tokenize_lean(s)
    p = _LeanExprParser(toks, [], [], {})
    out: list[tuple[str, str]] = []
    while p.peek() is not None:
        if p.peek() == "(":
            p.pop()
            names: list[str] = []
            while p.peek() not in (":", ")", None):
                names.append(p.pop())
            p.expect(":")
            ty_s, _ = p.parse_expr()
            p.expect(")")
            for nm in names:
                out.append((nm, ty_s))
        else:
            break
    return out


def _split_top_level_colon(text: str) -> tuple[str, str]:
    """Split `binders : body` at the first `:` at parenthesis depth 0 (ignoring `:=`)."""
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            if i + 1 < n and text[i + 1] == "=":
                i += 2
                continue
            return text[:i].strip(), text[i + 1 :].strip()
        i += 1
    raise ValueError(f"Missing top-level `:` in declaration: {text!r}")


def _split_top_level_assign(text: str) -> tuple[str, str]:
    """Split `lhs := rhs` at the first `:=` at parenthesis depth 0."""
    depth = 0
    i = 0
    n = len(text)
    while i < n - 1:
        ch = text[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == ":" and text[i + 1] == "=" and depth == 0:
            return text[:i].strip(), text[i + 2 :].strip()
        i += 1
    return text.strip(), ""


def lean_to_tracett(lean_source: str) -> ParsedLeanTheorem:
    """Parse a standard Mathlib-free Lean 4 `.lean` file into clean Zone-1 TraceTT v11 `setup_cmds`."""
    cleaned_lines: list[str] = []
    for line in lean_source.splitlines():
        s = re.sub(r"--.*$", "", line).strip()
        if not s or s.startswith(("import ", "open ", "set_option ", "namespace ", "end ")):
            continue
        cleaned_lines.append(s)

    # Split into top-level `def` / `theorem` / `lemma` declarations
    decls: list[tuple[str, str]] = []
    cur_kind: str | None = None
    cur_parts: list[str] = []
    for line in cleaned_lines:
        m_start = re.match(r"^(def|theorem|lemma)\s+(.*)$", line)
        if m_start:
            if cur_kind is not None:
                decls.append((cur_kind, " ".join(cur_parts)))
            cur_kind = m_start.group(1)
            cur_parts = [m_start.group(2)]
        elif cur_kind is not None:
            cur_parts.append(line)
    if cur_kind is not None:
        decls.append((cur_kind, " ".join(cur_parts)))

    setup_cmds: list[str] = []
    defs_map: dict[str, str] = {}
    lemma_idx = 0
    thm_name: str | None = None

    for kind, body in decls:
        m_nm = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*(.*)$", body, re.DOTALL)
        if not m_nm:
            raise ValueError(f"Malformed {kind} declaration: {body!r}")
        name, rest = m_nm.group(1).strip(), m_nm.group(2).strip()
        sig_part, val_part = _split_top_level_assign(rest)
        binder_str, ty_str = _split_top_level_colon(sig_part)
        binders = _parse_decl_binders(binder_str)
        env_names = [b[0] for b in binders]
        env_types = [b[1] for b in binders]

        if kind == "def":
            ret_ty_s, _ = _LeanExprParser(_tokenize_lean(ty_str), [], [], defs_map).parse_expr()
            val_s, _ = _LeanExprParser(_tokenize_lean(val_part), env_names, env_types, defs_map).parse_expr(ret_ty_s)
            full_ty = ret_ty_s
            full_val = val_s
            for _nm, ty in reversed(binders):
                full_ty = f"(-> {ty} {full_ty})"
                full_val = f"(lam {ty} {full_val})"
            lid = f"L{lemma_idx}"
            lemma_idx += 1
            defs_map[name] = lid
            setup_cmds.append(f"LEARN {lid} : {full_ty} := {full_val}")
        else:
            thm_name = name
            goal_s, _ = _LeanExprParser(_tokenize_lean(ty_str), env_names, env_types, defs_map).parse_expr("Prop")
            for _nm, ty in reversed(binders):
                goal_s = f"(pi {ty} {goal_s})"
            setup_cmds.append(f"GOAL ?0 : {goal_s}")

    if thm_name is None:
        raise ValueError("No `theorem` or `lemma` declaration found in Lean source")
    return ParsedLeanTheorem(name=thm_name, setup_cmds=setup_cmds, raw_source=lean_source)


# ============================================================================
# 2. Standalone `.lean` Proof Export & Independent `lean` CLI Verification
# ============================================================================

def export_and_verify_lean_proof(
    setup_cmds: Sequence[str],
    winning_cmds: Sequence[str],
    *,
    theorem_name: str = "tracett_exported_qed",
    timeout_s: float = 30.0,
    lean_bin: str | None = None,
) -> dict[str, Any]:
    """Replay a solved Track-B trace in Lean 4, export standalone `.lean`, and verify via `lean` CLI.

    Allows intermediate `FAIL` -> `BACK` -> `BAN` recovery turns inside `winning_cmds` (e.g. from
    Arm B search) as long as the replayed session reaches `QED` (`sess.succeeded == True`).
    """
    sess = make_session(
        list(setup_cmds),
        backend="lean",
        wit_policy="latest_1",
        max_turns=max(96, len(winning_cmds) + 16),
        non_mutating_cap=max(32, len(winning_cmds) + 16),
    )
    last_rep = ""
    for cmd in winning_cmds:
        last_rep = sess.step_str(cmd)
        if sess.succeeded:
            break
    if not sess.succeeded:
        return {
            "replayed_qed": False,
            "tracked_axiom_count": int(sess.tracked_axiom_count),
            "cli_verified": False,
            "zero_untrusted_axioms": False,
            "error": f"Session did not reach QED (last reply: {last_rep})",
        }

    rpc_axioms, lean_code = sess.export_lean_proof()
    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", theorem_name)
    lean_code = lean_code.replace("tracett_exported_qed", safe_name)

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
        has_sorry = ("sorryAx" in stdout) or ("sorryAx" in stderr) or ("sorryAx" in rpc_axioms)
        has_smt_ax = ("smtAxiom" in stdout) or ("smtAxiom" in stderr) or ("TraceTT.smtAxiom" in rpc_axioms)
        cli_axioms: list[str] = []
        m_ax = re.search(r"depends on axioms:\s*\[([^\]]*)\]", stdout, re.DOTALL)
        if m_ax:
            cli_axioms = [x.strip() for x in m_ax.group(1).split(",") if x.strip()]
        verified = (proc.returncode == 0) and (not has_sorry) and (not has_smt_ax) and (sess.tracked_axiom_count == 0)
        return {
            "replayed_qed": True,
            "tracked_axiom_count": int(sess.tracked_axiom_count),
            "rpc_axioms": list(rpc_axioms),
            "cli_axioms": cli_axioms,
            "cli_returncode": proc.returncode,
            "cli_elapsed_s": round(dt, 4),
            "cli_verified": verified,
            "zero_untrusted_axioms": (not has_sorry) and (not has_smt_ax) and (sess.tracked_axiom_count == 0),
            "lean_code": lean_code,
            "error": "" if verified else (stderr or stdout)[:400],
        }
    finally:
        tmp_path.unlink(missing_ok=True)


# ============================================================================
# 3. Fallback-Gated Two-Stage Solver (Clean Zone-1 FIRST -> Lemma Bank Stage 2)
# ============================================================================

def solve_lean_theorems_with_fallback(
    lean_items: list[dict[str, Any]],
    solver_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    *,
    lemma_bank: VerifiedLemmaBank | None = None,
    max_lemmas: int = 4,
    verify_cli: bool = True,
) -> dict[str, Any]:
    """Run clean Zone-1 solving FIRST (Stage 1), then fallback Stage-2 `VerifiedLemmaBank` ONLY on misses.

    Strictly obeys the Exp 20 rule: NEVER injects full-proof-term lemmas unconditionally on Turn 0.
    `solver_fn(problems)` must return a list of outcome dicts with at least
    `{"id", "passed", "winning_cmds", "tracked_axiom_count"}`.
    """
    # Parse `.lean` sources into clean Zone-1 TraceTT problems
    stage1_probs: list[dict[str, Any]] = []
    parsed_by_id: dict[str, ParsedLeanTheorem] = {}
    for item in lean_items:
        parsed = lean_to_tracett(item["lean_source"])
        parsed_by_id[item["id"]] = parsed
        stage1_probs.append(
            {
                "id": item["id"],
                "family": item["family"],
                "setup_cmds": parsed.setup_cmds,
            }
        )

    # Stage 1: Clean Zone-1 (ZERO injected lemmas)
    s1_outcomes = solver_fn(stage1_probs)
    s1_by_id = {o["id"]: o for o in s1_outcomes}

    # Stage 2: Fallback-gated VerifiedLemmaBank ONLY for theorems unsolved in Stage 1
    stage2_probs: list[dict[str, Any]] = []
    stage2_injected: dict[str, list[str]] = {}
    if lemma_bank is not None:
        for prob in stage1_probs:
            if s1_by_id[prob["id"]].get("passed", False):
                continue
            aug_setup, injected = lemma_bank.inject_lemmas_into_setup(
                prob["setup_cmds"], top_k=max_lemmas
            )
            if injected:
                stage2_probs.append(
                    {
                        "id": prob["id"],
                        "family": prob["family"],
                        "setup_cmds": aug_setup,
                    }
                )
                stage2_injected[prob["id"]] = [lem.name for _lname, lem, _sc in injected]

    s2_by_id: dict[str, dict[str, Any]] = {}
    if stage2_probs:
        for o in solver_fn(stage2_probs):
            s2_by_id[o["id"]] = o

    # Merge outcomes & run standalone `.lean` CLI verification on all solved theorems
    final_rows: list[dict[str, Any]] = []
    s1_pass = 0
    s2_gain = 0
    cli_pass = 0
    zero_ax_pass = 0

    for prob in stage1_probs:
        pid = prob["id"]
        o1 = s1_by_id[pid]
        if o1.get("passed", False):
            s1_pass += 1
            stage = "stage1_clean"
            active_setup = prob["setup_cmds"]
            win_cmds = o1.get("winning_cmds") or []
            injected_names: list[str] = []
        elif pid in s2_by_id and s2_by_id[pid].get("passed", False):
            s2_gain += 1
            stage = "stage2_lemma_bank"
            active_setup = next(p["setup_cmds"] for p in stage2_probs if p["id"] == pid)
            win_cmds = s2_by_id[pid].get("winning_cmds") or []
            injected_names = stage2_injected.get(pid, [])
        else:
            stage = "unsolved"
            active_setup = prob["setup_cmds"]
            win_cmds = []
            injected_names = stage2_injected.get(pid, [])

        cli_info: dict[str, Any] | None = None
        if stage != "unsolved" and verify_cli and win_cmds:
            cli_info = export_and_verify_lean_proof(
                active_setup,
                win_cmds,
                theorem_name=parsed_by_id[pid].name,
            )
            if cli_info.get("cli_verified"):
                cli_pass += 1
            if cli_info.get("zero_untrusted_axioms"):
                zero_ax_pass += 1

        final_rows.append(
            {
                "id": pid,
                "family": prob["family"],
                "theorem_name": parsed_by_id[pid].name,
                "passed": stage != "unsolved",
                "stage": stage,
                "injected_lemmas": injected_names,
                "setup_cmds": active_setup,
                "winning_cmds": win_cmds,
                "cli_verification": {k: v for k, v in cli_info.items() if k != "lean_code"} if cli_info else None,
            }
        )

    total = len(stage1_probs)
    total_solved = s1_pass + s2_gain
    return {
        "n_total": total,
        "stage1_clean_solved": s1_pass,
        "stage2_fallback_gain": s2_gain,
        "total_solved": total_solved,
        "cli_verified_solved": cli_pass,
        "zero_untrusted_axiom_solved": zero_ax_pass,
        "results": final_rows,
    }


# ============================================================================
# 4. Live Mathlib-Free `.lean` Round-Trip Verification Suite (16 Files)
# ============================================================================

LIVE_LEAN_ROUNDTRIP_SUITE: list[dict[str, Any]] = [
    # Prop (2)
    {
        "id": "LeanFile.Prop.modus_ponens",
        "family": "Init.Core.Prop",
        "lean_source": "theorem modus_ponens (P Q : Prop) : P → (P → Q) → Q := by sorry\n",
    },
    {
        "id": "LeanFile.Prop.and_comm",
        "family": "Init.Core.Prop",
        "lean_source": "theorem and_comm_live (P Q : Prop) : (P ∧ Q) → (Q ∧ P) := by sorry\n",
    },
    # Bool (2)
    {
        "id": "LeanFile.Bool.not_not",
        "family": "Init.Data.Bool",
        "lean_source": "theorem bool_not_not_live (b : Bool) : (!(!b)) = b := by sorry\n",
    },
    {
        "id": "LeanFile.Bool.and_true",
        "family": "Init.Data.Bool",
        "lean_source": "theorem bool_and_true_live (b : Bool) : (b && true) = b := by sorry\n",
    },
    # Nat (3)
    {
        "id": "LeanFile.Nat.add_zero",
        "family": "Init.Data.Nat",
        "lean_source": "theorem nat_add_zero_live (n : Nat) : n + 0 = n := by sorry\n",
    },
    {
        "id": "LeanFile.Nat.add_assoc",
        "family": "Init.Data.Nat",
        "lean_source": "theorem nat_add_assoc_live (a b c : Nat) : (a + b) + c = a + (b + c) := by sorry\n",
    },
    {
        "id": "LeanFile.Nat.mul_zero",
        "family": "Init.Data.Nat",
        "lean_source": "theorem nat_mul_zero_live (n : Nat) : n * 0 = 0 := by sorry\n",
    },
    # List (3)
    {
        "id": "LeanFile.List.append_nil",
        "family": "Init.Data.List",
        "lean_source": "theorem list_append_nil_live (xs : List Nat) : xs ++ [] = xs := by sorry\n",
    },
    {
        "id": "LeanFile.List.append_assoc",
        "family": "Init.Data.List",
        "lean_source": "theorem list_append_assoc_live (xs ys zs : List Nat) : (xs ++ ys) ++ zs = xs ++ (ys ++ zs) := by sorry\n",
    },
    {
        "id": "LeanFile.List.length_append",
        "family": "Init.Data.List",
        "lean_source": "theorem list_length_append_live (xs ys : List Nat) : (xs ++ ys).length = xs.length + ys.length := by sorry\n",
    },
    # Int pure (2)
    {
        "id": "LeanFile.Int.ofNat_inj",
        "family": "Init.Data.Int",
        "lean_source": "theorem int_ofNat_inj_live (a b : Nat) : Int.ofNat a = Int.ofNat b → a = b := by sorry\n",
    },
    {
        "id": "LeanFile.Int.ofNat_ne_negSucc",
        "family": "Init.Data.Int",
        "lean_source": "theorem int_ofNat_ne_negSucc_live (a b : Nat) : Int.ofNat a ≠ Int.negSucc b := by sorry\n",
    },
    # Zero-axiom O_SMT Algebra (`omega` / `grind`, 2)
    {
        "id": "LeanFile.Algebra.int_add_comm",
        "family": "miniF2F.Algebra",
        "lean_source": "theorem int_add_comm_live (a b : Int) : a + b = b + a := by sorry\n",
    },
    {
        "id": "LeanFile.Algebra.int_am_gm_2xy",
        "family": "miniF2F.Algebra",
        "lean_source": "theorem int_am_gm_2xy_live (x y : Int) : 2 * (x * y) ≤ x * x + y * y := by sorry\n",
    },
    # Zero-axiom StateSpace.Inv (`omega`, 2)
    {
        "id": "LeanFile.StateSpace.inc_nonneg",
        "family": "StateSpace.Inv",
        "lean_source": (
            "def inc_step : StepRel Int := fun (a : Int) (b : Int) => b = a + 1\n"
            "theorem inc_nonneg_live : Inv inc_step (0 : Int) (fun (s : Int) => (0 : Int) ≤ s) := by sorry\n"
        ),
    },
    {
        "id": "LeanFile.StateSpace.window_0_8",
        "family": "StateSpace.Inv",
        "lean_source": (
            "def win_step : StepRel Int := fun (a : Int) (b : Int) => (a < 8 ∧ b = a + 1) ∨ b = 0\n"
            "theorem win_0_8_live : Inv win_step (0 : Int) (fun (s : Int) => (0 : Int) ≤ s ∧ s ≤ 8) := by sorry\n"
        ),
    },
]
