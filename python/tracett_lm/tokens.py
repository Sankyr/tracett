"""Canonical TraceTT v11 frozen 252-token 1-byte vocabulary constants.

Mirrors ``crates/tracett-core/src/vocab.rs`` (IDs 0..=251; 252..=255 spare).
Imported downward by ``model/``, ``data/``, ``train/``, ``search/``, ``eval/``, and ``workbench/``.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import tracett_core

# Framing & zone tokens
PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
Z2_ID: int = 3
Z3_ID: int = 4

# Punctuation / delimiters
LPAREN_ID: int = 5
RPAREN_ID: int = 6
LBRACK_ID: int = 7
RBRACK_ID: int = 8
LANGLE_ID: int = 9
RANGLE_ID: int = 10
COLON_ID: int = 11
ASSIGN_ID: int = 12
SEMI_ID: int = 13
NEWLINE_ID: int = 14

# Command opcodes
GOAL_ID: int = 15
FOCUS_ID: int = 16
INTRO_ID: int = 17
IND_ID: int = 18
RW_ID: int = 19
UNFOLD_ID: int = 20
STEP_ID: int = 21
TRY_ID: int = 22
EVAL_ID: int = 23
CALL_ID: int = 24
LEARN_ID: int = 25
BACK_ID: int = 26
QED_ID: int = 27
UNDERSCORE_ID: int = 28

# Kernel reply & error tokens
OK_ID: int = 29
RES_ID: int = 30
FAIL_ID: int = 31
WIT_ID: int = 32
BAN_ID: int = 33
E_TYPE_ID: int = 34
E_UNIF_ID: int = 35
E_TERM_ID: int = 36
E_TEST_ID: int = 37
E_CONF_ID: int = 38
E_FUEL_ID: int = 39
E_UNSUP_ID: int = 40

# Address bases & overflow sigils
SLOT0_ID: int = 65
CTX0_ID: int = 81
LOC0_ID: int = 97
HOLE0_ID: int = 105
LEMMA0_ID: int = 121
LEMMA15_ID: int = 136
NAT0_ID: int = 137
HEX0_ID: int = 153
SLOT_PLUS_ID: int = 170
CTX_PLUS_ID: int = 171
LOC_PLUS_ID: int = 172
HOLE_PLUS_ID: int = 173
LEMMA_PLUS_ID: int = 174

# Oracles
O_SMT_ID: int = 247
O_FUZZ_ID: int = 251

# Frozen 252-Token Vocabulary Table (mirrors crates/tracett-core/src/vocab.rs)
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


# ---------------------------------------------------------------------------
# Shared Command Predicates, Address Parsers, & NatLit Formatters
# ---------------------------------------------------------------------------

def is_lemma_token(tok: int) -> bool:
    """Return True iff `tok` is `L0..L15` or the `L+` overflow sigil."""
    return (LEMMA0_ID <= tok <= LEMMA15_ID) or tok == LEMMA_PLUS_ID


def is_diagnostic_cmd(cmd_tokens: Sequence[int]) -> bool:
    """Return True for diagnostic calls: `EVAL ...` or `CALL _ := O_FUZZ/O_SMT ...`."""
    if not cmd_tokens:
        return False
    if cmd_tokens[0] == EVAL_ID:
        return True
    if cmd_tokens[0] == CALL_ID and len(cmd_tokens) >= 2 and cmd_tokens[1] == UNDERSCORE_ID:
        return True
    return False


def is_mid_branch_lemma_cmd(cmd_tokens: Sequence[int]) -> bool:
    """Return True for `LEARN Lk ...` or `CALL Lk := ...`."""
    if not cmd_tokens:
        return False
    if cmd_tokens[0] == LEARN_ID:
        return True
    if cmd_tokens[0] == CALL_ID and len(cmd_tokens) >= 2 and is_lemma_token(cmd_tokens[1]):
        return True
    return False


def parse_addr_after(tokens: Sequence[int], start: int) -> tuple[str | None, int | None]:
    """Parse a Slot (`@k`) or Hole (`?h`) address starting at `tokens[start]`."""
    if start >= len(tokens):
        return None, None
    t = tokens[start]
    if SLOT0_ID <= t < SLOT0_ID + 16:
        return "slot", t - SLOT0_ID
    if HOLE0_ID <= t < HOLE0_ID + 16:
        return "hole", t - HOLE0_ID
    if t in (SLOT_PLUS_ID, HOLE_PLUS_ID):
        kind = "slot" if t == SLOT_PLUS_ID else "hole"
        if start + 1 < len(tokens) and tokens[start + 1] == LANGLE_ID:
            val = 0
            j = start + 2
            while j < len(tokens) and tokens[j] != RANGLE_ID:
                d = tokens[j] - HEX0_ID
                if 0 <= d < 16:
                    val = (val << 4) | d
                j += 1
            return kind, val
    return None, None


def fmt_nat_tok(n: int) -> str:
    """Format a non-negative integer as a canonical TraceTT v11 NatLit (`N0..N15` or `<HEX>`)."""
    if n < 0:
        raise ValueError(f"NatLit must be >= 0, got {n}")
    return f"N{n}" if n <= 15 else f"<{n:X}>"


def parse_nat_tok(tok: str) -> int:
    """Parse a canonical TraceTT v11 NatLit (`N0..N15` or `<HEX>`) into a non-negative int."""
    if tok.startswith("N"):
        return int(tok[1:])
    return int(tok[1:-1], 16)


# ---------------------------------------------------------------------------
# Shared Canonical Bitvector Formatters & Lightweight S-Expression Parsers
# ---------------------------------------------------------------------------

def fmt_bv_type(width: int, *, bool_for_i1: bool = False) -> str:
    """Format a TraceTT v11 bitvector type (`BV8/16/32/64`, `(BV <w>)`, or `Bool` for `i1`)."""
    if bool_for_i1 and width == 1:
        return "Bool"
    if width in (8, 16, 32, 64):
        return f"BV{width}"
    return f"(BV {fmt_nat_tok(width)})"


def fmt_bv_width_arg(width: int) -> str:
    """Format a TraceTT v11 bitvector width argument (`BV8/16/32/64` or NatLit)."""
    if width in (8, 16, 32, 64):
        return f"BV{width}"
    return fmt_nat_tok(width)


def fmt_bv_lit(width: int, val: int, *, bool_for_i1: bool = False) -> str:
    """Format an integer as a canonical TraceTT v11 bitvector literal `(bv <W> <NatLit>)`."""
    if bool_for_i1 and width == 1:
        return "true" if (val & 1) else "false"
    mask = (1 << width) - 1
    return f"(bv {fmt_bv_width_arg(width)} {fmt_nat_tok(val & mask)})"


def to_signed(val: int, width: int) -> int:
    """Interpret an unsigned `width`-bit integer `val` as a signed two's-complement Python int."""
    mask = (1 << width) - 1
    v = val & mask
    sign = 1 << (width - 1)
    return v - (1 << width) if (v & sign) else v


_SEXP_BASIC_RE = re.compile(r"\(|\)|<[^>]+>|[^\s()]+")
_SEXP_BRACKET_RE = re.compile(r"\(|\)|\[|\]|:=|;|<[^>]+>|[^\s()\[\];]+")


def parse_sexp_tokens(text: str, *, include_brackets: bool = False) -> list[Any]:
    """Parse canonical TraceTT v11 S-expression text into nested Python lists/strings."""
    lex_re = _SEXP_BRACKET_RE if include_brackets else _SEXP_BASIC_RE
    toks = lex_re.findall(text)
    stack: list[list[Any]] = [[]]
    for tok in toks:
        if tok == "(":
            node: list[Any] = []
            stack[-1].append(node)
            stack.append(node)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(tok)
    return stack[0]


def parse_sexp(text: str, *, include_brackets: bool = False) -> Any:
    """Parse a single S-expression (returning `""` on empty input, or the list if multiple roots)."""
    items = parse_sexp_tokens(text.strip(), include_brackets=include_brackets)
    if not items:
        return ""
    return items[0] if len(items) == 1 else items
