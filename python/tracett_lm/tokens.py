"""Canonical TraceTT v11 frozen 252-token 1-byte vocabulary constants.

Mirrors ``crates/tracett-core/src/vocab.rs`` (IDs 0..=251; 252..=255 spare).
Imported downward by ``model/``, ``data/``, ``train/``, ``search/``, ``eval/``, and ``workbench/``.
"""

from __future__ import annotations

from typing import Any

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
NAT0_ID: int = 137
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
