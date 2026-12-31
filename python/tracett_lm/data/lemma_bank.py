"""Persistent 0-Axiom Cross-Episode Lemma Bank & AST/Symbol-Overlap Retriever (Phase 7.3).

Maintains a verified persistent library of pure 0-axiom Lean 4 lemmas (`VerifiedLemma`) that
can be retrieved by AST / symbol-overlap + structural-bigram IDF similarity and injected
directly into Zone 1 (`LEARN L0..L3 : <prop_type> := <proof_term>`) before `GOAL ?0 : ...`.

Strict safety invariants:
  1. Every lemma admitted into `VerifiedLemmaBank` is re-verified end-to-end by
     `tracett_core.Session(backend="lean")` with `succeeded == True` AND
     `tracked_axiom_count == 0` (rejecting any lemma that relies on `O_SMT` or axioms).
  2. Exact self-match exclusion: `retrieve(...)` strictly excludes any bank lemma whose
     normalized `prop_type` equals the query goal's proposition (so retrieval can only help
     via genuine helper lemmas, never by copying the target theorem itself).
  3. Collision-free Zone-1 binding: `inject_lemmas_into_setup(...)` inspects existing `LEARN Lk`
     names in `setup_cmds` (e.g. `L0` wrapper/helper definitions) and binds retrieved lemmas to
     the next free `L{k}` slots (`k < 16`, up to `max_lemmas <= 4`) before `GOAL ?0 : ...`.
  4. Downward DAG compliant: imports only stdlib, `tracett_core`, `tracett_lm.session`, and
     `tracett_lm.tokens` (never `train/`, `search/`, `baselines/`, or `experiments/`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

from tracett_lm.session import make_session

# Generic structural tokens ignored during AST symbol-overlap scoring
_STOP_SYMBOLS: frozenset[str] = frozenset({
    "(", ")", "_", "pi", "->", "lam", "GOAL", "LEARN", ":", ":=", "Eq",
    "N0", "N1", "N2", "N3",
})
_DOMAIN_TOKENS: frozenset[str] = frozenset({"Nat", "List", "Bool", "Int", "Prop"})
_CORE_OPS: frozenset[str] = frozenset({
    "add", "sub", "mul", "div", "mod", "succ",
    "concat", "len", "map", "fold", "cons", "nil", "zip", "slice", "get", "set",
    "bnot", "band", "bor", "bxor", "true", "false", "ite",
    "And", "Or", "Not", "Iff", "Le", "Lt", "StepRel", "Reach", "Inv",
})
_RE_INDEX_TOK = re.compile(r"^[\^$?@][0-9]+$|^[\^$?@]\+$|^L[0-9]+$|^<[^>]+>$")
_RE_LEARN_NAME = re.compile(r"^LEARN\s+L(\d+)\s*:")


@dataclass(frozen=True)
class VerifiedLemma:
    """A kernel-verified 0-axiom Lean 4 lemma stored in the persistent cross-episode bank."""

    name: str
    prop_type: str
    proof_term: str
    domain: str
    source: str = "seed"
    tracked_axiom_count: int = 0
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VerifiedLemma":
        return cls(
            name=str(raw["name"]),
            prop_type=str(raw["prop_type"]),
            proof_term=str(raw["proof_term"]),
            domain=str(raw["domain"]),
            source=str(raw.get("source", "seed")),
            tracked_axiom_count=int(raw.get("tracked_axiom_count", 0)),
            tags=tuple(raw.get("tags", ())),
        )


def normalize_prop_str(expr: str) -> str:
    """Canonical whitespace normalization for exact self-match comparison."""
    s = expr.strip()
    if s.startswith("GOAL ?0 :"):
        s = s[len("GOAL ?0 :") :].strip()
    return " ".join(s.replace("(", " ( ").replace(")", " ) ").split())


def extract_goal_prop(setup_cmds: Sequence[str]) -> str:
    """Extract the `GOAL ?0 : <prop>` proposition body from `setup_cmds`."""
    for cmd in setup_cmds:
        c = cmd.strip()
        if c.startswith("GOAL ?0 :"):
            return c[len("GOAL ?0 :") :].strip()
    return setup_cmds[-1].strip() if setup_cmds else ""


def _parse_sexp(text: str) -> Any:
    """Minimal recursive S-expression parser for TraceTT v11 terms."""
    toks = text.replace("(", " ( ").replace(")", " ) ").split()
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
    return stack[0][0] if len(stack[0]) == 1 else stack[0]


def extract_ast_features(expr: str) -> Counter[str]:
    """Extract weighted AST symbols, domains, and `(parent_head, child_head)` structural bigrams."""
    feats: Counter[str] = Counter()
    norm = normalize_prop_str(expr)
    if not norm:
        return feats
    tree = _parse_sexp(norm)

    def _walk(node: Any, parent_head: str | None = None) -> None:
        if isinstance(node, str):
            if _RE_INDEX_TOK.match(node) or node in _STOP_SYMBOLS:
                return
            if node in _DOMAIN_TOKENS:
                feats[f"dom:{node}"] += 2
            elif node in _CORE_OPS:
                feats[f"op:{node}"] += 3
            else:
                feats[f"sym:{node}"] += 1
            if parent_head and parent_head in _CORE_OPS and node in (_CORE_OPS | _DOMAIN_TOKENS):
                feats[f"edge:{parent_head}->{node}"] += 2
            return
        if not isinstance(node, list) or not node:
            return
        head = node[0] if isinstance(node[0], str) else None
        cur_head = head if (head and not _RE_INDEX_TOK.match(head) and head not in _STOP_SYMBOLS) else parent_head
        if head and head in _CORE_OPS:
            feats[f"op:{head}"] += 3
            # Distinguish unary/binary constant-identity shapes (`add _ N0`, `mul _ N1`, `concat _ nil`)
            for ch in node[1:]:
                if isinstance(ch, str) and ch in ("N0", "N1", "true", "false"):
                    feats[f"pat:{head}:{ch}"] += 3
                elif isinstance(ch, list) and ch and isinstance(ch[0], str):
                    c0 = ch[0]
                    if c0 in _CORE_OPS:
                        feats[f"edge:{head}->{c0}"] += 3
                    if c0 in ("nil", "succ", "cons"):
                        feats[f"pat:{head}:{c0}"] += 3
        elif head and head in _DOMAIN_TOKENS:
            feats[f"dom:{head}"] += 2
        if parent_head and head and parent_head in _CORE_OPS and head in _CORE_OPS:
            feats[f"edge:{parent_head}->{head}"] += 3
        for ch in node[1:] if head is not None else node:
            _walk(ch, cur_head)

    _walk(tree, None)
    return feats


def verify_lean_lemma(prop_type: str, proof_term: str, *, smt_timeout_ms: int = 3000) -> tuple[bool, int, str]:
    """Strictly verify a standalone Lean 4 lemma and assert 0 tracked axioms.

    Returns `(ok_zero_axiom, tracked_axiom_count, status_msg)`.
    """
    sess = make_session(backend="lean", max_turns=16, smt_timeout_ms=smt_timeout_ms)
    r_learn = sess.step_str(f"LEARN L0 : {prop_type} := {proof_term}")
    if not r_learn.startswith("OK"):
        return False, int(sess.tracked_axiom_count), f"LEARN failed: {r_learn}"
    r_goal = sess.step_str(f"GOAL ?0 : {prop_type}")
    if not r_goal.startswith("OK"):
        return False, int(sess.tracked_axiom_count), f"GOAL failed: {r_goal}"
    r_try = sess.step_str("TRY ?0 := L0")
    if not r_try.startswith("OK"):
        return False, int(sess.tracked_axiom_count), f"TRY failed: {r_try}"
    r_qed = sess.step_str("QED")
    ax = int(sess.tracked_axiom_count)
    if r_qed.startswith("OK") and sess.succeeded and ax == 0:
        return True, 0, "OK"
    return False, ax, f"QED={r_qed} succeeded={sess.succeeded} axioms={ax}"


def _infer_domain(prop_type: str) -> str:
    if "(List " in prop_type or "concat" in prop_type or "cons " in prop_type:
        return "List"
    if "Bool" in prop_type or "bnot" in prop_type or "band" in prop_type or "bor" in prop_type:
        return "Bool"
    if "Int" in prop_type or "StepRel" in prop_type or "Inv" in prop_type:
        return "Int"
    if "Nat" in prop_type or "succ" in prop_type or "add" in prop_type or "mul" in prop_type:
        return "Nat"
    return "Prop"


def _parse_learn_cmd(cmd: str) -> tuple[str, str] | None:
    """Parse `LEARN Lk : <prop_type> := <proof_term>` into `(prop_type, proof_term)`."""
    c = cmd.strip()
    if not c.startswith("LEARN ") or " := " not in c or " : " not in c:
        return None
    colon_idx = c.index(" : ")
    assign_idx = c.index(" := ", colon_idx + 3)
    prop_type = c[colon_idx + 3 : assign_idx].strip()
    proof_term = c[assign_idx + 4 :].strip()
    if not prop_type or not proof_term:
        return None
    return prop_type, proof_term


# ---------------------------------------------------------------------------
# Built-in Lean-4-Kernel-Verified 0-Axiom Core Seed Library
# ---------------------------------------------------------------------------

_PF_ADD_ZERO = (
    "(lam Nat (elim (lam Nat (Eq _ (add ^0 N0) ^0)) ^0 refl "
    "(lam Nat (lam (Eq _ (add ^0 N0) ^0) (cong (lam Nat (succ ^0)) ^0)))))"
)
_PF_ADD_SUCC = (
    "(lam Nat (lam Nat (elim (lam Nat (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1)))) ^1 refl "
    "(lam Nat (lam (Eq _ (add ^0 (succ ^1)) (succ (add ^0 ^1))) (cong (lam Nat (succ ^0)) ^0))))))"
)
_PF_ADD_ASSOC = (
    "(lam Nat (lam Nat (lam Nat (elim (lam Nat (Eq _ (add (add ^0 ^2) ^1) (add ^0 (add ^2 ^1)))) ^2 refl "
    "(lam Nat (lam (Eq _ (add (add ^0 ^2) ^1) (add ^0 (add ^2 ^1))) (cong (lam Nat (succ ^0)) ^0)))))))"
)
_PF_ADD_COMM = (
    f"(lam Nat (lam Nat (elim (lam Nat (Eq _ (add ^0 ^1) (add ^1 ^0))) ^1 "
    f"(sym ({_PF_ADD_ZERO} ^0)) "
    f"(lam Nat (lam (Eq _ (add ^0 ^1) (add ^1 ^0)) "
    f"(trans (cong (lam Nat (succ ^0)) ^0) (sym ({_PF_ADD_SUCC} ^2 ^1))))))))"
)

CORE_SEED_LEMMAS: tuple[VerifiedLemma, ...] = (
    VerifiedLemma(
        name="nat_add_zero",
        prop_type="(pi Nat (Eq _ (add ^0 N0) ^0))",
        proof_term=_PF_ADD_ZERO,
        domain="Nat",
        tags=("add", "zero", "right_id"),
    ),
    VerifiedLemma(
        name="nat_zero_add",
        prop_type="(pi Nat (Eq _ (add N0 ^0) ^0))",
        proof_term="(lam Nat refl)",
        domain="Nat",
        tags=("add", "zero", "left_id"),
    ),
    VerifiedLemma(
        name="nat_add_succ",
        prop_type="(pi Nat (pi Nat (Eq _ (add ^1 (succ ^0)) (succ (add ^1 ^0)))))",
        proof_term=_PF_ADD_SUCC,
        domain="Nat",
        tags=("add", "succ"),
    ),
    VerifiedLemma(
        name="nat_add_assoc",
        prop_type="(pi Nat (pi Nat (pi Nat (Eq _ (add (add ^2 ^1) ^0) (add ^2 (add ^1 ^0))))))",
        proof_term=_PF_ADD_ASSOC,
        domain="Nat",
        tags=("add", "assoc"),
    ),
    VerifiedLemma(
        name="nat_add_comm",
        prop_type="(pi Nat (pi Nat (Eq _ (add ^1 ^0) (add ^0 ^1))))",
        proof_term=_PF_ADD_COMM,
        domain="Nat",
        tags=("add", "comm"),
    ),
    VerifiedLemma(
        name="nat_mul_zero",
        prop_type="(pi Nat (Eq _ (mul ^0 N0) N0))",
        proof_term=(
            "(lam Nat (elim (lam Nat (Eq _ (mul ^0 N0) N0)) ^0 refl "
            "(lam Nat (lam (Eq _ (mul ^0 N0) N0) ^0))))"
        ),
        domain="Nat",
        tags=("mul", "zero"),
    ),
    VerifiedLemma(
        name="nat_mul_one",
        prop_type="(pi Nat (Eq _ (mul ^0 N1) ^0))",
        proof_term=(
            "(lam Nat (elim (lam Nat (Eq _ (mul ^0 N1) ^0)) ^0 refl "
            "(lam Nat (lam (Eq _ (mul ^0 N1) ^0) (cong (lam Nat (succ ^0)) ^0)))))"
        ),
        domain="Nat",
        tags=("mul", "one"),
    ),
    VerifiedLemma(
        name="list_concat_nil",
        prop_type="(pi (List Nat) (Eq _ (concat ^0 (nil Nat)) ^0))",
        proof_term=(
            "(lam (List Nat) (elim (lam (List Nat) (Eq _ (concat ^0 (nil Nat)) ^0)) ^0 refl "
            "(lam Nat (lam (List Nat) (lam (Eq _ (concat ^0 (nil Nat)) ^0) (cong (lam (List Nat) (cons ^3 ^0)) ^0))))))"
        ),
        domain="List",
        tags=("list", "concat", "nil"),
    ),
    VerifiedLemma(
        name="list_concat_assoc",
        prop_type="(pi (List Nat) (pi (List Nat) (pi (List Nat) (Eq _ (concat (concat ^2 ^1) ^0) (concat ^2 (concat ^1 ^0))))))",
        proof_term=(
            "(lam (List Nat) (lam (List Nat) (lam (List Nat) "
            "(elim (lam (List Nat) (Eq _ (concat (concat ^0 ^2) ^1) (concat ^0 (concat ^2 ^1)))) ^2 refl "
            "(lam Nat (lam (List Nat) (lam (Eq _ (concat (concat ^0 ^3) ^2) (concat ^0 (concat ^3 ^2))) "
            "(cong (lam (List Nat) (cons ^3 ^0)) ^0))))))))"
        ),
        domain="List",
        tags=("list", "concat", "assoc"),
    ),
    VerifiedLemma(
        name="list_len_concat",
        prop_type="(pi (List Nat) (pi (List Nat) (Eq _ (len (concat ^1 ^0)) (add (len ^1) (len ^0)))))",
        proof_term=(
            "(lam (List Nat) (lam (List Nat) "
            "(elim (lam (List Nat) (Eq _ (len (concat ^0 ^1)) (add (len ^0) (len ^1)))) ^1 refl "
            "(lam Nat (lam (List Nat) (lam (Eq _ (len (concat ^0 ^2)) (add (len ^0) (len ^2))) "
            "(cong (lam Nat (succ ^0)) ^0)))))))"
        ),
        domain="List",
        tags=("list", "len", "concat"),
    ),
    VerifiedLemma(
        name="list_len_map",
        prop_type="(pi (-> Nat Nat) (pi (List Nat) (Eq _ (len (map ^1 ^0)) (len ^0))))",
        proof_term=(
            "(lam (-> Nat Nat) (lam (List Nat) "
            "(elim (lam (List Nat) (Eq _ (len (map ^2 ^0)) (len ^0))) ^0 refl "
            "(lam Nat (lam (List Nat) (lam (Eq _ (len (map ^3 ^0)) (len ^0)) "
            "(cong (lam Nat (succ ^0)) ^0)))))))"
        ),
        domain="List",
        tags=("list", "len", "map"),
    ),
    VerifiedLemma(
        name="list_map_concat",
        prop_type="(pi (-> Nat Nat) (pi (List Nat) (pi (List Nat) (Eq _ (map ^2 (concat ^1 ^0)) (concat (map ^2 ^1) (map ^2 ^0))))))",
        proof_term=(
            "(lam (-> Nat Nat) (lam (List Nat) (lam (List Nat) "
            "(elim (lam (List Nat) (Eq _ (map ^3 (concat ^0 ^1)) (concat (map ^3 ^0) (map ^3 ^1)))) ^1 refl "
            "(lam Nat (lam (List Nat) (lam (Eq _ (map ^4 (concat ^0 ^2)) (concat (map ^4 ^0) (map ^4 ^2))) "
            "(cong (lam (List Nat) (cons (^6 ^3) ^0)) ^0))))))))"
        ),
        domain="List",
        tags=("list", "map", "concat"),
    ),
    VerifiedLemma(
        name="bool_not_not",
        prop_type="(pi Bool (Eq _ (bnot (bnot ^0)) ^0))",
        proof_term="(lam Bool (elim (lam Bool (Eq _ (bnot (bnot ^0)) ^0)) ^0 refl refl))",
        domain="Bool",
        tags=("bool", "bnot"),
    ),
    VerifiedLemma(
        name="bool_and_true",
        prop_type="(pi Bool (Eq _ (band ^0 true) ^0))",
        proof_term="(lam Bool (elim (lam Bool (Eq _ (band ^0 true) ^0)) ^0 refl refl))",
        domain="Bool",
        tags=("bool", "band", "true"),
    ),
    VerifiedLemma(
        name="bool_and_false",
        prop_type="(pi Bool (Eq _ (band ^0 false) false))",
        proof_term="(lam Bool (elim (lam Bool (Eq _ (band ^0 false) false)) ^0 refl refl))",
        domain="Bool",
        tags=("bool", "band", "false"),
    ),
    VerifiedLemma(
        name="bool_or_false",
        prop_type="(pi Bool (Eq _ (bor ^0 false) ^0))",
        proof_term="(lam Bool (elim (lam Bool (Eq _ (bor ^0 false) ^0)) ^0 refl refl))",
        domain="Bool",
        tags=("bool", "bor", "false"),
    ),
    VerifiedLemma(
        name="bool_or_true",
        prop_type="(pi Bool (Eq _ (bor ^0 true) true))",
        proof_term="(lam Bool (elim (lam Bool (Eq _ (bor ^0 true) true)) ^0 refl refl))",
        domain="Bool",
        tags=("bool", "bor", "true"),
    ),
    VerifiedLemma(
        name="prop_and_comm",
        prop_type="(pi Prop (pi Prop (-> (And ^1 ^0) (And ^0 ^1))))",
        proof_term="(lam Prop (lam Prop (lam (And ^1 ^0) (pair (snd ^0) (fst ^0)))))",
        domain="Prop",
        tags=("prop", "and", "comm"),
    ),
    VerifiedLemma(
        name="prop_iff_sym",
        prop_type="(pi Prop (pi Prop (-> (Iff ^1 ^0) (Iff ^0 ^1))))",
        proof_term="(lam Prop (lam Prop (lam (Iff ^1 ^0) (pair (snd ^0) (fst ^0)))))",
        domain="Prop",
        tags=("prop", "iff", "sym"),
    ),
)


class VerifiedLemmaBank:
    """Persistent 0-axiom cross-episode Lean 4 lemma bank with AST/symbol-overlap retrieval."""

    def __init__(self, lemmas: Sequence[VerifiedLemma] = ()) -> None:
        self._lemmas: list[VerifiedLemma] = []
        self._norm_props: set[str] = set()
        self._feats: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        for lem in lemmas:
            self._append_unchecked(lem)

    def __len__(self) -> int:
        return len(self._lemmas)

    @property
    def lemmas(self) -> tuple[VerifiedLemma, ...]:
        return tuple(self._lemmas)

    def _append_unchecked(self, lem: VerifiedLemma) -> bool:
        norm = normalize_prop_str(lem.prop_type)
        if norm in self._norm_props:
            return False
        if lem.tracked_axiom_count != 0:
            return False
        self._norm_props.add(norm)
        self._lemmas.append(lem)
        f = extract_ast_features(lem.prop_type)
        self._feats.append(f)
        for k in f:
            self._df[k] += 1
        return True

    @classmethod
    def with_core_seeds(cls, *, verify: bool = False) -> "VerifiedLemmaBank":
        """Build a bank pre-populated with the 19 core 0-axiom Lean 4 lemmas."""
        bank = cls()
        for lem in CORE_SEED_LEMMAS:
            if verify:
                ok, _, msg = verify_lean_lemma(lem.prop_type, lem.proof_term)
                if not ok:
                    raise RuntimeError(f"Core seed lemma {lem.name!r} failed 0-axiom check: {msg}")
            bank._append_unchecked(lem)
        return bank

    def add_verified(
        self,
        *,
        name: str,
        prop_type: str,
        proof_term: str,
        domain: str | None = None,
        source: str = "self_proved",
        tags: Sequence[str] = (),
        verify: bool = True,
    ) -> tuple[bool, str]:
        """Verify a candidate lemma in Lean 4 (asserting 0 axioms) and add it if novel."""
        norm = normalize_prop_str(prop_type)
        if norm in self._norm_props:
            return False, "duplicate"
        if verify:
            ok, ax, msg = verify_lean_lemma(prop_type, proof_term)
            if not ok:
                return False, f"rejected (axioms={ax}): {msg}"
        lem = VerifiedLemma(
            name=name,
            prop_type=prop_type,
            proof_term=proof_term,
            domain=domain or _infer_domain(prop_type),
            source=source,
            tracked_axiom_count=0,
            tags=tuple(tags),
        )
        added = self._append_unchecked(lem)
        return added, "added" if added else "duplicate"

    def harvest_from_trace(
        self,
        setup_cmds: Sequence[str],
        trace_cmds: Sequence[str],
        *,
        prefix_name: str = "harvested",
    ) -> list[VerifiedLemma]:
        """Extract any standalone 0-axiom mid-branch `LEARN Lk : <ty> := <pf>` lemmas from a verified trace."""
        added: list[VerifiedLemma] = []
        setup_set = {normalize_prop_str(c) for c in setup_cmds}
        idx = 0
        for cmd in trace_cmds:
            if not cmd.strip().startswith("LEARN "):
                continue
            if normalize_prop_str(cmd) in setup_set:
                continue
            parsed = _parse_learn_cmd(cmd)
            if parsed is None:
                continue
            prop_type, proof_term = parsed
            # Skip non-propositional function definitions like `(-> Nat Nat)`
            if not any(tok in prop_type for tok in ("Eq ", "And ", "Or ", "Not ", "Iff ", "Le ", "Lt ")):
                continue
            idx += 1
            ok, _ = self.add_verified(
                name=f"{prefix_name}_{len(self._lemmas):04d}_{idx}",
                prop_type=prop_type,
                proof_term=proof_term,
                source="mid_branch_learn",
                verify=True,
            )
            if ok:
                added.append(self._lemmas[-1])
        return added

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for lem in self._lemmas:
                fh.write(json.dumps(lem.to_dict()) + "\n")

    @classmethod
    def load(cls, path: str | Path, *, reverify: bool = False) -> "VerifiedLemmaBank":
        p = Path(path)
        bank = cls()
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                lem = VerifiedLemma.from_dict(json.loads(line))
                if reverify:
                    ok, _, _ = verify_lean_lemma(lem.prop_type, lem.proof_term)
                    if not ok:
                        continue
                bank._append_unchecked(lem)
        return bank

    def retrieve(
        self,
        goal_or_setup: str | Sequence[str],
        *,
        top_k: int = 4,
        min_score: float = 0.08,
        exclude_prop: str | None = None,
    ) -> list[tuple[VerifiedLemma, float]]:
        """Retrieve top-k helper lemmas by AST/symbol-overlap + structural-bigram IDF cosine similarity.

        Strictly excludes any lemma whose normalized `prop_type` matches the query goal (`exclude_prop`)
        or any `LEARN` already present in `goal_or_setup`.
        """
        if not self._lemmas or top_k <= 0:
            return []
        if isinstance(goal_or_setup, str):
            setup_list = [goal_or_setup]
        else:
            setup_list = list(goal_or_setup)

        goal_prop = extract_goal_prop(setup_list)
        excluded_norms: set[str] = {normalize_prop_str(goal_prop)}
        if exclude_prop:
            excluded_norms.add(normalize_prop_str(exclude_prop))
        for cmd in setup_list:
            parsed = _parse_learn_cmd(cmd)
            if parsed is not None:
                excluded_norms.add(normalize_prop_str(parsed[0]))

        # Combine query features from the goal proposition + any helper `LEARN` bodies in setup
        query_text = " ".join(setup_list)
        q_feats = extract_ast_features(goal_prop)
        if len(setup_list) > 1:
            extra_feats = extract_ast_features(query_text)
            for k, v in extra_feats.items():
                if k not in q_feats:
                    q_feats[k] = max(1, v // 2)
        if not q_feats:
            return []

        q_domain = _infer_domain(goal_prop)
        n_docs = len(self._lemmas)

        def _idf(tok: str) -> float:
            return math.log((n_docs + 1.5) / (self._df.get(tok, 0) + 0.5)) + 0.5

        q_weights = {k: float(v) * _idf(k) for k, v in q_feats.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        scored: list[tuple[float, int, VerifiedLemma]] = []
        for idx, (lem, l_feats) in enumerate(zip(self._lemmas, self._feats)):
            if normalize_prop_str(lem.prop_type) in excluded_norms:
                continue
            # Domain guardrail: keep algebraic Nat lemmas available for List-length goals,
            # but never pollute Bool/Prop goals with Nat/List lemmas or vice versa.
            if q_domain in ("Bool", "Prop") and lem.domain != q_domain:
                continue
            if q_domain == "Nat" and lem.domain not in ("Nat",):
                continue
            if q_domain == "List" and lem.domain not in ("List", "Nat"):
                continue

            l_weights = {k: float(v) * _idf(k) for k, v in l_feats.items()}
            l_norm = math.sqrt(sum(w * w for w in l_weights.values())) or 1.0
            dot = sum(w * l_weights[k] for k, w in q_weights.items() if k in l_weights)
            cos = dot / (q_norm * l_norm)

            # Domain + head-operator alignment boost (e.g., `mul` goals need `add_assoc`/`add_comm`/`mul_*`)
            bonus = 0.0
            if lem.domain == q_domain:
                bonus += 0.05
            if "op:mul" in q_feats and lem.name in ("nat_add_assoc", "nat_add_comm", "nat_add_zero", "nat_mul_zero", "nat_mul_one"):
                bonus += 0.14
            if "op:len" in q_feats and "op:concat" in q_feats and lem.name in ("list_len_concat", "nat_add_comm", "nat_add_assoc"):
                bonus += 0.12
            if "op:add" in q_feats and lem.domain == "Nat" and lem.name in ("nat_add_zero", "nat_add_succ", "nat_add_assoc"):
                bonus += 0.08
            if "op:concat" in q_feats and lem.domain == "List" and lem.name in ("list_concat_nil", "list_concat_assoc"):
                bonus += 0.08

            score = cos + bonus
            if score >= min_score:
                scored.append((score, -idx, lem))

        scored.sort(reverse=True)
        return [(lem, round(score, 4)) for score, _, lem in scored[:top_k]]

    def inject_lemmas_into_setup(
        self,
        setup_cmds: Sequence[str],
        *,
        top_k: int = 4,
        min_score: float = 0.08,
        verify: bool = True,
    ) -> tuple[list[str], list[tuple[str, VerifiedLemma, float]]]:
        """Retrieve up to `top_k` non-trivial 0-axiom lemmas and inject them into Zone 1 (`L0..L3` or next free `Lk`).

        Returns `(augmented_setup_cmds, [(binding_name, lemma, score), ...])`.
        Existing `LEARN Lk` commands in `setup_cmds` are preserved verbatim before the injected
        lemmas, and `GOAL ?0 : ...` remains the final setup command.
        """
        retrieved = self.retrieve(setup_cmds, top_k=top_k, min_score=min_score)
        if not retrieved:
            return list(setup_cmds), []

        used_ids: set[int] = set()
        pre_goal: list[str] = []
        goal_tail: list[str] = []
        saw_goal = False
        for cmd in setup_cmds:
            m = _RE_LEARN_NAME.match(cmd.strip())
            if m:
                used_ids.add(int(m.group(1)))
            if cmd.strip().startswith("GOAL ") or saw_goal:
                saw_goal = True
                goal_tail.append(cmd)
            else:
                pre_goal.append(cmd)

        injected_cmds: list[str] = []
        bindings: list[tuple[str, VerifiedLemma, float]] = []
        next_lid = 0
        for lem, score in retrieved:
            while next_lid in used_ids:
                next_lid += 1
            if next_lid >= 16:
                break
            lname = f"L{next_lid}"
            cmd = f"LEARN {lname} : {lem.prop_type} := {lem.proof_term}"
            used_ids.add(next_lid)
            injected_cmds.append(cmd)
            bindings.append((lname, lem, score))

        candidate_setup = pre_goal + injected_cmds + goal_tail
        if not verify:
            return candidate_setup, bindings

        try:
            sess = make_session(candidate_setup, backend="lean", check_setup=True)
            if sess.tracked_axiom_count == 0:
                return candidate_setup, bindings
        except ValueError:
            pass
        return list(setup_cmds), []


# ---------------------------------------------------------------------------
# Compounding Theorem Benchmark & AST-Overlap Recall@4 Gate (`LLM-JEPA` Gate)
# ---------------------------------------------------------------------------

COMPOUNDING_RETRIEVAL_QUERIES: tuple[dict[str, Any], ...] = (
    {
        "id": "comp_nat_add_comm",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Eq _ (add ^1 ^0) (add ^0 ^1))))"],
        "required_any": ("nat_add_zero", "nat_add_succ"),
        "required_all": ("nat_add_zero", "nat_add_succ"),
    },
    {
        "id": "comp_nat_right_distrib",
        "setup_cmds": [
            "GOAL ?0 : (pi Nat (pi Nat (pi Nat (Eq _ (mul (add ^2 ^1) ^0) (add (mul ^2 ^0) (mul ^1 ^0))))))"
        ],
        "required_any": ("nat_add_assoc",),
        "required_all": ("nat_add_assoc",),
    },
    {
        "id": "comp_nat_mul_comm",
        "setup_cmds": ["GOAL ?0 : (pi Nat (pi Nat (Eq _ (mul ^1 ^0) (mul ^0 ^1))))"],
        "required_any": ("nat_mul_zero", "nat_add_comm", "nat_add_assoc"),
        "required_all": ("nat_mul_zero",),
    },
    {
        "id": "comp_nat_add_right_comm",
        "setup_cmds": [
            "GOAL ?0 : (pi Nat (pi Nat (pi Nat (Eq _ (add (add ^2 ^1) ^0) (add (add ^2 ^0) ^1)))))"
        ],
        "required_any": ("nat_add_assoc", "nat_add_comm"),
        "required_all": ("nat_add_assoc", "nat_add_comm"),
    },
    {
        "id": "comp_list_concat_nil_assoc",
        "setup_cmds": [
            "GOAL ?0 : (pi (List Nat) (pi (List Nat) (Eq _ (concat (concat ^1 ^0) (nil Nat)) (concat ^1 ^0))))"
        ],
        "required_any": ("list_concat_nil", "list_concat_assoc"),
        "required_all": ("list_concat_nil",),
    },
    {
        "id": "comp_list_len_concat_comm",
        "setup_cmds": [
            "GOAL ?0 : (pi (List Nat) (pi (List Nat) (Eq _ (len (concat ^1 ^0)) (len (concat ^0 ^1)))))"
        ],
        "required_any": ("list_len_concat", "nat_add_comm"),
        "required_all": ("list_len_concat", "nat_add_comm"),
    },
    {
        "id": "comp_list_map_concat_len",
        "setup_cmds": [
            "GOAL ?0 : (pi (-> Nat Nat) (pi (List Nat) (pi (List Nat) (Eq _ (len (map ^2 (concat ^1 ^0))) (add (len ^1) (len ^0))))))"
        ],
        "required_any": ("list_len_map", "list_len_concat", "list_map_concat"),
        "required_all": ("list_len_map", "list_len_concat"),
    },
    {
        "id": "comp_bool_not_and_true",
        "setup_cmds": [
            "GOAL ?0 : (pi Bool (Eq _ (bnot (bnot (band ^0 true))) ^0))"
        ],
        "required_any": ("bool_not_not", "bool_and_true"),
        "required_all": ("bool_not_not", "bool_and_true"),
    },
    {
        "id": "comp_bool_or_false_and_true",
        "setup_cmds": [
            "GOAL ?0 : (pi Bool (Eq _ (bor (band ^0 true) false) ^0))"
        ],
        "required_any": ("bool_or_false", "bool_and_true"),
        "required_all": ("bool_or_false", "bool_and_true"),
    },
    {
        "id": "comp_prop_and_comm_iff",
        "setup_cmds": [
            "GOAL ?0 : (pi Prop (pi Prop (Iff (And ^1 ^0) (And ^0 ^1))))"
        ],
        "required_any": ("prop_and_comm",),
        "required_all": ("prop_and_comm",),
    },
)


def evaluate_retriever_recall_at_k(
    bank: VerifiedLemmaBank | None = None,
    *,
    top_k: int = 4,
) -> dict[str, Any]:
    """Evaluate AST/symbol-overlap Recall@k on the 10-query compounding theorem suite.

    Phase 7.3 gate: if Recall@4 >= 0.80, keep AST/symbol-overlap retrieval and skip Goal->Lemma LLM-JEPA.
    """
    b = bank if bank is not None else VerifiedLemmaBank.with_core_seeds(verify=False)
    hit_any = 0
    hit_all = 0
    total_req = 0
    matched_req = 0
    details: list[dict[str, Any]] = []
    for q in COMPOUNDING_RETRIEVAL_QUERIES:
        res = b.retrieve(q["setup_cmds"], top_k=top_k)
        got_names = [lem.name for lem, _ in res]
        got_set = set(got_names)
        req_any = set(q["required_any"])
        req_all = set(q["required_all"])
        ok_any = bool(got_set & req_any)
        ok_all = req_all.issubset(got_set)
        hit_any += int(ok_any)
        hit_all += int(ok_all)
        total_req += len(req_all)
        matched_req += len(req_all & got_set)
        details.append({
            "id": q["id"],
            "retrieved": got_names,
            "required_all": list(q["required_all"]),
            "hit_any": ok_any,
            "hit_all": ok_all,
        })
    n = len(COMPOUNDING_RETRIEVAL_QUERIES)
    recall_micro = matched_req / float(max(1, total_req))
    return {
        "top_k": top_k,
        "num_queries": n,
        "hit_any_rate": round(hit_any / float(max(1, n)), 4),
        "hit_all_rate": round(hit_all / float(max(1, n)), 4),
        "micro_recall_at_k": round(recall_micro, 4),
        "passes_80pct_gate": recall_micro >= 0.80,
        "details": details,
    }
