"""Static AST guardrail enforcing the downward-only Python dependency DAG (docs/archive/REFACTOR_PLAN.md §3)."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "python" / "tracett_lm"

FORBIDDEN_TOP_LAYERS = {"workbench", "bridges", "baselines", "experiments"}


def _iter_imported_modules(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.append(node.module)
        elif isinstance(node, ast.Import):
            out.extend(alias.name for alias in node.names)
    return out


def test_python_downward_dependency_dag() -> None:
    """Ensure model/, data/, train/, and eval/benchmarks/ never import upper/app layers."""
    violations: list[tuple[str, str]] = []

    for sub in ("model", "data", "train", "eval/benchmarks"):
        sub_dir = PKG_ROOT / sub
        assert sub_dir.is_dir(), f"Missing expected subpackage: {sub_dir}"
        for py_file in sorted(sub_dir.rglob("*.py")):
            rel = str(py_file.relative_to(REPO_ROOT))
            for mod in _iter_imported_modules(py_file):
                parts = mod.split(".")
                if parts[0] in FORBIDDEN_TOP_LAYERS or (
                    len(parts) >= 2 and parts[0] == "tracett_lm" and parts[1] in FORBIDDEN_TOP_LAYERS
                ):
                    violations.append((rel, mod))
                if sub == "model" and len(parts) >= 2 and parts[0] == "tracett_lm" and parts[1] in {
                    "data",
                    "train",
                    "search",
                    "eval",
                }:
                    violations.append((rel, mod))
                if sub == "data" and len(parts) >= 2 and parts[0] == "tracett_lm":
                    if parts[1] in {"train", "search"}:
                        violations.append((rel, mod))
                    if parts[1] == "eval" and not mod.startswith("tracett_lm.eval.benchmarks"):
                        violations.append((rel, mod))
                if sub == "train" and len(parts) >= 2 and parts[0] == "tracett_lm":
                    if parts[1] == "search":
                        violations.append((rel, mod))
                    if parts[1] == "eval" and not mod.startswith("tracett_lm.eval.benchmarks"):
                        violations.append((rel, mod))
                if sub == "eval/benchmarks" and len(parts) >= 2 and parts[0] == "tracett_lm":
                    if parts[1] in {"train", "search"} or mod.startswith("tracett_lm.eval.runner"):
                        violations.append((rel, mod))

    assert not violations, f"Python dependency DAG violations found: {violations}"
