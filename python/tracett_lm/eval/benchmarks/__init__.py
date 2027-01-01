"""Canonical frozen & external benchmark suites + zero-contamination firewall."""

from tracett_lm.eval.benchmarks.firewall import (
    DEFAULT_FROZEN_EVAL_JSONLS,
    load_all_eval_exclusion_keys,
)
from tracett_lm.eval.benchmarks.lean_transfer import (
    LEAN_EXTENDED_TRANSFER_BENCHMARK,
    LEAN_INIT_TRANSFER_BENCHMARK,
    PURE_LEAN_TRANSFER_FAMILIES,
    verify_lean_extended_benchmark,
    verify_lean_transfer_benchmark,
)
from tracett_lm.eval.benchmarks.souper import (
    SOUPER_TRANSFER_BENCHMARK,
    verify_souper_transfer_benchmark,
)
from tracett_lm.eval.benchmarks.souper_520 import build_llvm_souper_520_benchmark
from tracett_lm.eval.benchmarks.spec import SPEC_WORKED_EXAMPLES, get_spec_problems

__all__ = [
    "DEFAULT_FROZEN_EVAL_JSONLS",
    "LEAN_EXTENDED_TRANSFER_BENCHMARK",
    "LEAN_INIT_TRANSFER_BENCHMARK",
    "PURE_LEAN_TRANSFER_FAMILIES",
    "SOUPER_TRANSFER_BENCHMARK",
    "SPEC_WORKED_EXAMPLES",
    "build_llvm_souper_520_benchmark",
    "get_spec_problems",
    "load_all_eval_exclusion_keys",
    "verify_lean_extended_benchmark",
    "verify_lean_transfer_benchmark",
    "verify_souper_transfer_benchmark",
]
