"""External classical & local LLM baselines for TraceTT (Milestone 7 Phase 7.1)."""

from tracett_lm.baselines.classical import (
    DEFAULT_WALLCLOCK_LIMITS,
    classify_track_a_cost_tier,
    run_classical_track_a_budgeted,
    run_classical_track_a_oe_wallclock,
    run_classical_track_b_bfs,
    run_random_mask_search,
)
from tracett_lm.baselines.llm_harness import (
    ChatTurnResponse,
    OllamaChatClient,
    OpenAICompatChatClient,
    build_llm_turn_messages,
    discover_external_models,
    evaluate_llm_suite,
    extract_single_command,
    solve_problem_with_llm,
)

__all__ = [
    "ChatTurnResponse",
    "DEFAULT_WALLCLOCK_LIMITS",
    "OllamaChatClient",
    "OpenAICompatChatClient",
    "build_llm_turn_messages",
    "classify_track_a_cost_tier",
    "discover_external_models",
    "evaluate_llm_suite",
    "extract_single_command",
    "run_classical_track_a_budgeted",
    "run_classical_track_a_oe_wallclock",
    "run_classical_track_b_bfs",
    "run_random_mask_search",
    "solve_problem_with_llm",
]
