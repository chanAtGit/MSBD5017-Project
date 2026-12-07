MSBD5017 Iterative Replanning Loop Patch
========================================

What changed
------------
- DeepSeek/OpenRouter LLM planner now runs after EVERY tool result.
- Each LLM call selects exactly one next tool or FINISH.
- Latest execution status, completed tools, summaries, Quant result status,
  warnings/errors, and last tool are fed back into the next planner decision.
- Guardrails prevent unknown tools, duplicate completed tool calls, unsafe
  dependency order, unauthorized blockchain submission, premature FINISH for
  normal research tasks, and infinite planning loops.
- Rule-based mode remains one-shot for a stable fallback and A/B baseline.

New state/trace fields
----------------------
planner_strategy = iterative_replanning
planner_calls
planner_history
last_tool
tool_history
max_planner_calls (default 12)

Offline validation
------------------
56 tests pass in the fully integrated project.
This proves the loop mechanism and state handoff, but does NOT prove the real
DeepSeek planner is better than the previous one-shot planner.

Real local acceptance
---------------------
python3 examples/verify_iterative_replanning.py

Expected final line:
[PASS] ITERATIVE_REPLANNING_LOOP_ACCEPTED

Real A/B quality benchmark
--------------------------
python3 examples/benchmark_planner_ab.py

This uses the SAME configured DeepSeek/OpenRouter model for both modes:
- legacy one-shot: one LLM call selects the complete tool sequence
- iterative: the LLM sees each simulated result and chooses one next action

It reports pass rate, exact tool-set match, required-tool recall, forbidden /
unnecessary tool calls, LLM call count, and latency. Conditional scenarios are
included specifically to test whether observing intermediate results helps.
