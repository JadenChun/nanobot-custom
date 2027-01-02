# Playbook: Eval & Benchmark

Use when designing, building, or running an evaluation or benchmark (for prompts, skills, models, compaction, routing, or system performance).

Copy these steps into your active task checklist.

## Steps

1. **State the hypothesis and decision criterion.**
   - Write down the exact question the eval answers and what threshold would make you ship vs. reject the change.
2. **Define the baseline and controlled variables.**
   - Lock the baseline configuration, dataset/tasks, environment, and model settings so only the target variable changes between runs.
   - Include at least 3–5 representative cases spanning easy, typical, and hard/edge scenarios (avoid cherry-picking a single toy prompt).
3. **Choose objective, verifiable metrics.**
   - Prefer deterministic graders (test pass rate, exact citation/fact verification, schema validity, token counts, cache hit rate, wall-clock latency) over subjective vibes.
   - If an LLM judge is needed, ground it with a strict rubric and spot-check samples manually.
4. **Make the harness reproducible.**
   - Script the runner so baseline vs. candidate runs execute identically and persist raw inputs, outputs, config fingerprints, and summary scores to disk.
5. **Run baseline and candidate, then inspect failures.**
   - Compare aggregate metrics **and** inspect concrete failure cases—a higher average can still hide a critical regression.
   - Check for variance (run multiple trials when results are close or stochastic).
6. **Report an honest verdict.**
   - Present a side-by-side table (baseline vs. candidate), concrete failure examples, cost/latency trade-offs, and a clear ship / iterate / drop recommendation.
