---
name: verify-and-unslop
description: Standalone verification, TDD, adversarial review, and diff-cleanup skill. Use when you want to write a failing test first, prove a change works with real evidence, stress-test a diff or design adversarially, or clean up over-engineered code, dead wrappers, and filler prose before finishing.
---

# Verify & Unslop

Focused quality-gate skill when you do not need a full playbook. Run only the sections that apply to the request.

## 1. TDD (Test First)
- Write a minimal automated test that reproduces the target bug or defines the expected behavior.
- Run the test and **confirm it fails for the expected reason** before writing implementation code.
- Implement the smallest change needed, then re-run and confirm it passes.

## 2. Prove It Works
- Do not rely on compilation, type checks, or reading code alone.
- Execute the real behavior (tests, CLI commands, API calls, or UI inspection) and capture exact outputs, exit codes, or artifacts.
- If anything could not be executed, state clearly what was not verified.

## 3. Interrogate (Adversarial Review)
- Prefer running this in an isolated read-only context (e.g., `review_work`) so review clutter stays out of the main thread.
- Actively try to break the design or diff: check boundary conditions, concurrency/state races, error handling, silent fallbacks, contract/schema drift, and untested assumptions.
- **Proof rule:** A finding only counts if backed by exact `file:line` logic, a concrete failure trace, or an actual repro run—drop speculative nitpicks.

## 4. Unslop (Diff & Prose Cleanup)
Inspect `git diff` and strip common AI-generated bloat:
- **Over-abstraction:** Remove single-use helper layers, unnecessary indirection, and speculative config flags.
- **Fallback spaghetti:** Remove silent `try/except` or default fallbacks that mask real bugs.
- **Dead code & redundant comments:** Delete unused code and comments that merely restate the next line (keep comments only for non-obvious invariants or *why* decisions).
- **Out-of-scope churn:** Revert unrelated formatting or cleanups outside the task.
- **Low-density prose:** Keep docs, PR descriptions, and summaries direct, concrete, and free of filler.
