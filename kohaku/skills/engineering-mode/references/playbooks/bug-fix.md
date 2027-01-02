# Playbook: Bug Fix

Copy these steps into your active task checklist before editing production code.

## Steps

1. **Reproduce the failure first.**
   - Run the failing test, command, or flow and observe the actual error or wrong behavior.
   - If no automated test reproduces it yet, write a minimal failing test first (TDD) whenever feasible.
2. **Trace the root cause with runtime evidence.**
   - Follow the actual call path and inspect real state/inputs rather than guessing from names.
   - If an earlier fix attempt failed, apply *Attack the Premise*: test the assumption that both attempts relied on.
3. **Design the smallest root-cause fix.**
   - Apply *Laziness Protocol*: fix the cause cleanly without adding fallback spaghetti or unrelated refactors.
   - Check whether sibling code paths share the same bug or invariant.
4. **Implement the fix.**
   - Keep the diff tightly scoped to the root cause and its test.
5. **Prove it works.**
   - Re-run the exact reproduction test/command and confirm it now passes.
   - Run affected unit/integration tests and lint/type checks for touched files.
6. **Clean up and review.**
   - Inspect your `git diff` to remove debug logs, dead code, and unnecessary comments.
   - For risky or cross-cutting fixes, run an independent read-only review (or `verify-and-unslop`).
