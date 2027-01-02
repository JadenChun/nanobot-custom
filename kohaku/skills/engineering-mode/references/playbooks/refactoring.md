# Playbook: Refactoring

Copy these steps into your active task checklist before editing code.

## Steps

1. **Lock in current behavior first.**
   - Identify existing tests covering the target modules and run them to establish a green baseline.
   - If key behaviors lack coverage, add characterization tests before refactoring.
2. **Define the structural goal (not a rewrite).**
   - State what specifically gets simpler: fewer lines, single source of truth, clearer ownership, or deleted dead code (*Laziness Protocol*).
   - Explicitly list what behavior must remain unchanged.
3. **Subtract and consolidate in small steps.**
   - Delete dead code and obsolete wrappers first.
   - Consolidate duplicated logic behind one clean boundary; avoid introducing new abstraction layers unless they remove real duplication.
   - Keep each step green by running targeted tests along the way.
4. **Verify zero regressions.**
   - Run the affected test suite, lint, and type checks.
   - Confirm net diff quality: check that complexity and line count actually went down or became measurably clearer.
5. **Diff audit.**
   - Inspect `git diff` to ensure no behavioral drift or stray formatting churn crept in.
