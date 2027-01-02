# Core Engineering Principles

Apply these principles when making design, implementation, and verification decisions.

## 1. Prove It Works
- Never assume compiling, type-checking, or "looks right" means the behavior works.
- Verify with real runtime evidence: a failing-then-passing test, exact command output, log lines, or inspected UI/artifact output.
- Leave behind a reproducible test or verification command whenever practical.

## 2. Fix Root Causes
- Trace symptoms back to their underlying mechanism before writing code.
- Reject band-aids, defensive fallback spaghetti, or silent error swallowing that hides the failure mode.

## 3. Attack the Premise
- When an initial fix fails or behaves unexpectedly, stop patching on top of it.
- List the assumptions shared by prior attempts and test those assumptions directly before trying a new change.

## 4. Laziness Protocol (Subtract Before You Build)
- Bias toward deletion and the smallest diff that solves the problem.
- Look for dead code, redundant wrappers, or duplicate logic to delete or consolidate into a single source of truth before adding new code.
- Resist speculative abstractions, unused configuration knobs, and "while I'm here" cleanups outside task scope.
- Pause before threading a new parameter through 4+ call layers—look for a more direct ownership path first.

## 5. Model the Domain (Foundational Thinking)
- Before writing logic for a non-trivial change, define the core data shapes, invariants, and ownership boundaries.
- Prefer single ownership of state and clear contracts over ad-hoc patches across modules.

## 6. Sequence Work into Verifiable Units
- Break multi-part tasks into small milestones where each step ends with a concrete check.
- Do not stack unverified edits across five subsystems before running the first test.

## 7. Guard the Context Window
- Keep the main conversation thread clean and high-signal.
- Use targeted searches (`grep` with counts/file lists first) instead of dumping huge raw files.
- Offload broad read-only exploration and independent code review to isolated subagent contexts when available.
