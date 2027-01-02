---
name: engineering-mode
description: Verification-first engineering router and playbooks for non-trivial software work. Use before starting any non-trivial bug fix, feature, refactor, investigation, performance analysis, throwaway prototype, eval/benchmark, or pre-ship check—even when not explicitly named—to follow a minimal-diff, proof-backed workflow.
---

# Engineering Mode

Front-door workflow router for disciplined software engineering. Keep context lean: read only the single matching playbook below plus `references/principles.md` when needed.

## Workflow

1. **Clarify the pass/fail condition.** Before editing code, state the objective and the concrete verification check that will prove completion.
2. **Pick one playbook** from the routing table and read it with `read_file`:

   | Task Type | Read Playbook |
   | --- | --- |
   | Bug fix or regression | `references/playbooks/bug-fix.md` |
   | New feature or behavior change | `references/playbooks/feature.md` |
   | Refactoring or cleanup | `references/playbooks/refactoring.md` |
   | Debugging, root-cause, or performance investigation | `references/playbooks/investigation.md` |
   | Pre-ship, PR prep, or final verification | `references/playbooks/shipping.md` |
   | Building or running an eval / benchmark | `references/playbooks/eval.md` |
   | Throwaway spike to test a risky assumption | `references/playbooks/prototype.md` |

3. **Copy the playbook steps into your active task checklist** (e.g., `update_plan` or your harness's todo tool). Do not silently skip steps; if a step does not apply, record a one-line rationale before skipping it.
4. **Apply `references/principles.md`** throughout execution—especially *Prove It Works*, *Laziness Protocol*, *Fix Root Causes*, and *Guard the Context Window*.
5. **Prove completion with real evidence.** Never claim done from a compile or type-check alone. Report the exact command, test, or artifact that verified the behavior.

## Context Hygiene Rules

- **Keep trivial edits fast:** Do not run a full playbook for a single-line typo or obvious config tweak.
- **Offload noisy work:** Use read-only exploration subagents (e.g., `explore`) for broad multi-file scans, and run independent reviews in an isolated context (e.g., `review_work`) so only findings return to the main thread.
- **Prefer lints over prompt prose:** When the same codebase mistake repeats, propose or add a deterministic check (linter rule, type check, or test) rather than longer instructions.
