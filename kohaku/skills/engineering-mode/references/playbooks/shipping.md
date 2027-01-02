# Playbook: Shipping

Use before finishing a non-trivial task, opening a PR, or handing work back for landing.

Copy these steps into your active task checklist.

## Steps

1. **Audit the full diff (`git status` & `git diff`).**
   - Confirm every changed file belongs to the task scope; revert accidental or unrelated edits.
   - Apply *Unslop*: remove dead code, speculative wrappers, unused imports/options, debug prints, and redundant comments.
2. **Run full verification gates.**
   - Run all relevant unit/integration/UI tests and record exact pass counts.
   - Run project lint and type checks (e.g., `ruff`, `basedpyright`, `bun run build`/`test` as applicable).
3. **Run an adversarial check for risky changes.**
   - For high-impact or complex diffs, invoke an isolated independent review (e.g., `review_work`) or run the *Interrogate* pass from `verify-and-unslop`.
   - Every reported concern must be verified against the actual code or a repro run before acting on it.
4. **Check for repeat mistakes.**
   - If the task uncovered a recurring repo footgun, note whether a deterministic lint rule or regression test should guard against it permanently.
5. **Respect the merge/push gate.**
   - Stop short of destructive or externally visible actions (`git push`, merging PRs, publishing releases) unless explicitly requested by the user.
6. **Write a crisp, evidence-backed summary.**
   - State what changed, why, the exact verification commands run and their results, and any remaining caveats or follow-ups.
