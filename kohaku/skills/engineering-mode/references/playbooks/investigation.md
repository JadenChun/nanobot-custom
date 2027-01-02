# Playbook: Investigation

Use for root-cause analysis, tracing unfamiliar code (`how`/`why`), or performance bottlenecks. Do not edit production code until findings are proven.

Copy these steps into your active task checklist.

## Steps

1. **Frame the exact question and observables.**
   - Define what needs to be explained (bug symptom, latency bottleneck, unexpected state, or historical reason why code exists).
2. **Gather targeted evidence (guard the context window).**
   - Narrow with `grep` (`count` / `files_with_matches`) or read-only exploration subagents before reading large files.
   - Check git history (`git log`, `git blame`) when understanding *why* a constraint or workaround exists.
3. **Form competing hypotheses.**
   - List 2–3 plausible explanations rather than anchoring on the first guess.
   - Design the fastest read-only check, measurement, or probe to falsify each hypothesis.
4. **Verify with real measurements or code paths.**
   - Record concrete evidence: exact `file:line` references, command outputs, timings, or profiles.
   - Explicitly note what was *not* checked so uncertainty is never hidden.
5. **Report grounded conclusions and options.**
   - Summarize the proven root cause, supporting references, and the smallest recommended next action (switch to `bug-fix.md` or `feature.md` if proceeding to implementation).
