# Playbook: Feature

Copy these steps into your active task checklist before editing code.

## Steps

1. **Define the outcome and pass/fail criteria.**
   - Confirm inputs, outputs, edge cases, non-goals, and what concrete proof will show the feature works.
2. **Architect boundaries before coding.**
   - Trace every module/contract the feature touches (backend, config, API/WS, UI, tests).
   - Compare 2 candidate shapes for data structures and state ownership; pick the simplest one with single ownership of state (*Model the Domain*).
   - Check if existing abstractions can be reused or simplified (*Subtract Before You Build*).
3. **Sequence into verifiable units.**
   - Break work into small milestones (e.g., core logic + unit tests → wiring/API → UI/integration) so each step can be verified independently.
4. **Implement minimally.**
   - Follow *Laziness Protocol*: avoid speculative extensibility, unused options, or out-of-scope edits.
   - Write behavior-focused tests covering happy path and real failure/edge cases.
5. **Prove it works end-to-end.**
   - Run the real behavior (automated tests plus CLI/API/UI verification as appropriate)—do not rely solely on compilation or mocked-out checks.
   - Run repository lint and type checks on affected areas.
6. **Audit the diff before finishing.**
   - Review `git diff` to strip unnecessary abstractions, dead code, and filler comments.
   - For high-impact changes, run an isolated independent review (e.g., `review_work`).
