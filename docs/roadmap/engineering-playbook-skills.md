Status: implemented
Area: skills, agent
Updated: 2027-01-02

# Shared Engineering Playbook Skills (`pstack`-Inspired)

Plan for a compact, harness-portable engineering skill pack in `kohaku/skills/`, distilled from our review of `poteto/pstack` ([open-source-agent-skills-study.md](open-source-agent-skills-study.md)).

## Design Goals

1. **Minimal always-on context footprint:** Consolidate into **2 top-level skills** (~80–100 tokens in `skills_summary`) instead of 45+ separate skill directories.
2. **Progressive disclosure:** Playbooks and principles live as sub-files and are read only when invoked (on-demand or via `$engineering-mode` / `$verify-and-unslop`, **not** `always: true`).
3. **Harness-portable:** Follow the standard Agent Skills `SKILL.md` format and write steps in concept terms ("update your task checklist", "run an isolated read-only review") so both Kohaku native and external coding harnesses (Claude Code, Antigravity, Cursor, Codex) can share the same files.
4. **Lint-over-prose rule:** Recurring repo-specific mistakes belong in deterministic checks (`ruff`, pytest, scripts), not in growing `SKILL.md` prose.

## Auto-Triggering Strategy (Without Context Bloat)

Because general coding-workflow skills can be skipped by models if described passively, combine three lightweight levers:
1. **Actionable YAML `description` (~30 tokens):** Use explicit *"Use before starting any non-trivial bug fix, feature, refactor, investigation, or eval—even when not explicitly named..."* trigger wording so all harnesses auto-activate reliably.
2. **Optional 1-line `AGENTS.md` pointer (~25 tokens):** For repos where default rigor is desired across Kohaku + external harnesses, add a single line pointing to `engineering-mode/SKILL.md` for non-trivial changes without loading any playbooks on simple turns.
3. **Explicit `$engineering-mode` / `$verify-and-unslop`:** Forces deterministic turn-only loading via Kohaku's `build_explicit_skill_runtime_context` when 100% guarantee is needed.

## Settled Skill Pack Layout

```text
kohaku/skills/
├── engineering-mode/
│   ├── SKILL.md                  # Front-door router: goal + pass condition -> 1 playbook -> checklist
│   └── references/
│       ├── principles.md         # Consolidated core principles (~1 page)
│       └── playbooks/            # Lazy-loaded (0 always-on token cost per extra playbook)
│           ├── bug-fix.md        # Repro first -> runtime root cause -> minimal fix -> verify
│           ├── feature.md        # Trace boundaries (architect) -> minimal diff -> real proof
│           ├── refactoring.md    # Behavior tests -> delete/consolidate -> zero regressions
│           ├── investigation.md  # Evidence-based code tracing (how/why) & perf analysis
│           ├── shipping.md       # Tests + lint + unslop + adversarial verify + clean summary
│           ├── eval.md           # Reusable eval/benchmark design & execution guide
│           └── prototype.md      # Fast throwaway spike to validate risky assumptions
└── verify-and-unslop/
    └── SKILL.md                  # Standalone TDD / Prove-It-Works / Interrogate / Unslop pass
```

### Core Principles Included in `principles.md`
- **Prove It Works:** Real artifact evidence (failing → passing test, command/log/UI output); never assume "compiles = works."
- **Fix Root Causes:** Trace to the underlying mechanism; no band-aids or fallback spaghetti.
- **Attack the Premise:** When a fix fails, test the shared assumptions behind prior attempts before patching again.
- **Laziness Protocol / Subtract Before You Build:** Seek deletions first; smallest diff; single source of truth; avoid threading parameters across deep call chains.
- **Model the Domain / Foundational Thinking:** Define data shapes and ownership boundaries before writing logic.
- **Sequence Work into Verifiable Units:** End every milestone with a concrete check.
- **Guard the Context Window:** Keep the main thread clean; offload noisy reads and independent reviews.

## Follow-Up Architectural Study (Separate from Skills)

Items from `pstack` that overlap with Kohaku's own runtime modules are **not** duplicated as skills here—instead, they are queued for a direct architectural comparison against Kohaku's core harness:
- `swarm` → compare with Kohaku's `delegation.py` / `subagent.py` / SuperAgent dispatch
- `session-pickup` → compare with Kohaku's `session/` + `goal_state.py` / `plan.py`
- `autopilot-stack` / `orchestrate` → compare with Kohaku's SuperAgent + Board (`docs/architecture/board.md`)
- `authoring-a-skill` → compare with `kohaku/skills/skill-creator/SKILL.md`
