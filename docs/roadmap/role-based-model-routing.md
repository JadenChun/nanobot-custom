Status: implemented
Area: agent, config, delegation, webui, remote
Updated: 2027-01-02

# Work-Type / Role-Based Model Routing Foundation

Prerequisite plan for future [hybrid cloud + local model cooperation](hybrid-cloud-local-cooperation.md), informed by `oh-my-pi`'s `modelRoles` design in [open-source-agent-skills-study.md](open-source-agent-skills-study.md).

> **Sequencing:** We are **not** enabling cloud + local cooperation yet. First, clean up and unify Kohaku's work-type / role defaults across the runtime and Settings UI so that later binding a local preset to read-only exploration (or utility chores) is a clean configuration choice rather than ad-hoc wiring.

## Problem Statement

Kohaku already has strong building blocks in `kohaku/projects/model_routing.py` (`ResolvedPresetSpec`, `ModelLocality`, `supported_reasoning_efforts`, `config_fingerprint`) and `superagent.model_routing` (`kohaku/config/schema.py`), but two structural issues hold it back:

1. **Work types are poorly aligned with actual runtime roles:**
   - `STANDARD_ROUTING_ROLES` is currently `("planning", "coding", "research", "writing")` (`kohaku/projects/model_routing.py`).
   - That list comes from early project-proposal flows and doesn't cleanly distinguish key agent execution roles such as **read-only exploration** (`explore`), **independent review** (`review_work`), and **lightweight utility chores** (titles, triage, short summaries).
2. **Routing is disconnected from foreground delegation:**
   - `superagent.model_routing.role_defaults` is only consumed by `kohaku/projects/` (project workers) and Settings APIs.
   - `ForegroundAgentManager` (`kohaku/agent/delegation.py`)—which runs `explore`, `review_work`, `plan_task`, and `delegate_task`—ignores `role_defaults` unless the LLM explicitly passes `preset="..."` in its tool call.
   - `max_parallel_explore_agents` is hardcoded to `2` (`kohaku/agent/delegation.py`), and there is no automatic fallback if a role's configured preset is offline or unavailable.

## Non-Goals (For This Prerequisite Phase)

- Do not ship or tune a local-model `explore` benchmark yet (that follows once role defaults work cleanly).
- Do not add per-skill `model:` frontmatter switching inside the main conversation loop (switching mid-chat invalidates prompt prefix caching).
- Do not force rigid multi-agent delegation on small tasks—keep the main assistant in control.

## Phased Plan

### Phase 1: Redesign & Clarify Work Types (Roles)
Define a clear, runtime-grounded set of work types under `model_routing.role_defaults` (preserving backward compatibility for existing persisted configs):

| Work Type (Role) | Purpose | Typical Model Profile (Future) |
| --- | --- | --- |
| `main` (`main_assistant`) | Primary conversation, reasoning, orchestration | Frontier cloud model |
| `planning` | Architecture and multi-step planning (`plan_task`, project planning) | High-reasoning cloud model (`high`/`xhigh`) |
| `coding` | Implementation and debugging (`delegate_task`, project coding) | Strong coding cloud model |
| `explore` (or `research`) | Read-only codebase/document scanning & summarization (`explore`) | Fast cloud or high-throughput **local** model |
| `review` | Independent read-only audit/verification (`review_work`) | Independent cloud model in isolated context |
| `utility` (`smol`) | Low-complexity background chores (titles, triage, commit text) | Fast, cheap cloud or local model |
| `writing` *(keep/evaluate)* | Long-form drafting/editing (preserve for backwards compat if needed) | Configurable |

- Decide whether `research` is kept as an alias/superset of `explore` or cleanly separated so Settings UI stays intuitive on Desktop and Mobile.
- Ensure every role supports `preset`, `reasoning_effort`, and clear `ModelLocality` disclosure (cloud vs. local).

### Phase 2: Wire Role Defaults into `ForegroundAgentManager`
Connect `kohaku/agent/delegation.py` to the unified role resolver:

- When `run_explore`, `run_review`, `run_plan`, or `run_worker` is called **without** an explicit `preset` / `reasoning_effort` override, resolve defaults from the matching role (`explore`, `review`, `planning`, `coding`).
- Explicit tool arguments (`preset=...`, `reasoning_effort=...`) continue to override role defaults.
- Expose `max_parallel_explore_agents` in config (currently hardcoded `2`) so high-concurrency local/cloud setups can tune it later.
- Add graceful fallback policy when a role-bound preset is unreachable/unavailable (e.g., fall back to `main_assistant` / `default` with a clear log/event rather than hard-failing the turn).

### Phase 3: Settings UI & Remote Contract Alignment
- Update the Model Routing settings view in `webui/src/` (accounting for Desktop and narrow Mobile layouts) so owners can easily inspect and edit work-type defaults, reasoning effort, and locality badges.
- Keep `kohaku/remote/` (`contracts/operations-v1.json`, `edge.py`, `operations.py`) and `settings.superagent.model_routing.update` in sync with any new or renamed role keys.

## Readiness Criteria (Unlocks Cloud + Local Cooperation)

This foundation is complete when:
1. All standard work types have clear, non-overlapping responsibilities and are configurable via config + Settings UI (Desktop & Mobile).
2. `explore`, `review_work`, `plan_task`, and `delegate_task` automatically respect their configured role preset and `reasoning_effort` without requiring the LLM to pass `preset` manually.
3. Role-preset fallback works cleanly if a configured endpoint is down.
4. Existing `model_routing`, delegation, and remote-contract tests pass.
