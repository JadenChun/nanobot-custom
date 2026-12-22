# SuperAgent Increment 3 (WP-9 & WP-10) — Frozen Contract & 3-Way Parallel Split

**Status:** Frozen for parallel implementation (`wp9a-context-presentations-tools`, `wp9b-webui-routing-proposals`, `wp10-eval-and-priority`).  
**Base branch:** `feat/superagent-inc3` (branched from verified `feat/superagent-inc2`).  
**Hard rule:** Increment 3 is **suggest-only** for routing/dispatch. Only the structured owner actions already enabled in Increment 2 (`WP-7`) may change work state; NO routed sends (`start`, `steer`, `next_turn`, or auto-create worker) may execute in Increment 3.

> **Later change (2026-12-18).** This contract is kept as written. The main assistant can now
> also create projects and outcomes, and archive or restore projects and sessions, directly with
> `manage_projects`; routed sends still need owner confirmation. See [what the main assistant may change directly](superagent.md#what-the-main-assistant-may-change-directly).

---

## 1. Schema V3 (`kohaku/projects/store.py`)

`CURRENT_SCHEMA_VERSION = 3` adds `delivered_presentations` to `work.db`:
- `id TEXT PRIMARY KEY`
- `store_identity`, `session_key`, `incarnation`, `generation` (exact `SourceOrigin` binding)
- `message_id TEXT NOT NULL`
- `audience TEXT NOT NULL` (e.g. `"owner_home"`, `"worker:<assignment_id>"`)
- `card_kind TEXT NOT NULL` (e.g. `"projects_summary"`, `"attention_list"`, `"work_proposal"`)
- `items_json TEXT NOT NULL` — ordered JSON array of `{"ordinal": 1, "item_type": "project|outcome|assignment|question|decision|proposal", "item_id": "...", "project_id": "...", "revision": 1, "label": "..."}`
- `expires_at TEXT NULL`
- `created_at TEXT NOT NULL`

Use `WorkStore.run_read` / `WorkStore.run_write`; do NOT edit `kohaku/projects/store.py` during Increment 3 parallel tracks.

---

## 2. Config & Settings Wire Contract (`superagent.model_routing`)

### Config Schema (`kohaku/config/schema.py`)
```json
{
  "superagent": {
    "modelRouting": {
      "mainAssistant": "default",
      "roleDefaults": {
        "planning": { "preset": "deep", "reasoningEffort": "high", "description": "Architecture and multi-step planning" },
        "coding": { "preset": "default", "reasoningEffort": null, "description": "Implementation and debugging" },
        "research": { "preset": "default", "reasoningEffort": null, "description": "Comparison and document review" },
        "writing": { "preset": "default", "reasoningEffort": null, "description": "Drafting and editing" }
      }
    }
  }
}
```
- Standard role keys: `"planning"`, `"coding"`, `"research"`, `"writing"` (plus optional custom lowercase role slugs `^[a-z0-9][a-z0-9_-]{0,31}$`).
- `main_assistant` (`mainAssistant`) and every `role_defaults[role].preset` MUST validate against `"default"` or an existing key in `Config.model_presets` at config load time!
- Optional `reasoning_effort` (`reasoningEffort`) and `description` (hint text only).
- Resolved locality (`"local" | "cloud" | "unknown"`) is ALWAYS computed from the actual resolved provider and endpoint (`resolve_model_locality_from_config`), NEVER from a display label or worker locality!

### Settings HTTP & Mobile Owner Mutation
- **Read:** Existing `GET /api/settings` includes additive field `superagent_model_routing`:
  ```json
  {
    "main_assistant": "default",
    "main_assistant_locality": "cloud",
    "role_defaults": {
      "planning": {
        "preset": "deep",
        "reasoning_effort": "high",
        "description": "Architecture and multi-step planning",
        "provider": "anthropic",
        "model": "anthropic/claude-opus-4-5",
        "locality": "cloud"
      }
    },
    "available_presets": [
      {
        "name": "default",
        "model": "openai/gpt-4o",
        "provider": "openai",
        "locality": "cloud",
        "supported_reasoning_efforts": ["none", "low", "medium", "high"]
      }
    ]
  }
  ```
- **Update (Desktop HTTP + WebSocket `webui_request` + Mobile `MutationEnvelope`):**
  - Action: `settings.superagent.model_routing.update`
  - Operation ID: `settings.superagent.model_routing.update`
  - HTTP POST Path: `/api/settings/superagent/model-routing`
  - Scope: `owner`, Replay: `submit`
  - Request:
    ```json
    {
      "main_assistant": "default",
      "role_defaults": {
        "planning": { "preset": "deep", "reasoning_effort": "high", "description": "..." }
      }
    }
    ```
  - Validation: rejects unknown presets (`400 invalid_preset`) and unsupported reasoning efforts (`400 invalid_reasoning_effort`). Updates ONLY future allocations; existing sessions remain unchanged!
  - Response (`200 OK`): returns updated `superagent_model_routing` object (same shape as `GET /api/settings`).

---

## 3. Suggest-Only Work Proposal Payload (`propose_work_action`)

Structured JSON payload emitted by `propose_work_action` and rendered by `WorkProposalCard.tsx` in WebUI:

```json
{
  "proposal_id": "prop_...",
  "presentation_id": "pres_...",
  "mode": "read_only | reuse_idle | steer_active | queue_next_turn | start_fresh | confirm_decision | clarify",
  "executable_in_inc3": false,
  "project_id": "proj_acme",
  "project_name": "Acme Proposal",
  "outcome_id": "out_1",
  "outcome_objective": "Deliver Q4 proposal",
  "destination_assignment_id": "asgn_drafting",
  "destination_session_key": "websocket:acme-drafting",
  "destination_label": "Drafting",
  "role": "writing",
  "instruction": "Continue drafting the cost breakdown using the RM 22,000 ceiling.",
  "source_evidence": [
    { "kind": "decision", "entry_id": "ent_d2", "label": "Budget ceiling RM 22,000 (rev 2)", "verified": true }
  ],
  "model_choice": {
    "preset": "strata",
    "provider": "lmstudio",
    "model": "qwen2.5-32b",
    "locality": "local",
    "reasoning_effort": null,
    "config_fingerprint": "sha256:...",
    "scope": "this_action | session_default | role_default",
    "locality_disclosure": "Context will be sent to Local (lmstudio / qwen2.5-32b).",
    "matches_requested_locality": true
  },
  "workspace_scope": {
    "folder_path": "/work/acme",
    "shared_context_summary": "Outcome objective + Budget decision rev 2 (no unrelated projects)",
    "grants_new_access": false
  },
  "fit_rationale": "Drafting is idle on Acme Proposal / Deliver Q4 proposal with compatible scope.",
  "warnings": [],
  "clarification_prompt": null,
  "owner_action_hint": null
}
```
- `grants_new_access` is ALWAYS `false` (a proposal never grants workspace/folder permissions).
- `executable_in_inc3` is `true` ONLY when `mode === "confirm_decision"` and `owner_action_hint` maps cleanly to an existing Increment 2 owner action (`projects.question.resolve`, `projects.decision.correct`, `projects.outcome.update`, or `projects.assignment.attach`); all routed send modes (`reuse_idle`, `steer_active`, `queue_next_turn`, `start_fresh`) MUST have `executable_in_inc3: false`.
- Negative instructions (e.g. `"Don't use RM 25,000"`), ambiguous targets, expired card references, or conflicting locality constraints MUST produce `mode: "clarify"` with `clarification_prompt` and NEVER save or propose an affirmative commitment.

---

## 4. Parallel File Ownership (Increment 3 — 3 Disjoint Sessions)

| Track | Branch / Worktree | Owned Files (100% disjoint) |
| --- | --- | --- |
| **WP-9A** (Context, presentations, suggest-only tools, model routing config & Settings API) | `feat/superagent-wp9a-backend` (`wp9a-backend`) | `kohaku/config/schema.py`, `kohaku/projects/model_routing.py`, `kohaku/projects/presentations.py`, `kohaku/projects/context_provider.py`, `kohaku/projects/assistant_tools.py`, `kohaku/webui/ws_http.py`, `kohaku/cli/gateway_runtime.py`, `kohaku/remote/contracts/operations-v1.json`, `mobile/contracts/operations-v1.json`, `mobile/contracts/desktop-parity.json`, `tests/projects/test_model_routing.py`, `tests/projects/test_presentations.py`, `tests/projects/test_context_provider.py`, `tests/projects/test_assistant_tools.py` |
| **WP-9B** (WebUI Settings → Model routing + suggest-only Proposal Card) | `feat/superagent-wp9b-webui` (`wp9b-webui`) | `webui/src/lib/projects-types.ts`, `webui/src/lib/types.ts` (additive settings field only), `webui/src/lib/api.ts`, `webui/src/components/settings/models/ModelRoutingSection.tsx`, `webui/src/components/settings/models/ModelsSettings.tsx`, `webui/src/components/projects/WorkProposalCard.tsx`, `webui/src/components/home/HomeView.tsx`, `webui/src/i18n/locales/*/common.json`, `webui/src/tests/model-routing-settings.test.tsx`, `webui/src/tests/work-proposal-card.test.tsx` |
| **WP-10** (Routing evaluation harness & optional `PriorityProvider` experiment) | `feat/superagent-wp10-eval-priority` (`wp10-eval-priority`) | `kohaku/providers/priority_provider.py`, `kohaku/projects/routing_eval.py`, `tests/providers/test_priority_provider.py`, `tests/projects/test_routing_eval.py` |

WP-10 evaluation helpers now live in `tests/projects/routing_eval_harness.py` and `tests/providers/priority_provider_harness.py`; neither is a production module.

- None of the 3 tracks edit `kohaku/projects/store.py`, `kohaku/projects/__init__.py`, `kohaku/projects/mutations.py`, `kohaku/session/`, or `kohaku/agent/loop.py`.
- Note on `WP-10`: `routing_eval.py` defines clean structural protocols / adapter interfaces against the frozen Section 3 proposal schema so it can run standalone right now against mock/fixture evaluators AND bind directly to WP-9A's `assistant_tools.py` + `presentations.py` + `context_provider.py` at Increment 3 integration!
