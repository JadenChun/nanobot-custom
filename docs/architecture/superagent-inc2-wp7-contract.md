# SuperAgent Increment 2 Wave 2 (WP-7) — Frozen Owner Mutation & UI Contract

**Status:** Frozen for parallel implementation (`wp7a-backend-mobile` + `wp7b-webui`).  
**Base branch:** `feat/superagent-inc2` (with WP-6 and WP-8 merged and verified).  
**Hard rule:** Save/decision/link mutations NEVER enqueue, inject, or dispatch an LLM turn ("No routed sends" in Increment 2).

## 1. Unified Owner Mutation Transport (Desktop + Mobile)

All Increment 2 owner mutations flow through ONE owner handler (`ProjectsMutationService` in `kohaku/projects/mutations.py`), reachable via:
- **Desktop WebUI / HTTP:** `POST /api/projects/...` AND WebSocket `webui_request` via `WebUIMutationTransport.requestMutation(action, payload)` (`_WEBUI_MUTATION_ACTION_PATHS`).
- **Mobile App (owner scope only):** `MutationEnvelope` (`scope: "owner"`, `replay: "submit"`) registered in `kohaku/remote/contracts/operations-v1.json` + `mobile/contracts/operations-v1.json` + `mobile/contracts/desktop-parity.json`.
- **Idempotency key propagation:**
  - Every mutation accepts `operation_id: string` in its JSON body (or `X-Operation-Id` header on HTTP).
  - On Mobile, `ws_http.py` / `edge.py` MUST propagate `MutationEnvelope.id` into `operation_id` if the body does not already carry one (and reject a mismatch if both are supplied and differ).
  - Replaying the same `operation_id` with an identical canonical payload returns `200 OK` with `replayed: true` and the original saved receipt from `operation_receipts`.
  - Replaying the same `operation_id` with a different payload returns `409 Conflict` (`error: "payload_conflict"`).

## 2. Registered Owner Actions & Routes

Every route is `POST`, owner-authenticated, returns `application/json` with `Cache-Control: no-store`, and returns `503 {"error": "projects_unavailable", "detail": "..."}` when `WorkStore` is unavailable (never breaking chat/Stop).

| Action (`operations-v1.json` & `webui_request`) | Operation ID | HTTP POST Path | Purpose |
| --- | --- | --- | --- |
| `projects.project.create` | `projects.project.create` | `/api/projects/create` | Create a new project (`name`, optional `purpose`, `workspace_refs`) |
| `projects.outcome.create` | `projects.outcome.create` | `/api/projects/outcomes/create` | Create an outcome (`project_id`, `objective`, optional `criteria`) |
| `projects.outcome.update` | `projects.outcome.update` | `/api/projects/outcomes/update` | Accept, hold, unhold, reopen, or cancel an outcome (`project_id`, `outcome_id`, `expected_revision`, optional `disposition`, `held`, `next_action`) |
| `projects.assignment.attach` | `projects.assignment.attach` | `/api/projects/assignments/attach` | Live-link an existing compatible chat (`project_id`, optional `outcome_id`, `role`, `session_key`, optional `expected_origin`) — MUST pass WP-8 `ReusePolicy` & mark `ProjectMemoryGuard` |
| `projects.assignment.end` | `projects.assignment.end` | `/api/projects/assignments/end` | End an active link (`project_id`, `assignment_id`, `expected_revision`) — revokes assignment shared artifacts, retains memory exclusion |
| `projects.assignment.archive` | `projects.assignment.archive` | `/api/projects/assignments/archive` | Hide a quiet session on the Board or restore it (`project_id`, `assignment_id`, `archived`, `expected_revision`) — the link stays active; returns `409 worker_busy` while it runs or has an active dispatch claim |
| `projects.assignment.reconnect` | `projects.assignment.reconnect` | `/api/projects/assignments/reconnect` | After `/new` reset: atomically retire old link and create fresh link for the new `SourceOrigin` (`project_id`, `assignment_id`, `expected_revision`, `new_origin`) — transfers NO pending inputs, approvals, grants, or reply bindings |
| `projects.question.resolve` | `projects.question.resolve` | `/api/projects/questions/resolve` | Resolve an open work question and record its decision in ONE transaction (`project_id`, `question_entry_id`, `expected_revision`, `answer_value`, optional `selected_option_id`, `reason`, `direct_input_resolution`) |
| `projects.decision.correct` | `projects.decision.correct` | `/api/projects/decisions/correct` | Supersede an existing decision (`project_id`, `decision_entry_id`, `expected_revision`, `new_value`, optional `reason`) — flags ONLY dependent results/entries whose `input_versions_used` reference the superseded decision |
| `projects.artifact.share` | `projects.artifact.share` | `/api/projects/artifacts/share` | Share one immutable read-only file snapshot with a named active assignment (`project_id`, `target_assignment_id`, `source_session_key`, `source_path`, optional `label`, `media_type`, `ttl_seconds`) via WP-8 `SharedArtifactStore` |
| `projects.artifact.revoke` | `projects.artifact.revoke` | `/api/projects/artifacts/revoke` | Revoke a shared snapshot (`project_id`, `artifact_id`, optional `reason`) |

## 3. Request & Response Shapes

### Common Error Envelope (4xx / 5xx)
```json
{
  "error": "direct_input_conflict | revision_conflict | payload_conflict | reuse_denied | already_resolved | invalid_request | not_found | forbidden | projects_unavailable",
  "detail": "Human-readable explanation",
  "details": {}
}
```

### `projects.question.resolve`
Request:
```json
{
  "operation_id": "op_...",
  "project_id": "proj_...",
  "question_entry_id": "ent_...",
  "expected_revision": 1,
  "answer_value": "RM 25,000",
  "selected_option_id": "opt_25k",
  "reason": "Keep budget aligned with Q4 target",
  "direct_input_resolution": null
}
```
- `direct_input_resolution` (optional object when resolving after a `409 direct_input_conflict`):
  ```json
  {
    "disposition": "confirm_meaning | mark_unrelated",
    "observed_source_revision": 12,
    "observed_event_ids": ["evt_..."]
  }
  ```
- **Direct-input conflict (`409 Conflict`):** When canonical `SavedSourceReader` (or observed `UserInputCommitted` / `InjectionCommitted` / joined retries) shows intervening user input after the question's `source_revision` and `direct_input_resolution` does not cover that exact `observed_source_revision`:
  ```json
  {
    "error": "direct_input_conflict",
    "detail": "New direct input was sent in the linked chat after this question was asked.",
    "details": {
      "assignment_id": "asgn_...",
      "session_key": "websocket:drafting",
      "question_source_revision": 9,
      "current_source_revision": 12,
      "intervening_event_ids": ["evt_10", "evt_12"],
      "intervening_previews": ["Actually hold off until Friday"]
    }
  }
  ```
  The gateway NEVER forwards intervening direct input back to any worker.
- **Already resolved (`409 Conflict`):** If the question is already resolved with a different answer (not a replay of the same `operation_id`), return `error: "already_resolved"` with `details: { "decision_entry_id": "...", "decision_revision": 1, "current_value": "..." }` so the UI can direct the owner to **Correct decision**.
- **Success (`200 OK`):**
  ```json
  {
    "operation_id": "op_...",
    "replayed": false,
    "question_entry_id": "ent_q1",
    "decision_entry_id": "ent_d1",
    "decision_subject": "budget_ceiling",
    "decision_revision": 1,
    "decision_value": "RM 25,000",
    "readiness_label": "Budget saved · waiting for comparison",
    "dispatched": false
  }
  ```
  (`dispatched` is ALWAYS `false` in Increment 2.)

### `projects.decision.correct`
Request:
```json
{
  "operation_id": "op_...",
  "project_id": "proj_...",
  "decision_entry_id": "ent_d1",
  "expected_revision": 1,
  "new_value": "RM 22,000",
  "reason": "Reserve money for support"
}
```
Response (`200 OK`):
```json
{
  "operation_id": "op_...",
  "replayed": false,
  "prior_decision_entry_id": "ent_d1",
  "decision_entry_id": "ent_d2",
  "decision_subject": "budget_ceiling",
  "decision_revision": 2,
  "previous_value": "RM 25,000",
  "decision_value": "RM 22,000",
  "reason": "Reserve money for support",
  "flagged_entry_ids": ["ent_draft_v3"],
  "readiness_label": "Decision updated · 1 result needs review",
  "dispatched": false
}
```

### `projects.assignment.attach`
Request:
```json
{
  "operation_id": "op_...",
  "project_id": "proj_...",
  "outcome_id": "out_...",
  "role": "Drafting",
  "session_key": "websocket:drafting",
  "expected_origin": null
}
```
- If WP-8 `ReusePolicy` denies, return `409 Conflict` with `error: "reuse_denied"`, `detail`, and `details: { "reason_code": "...", "requires_fresh_session": true }`.
- Response (`200 OK`): `{ "operation_id", "replayed", "assignment": { ... } }`.

### `projects.assignment.end`
Request: `{ "operation_id", "project_id", "assignment_id", "expected_revision" }`  
Response (`200 OK`): `{ "operation_id", "replayed", "assignment": { ... }, "revoked_artifact_ids": ["shart_..."] }`.

### `projects.assignment.reconnect`
Request:
```json
{
  "operation_id": "op_...",
  "project_id": "proj_...",
  "assignment_id": "asgn_old",
  "expected_revision": 1,
  "new_origin": {
    "store_identity": "store-1",
    "session_key": "websocket:drafting",
    "incarnation": "inc-1",
    "generation": 2
  }
}
```
Response (`200 OK`):
```json
{
  "operation_id": "op_...",
  "replayed": false,
  "retired_assignment_id": "asgn_old",
  "assignment": { ... },
  "revoked_artifact_ids": ["shart_..."]
}
```

### `projects.project.create` / `projects.outcome.create` / `projects.outcome.update`
- `projects.project.create`: Request `{ "operation_id", "name", "purpose"?, "workspace_refs"? }` -> `{ "operation_id", "replayed", "project": { ... } }`
- `projects.outcome.create`: Request `{ "operation_id", "project_id", "objective", "criteria"? }` -> `{ "operation_id", "replayed", "outcome": { ... } }`
- `projects.outcome.update`: Request `{ "operation_id", "project_id", "outcome_id", "expected_revision", "disposition"?: "open"|"accepted"|"cancelled", "held"?: boolean, "next_action"?: string|null }` -> `{ "operation_id", "replayed", "outcome": { ... } }`

### `projects.artifact.share` / `projects.artifact.revoke`
- `projects.artifact.share`: Request `{ "operation_id", "project_id", "target_assignment_id", "source_session_key", "source_path", "label"?, "media_type"?, "ttl_seconds"? }` -> `{ "operation_id", "replayed", "artifact": { ... } }`
- `projects.artifact.revoke`: Request `{ "operation_id", "project_id", "artifact_id", "reason"? }` -> `{ "operation_id", "replayed", "artifact": { ... } }`

## 4. Additive Read-Projection Enrichments (Backward-Compatible)

Add optional fields (default `null` / `[]` / `false`) to existing projection models in `kohaku/projects/projection.py` and `webui/src/lib/projects-types.ts`:

- **`AttentionItemPayload`** (when `kind === "question"`):
  - `question_entry_id?: string | null`
  - `question_revision?: number | null`
  - `question_subject?: string | null`
  - `recipient_label?: string | null` (e.g. `"Drafting"`, `"Research"`)
  - `amount_or_value?: string | null`
  - `choices?: Array<{ id: string; label: string; value: string }>`
  - `allow_custom_answer?: boolean`
  - `intervening_direct_input?: { current_source_revision: number; event_ids: string[]; previews: string[] } | null`
- **`SessionAssignmentRowPayload`**:
  - `assignment_revision?: number`
  - `can_reconnect?: boolean` (true when `origin_status === "origin_reset"` and live origin is readable)
  - `current_live_origin?: SourceOriginPayload | null` (populated when `can_reconnect === true`)
  - `open_question?: AttentionItemPayload | null` (for linked chat banner!)
- **`OutcomeOverviewPayload`**:
  - `outcome_revision?: number`
  - `readiness_label?: string | null` (e.g. `"Budget saved · waiting for comparison"`, `"Ready to draft costs"`)
  - `flagged_review_count?: number`
- **`ProjectDetailResponse`**:
  - `decisions?: Array<{ entry_id: string; subject: string; value: string; revision: number; reason: string | null; prior_entry_id: string | null; updated_at: string }>`
  - `flagged_results?: Array<{ entry_id: string; assignment_id: string | null; summary: string; stale_reason: string; superseded_subject: string; used_revision: number; current_revision: number }>`
  - `shared_artifacts?: Array<{ id: string; target_assignment_id: string; label: string; byte_size: number; media_type: string; status: "active" | "revoked" | "expired"; created_at: string }>`
  - `mutations_enabled?: boolean` (true when Increment 2 owner mutations are active)

## 5. Parallel File Ownership (Increment 2 Wave 2)

| Track | Branch / Worktree | Owned Files (disjoint) |
| --- | --- | --- |
| **WP-7A** (Backend + Mobile contracts) | `feat/superagent-wp7a-backend-mobile` (`wp7a-backend-mobile`) | `kohaku/projects/mutations.py`, `kohaku/projects/invalidation.py`, `kohaku/projects/projection.py`, `kohaku/cli/gateway_runtime.py`, `kohaku/webui/ws_http.py`, `kohaku/remote/contracts/operations-v1.json`, `kohaku/remote/edge.py`, `kohaku/remote/operations.py`, `mobile/contracts/operations-v1.json`, `mobile/contracts/desktop-parity.json`, `tests/projects/test_owner_mutations.py`, `tests/webui/test_projects_mutations_http.py`, `tests/remote/test_mobile_projects_mutations.py` |
| **WP-7B** (WebUI shared decision UI & controls) | `feat/superagent-wp7b-webui` (`wp7b-webui`) | `webui/src/lib/projects-types.ts`, `webui/src/lib/api.ts`, `webui/src/components/projects/WorkQuestionCard.tsx`, `webui/src/components/projects/ProjectsView.tsx`, `webui/src/components/home/HomeView.tsx`, `webui/src/components/thread/ThreadShell.tsx`, `webui/src/App.tsx`, `webui/src/i18n/locales/*/common.json`, `webui/src/tests/work-question-card.test.tsx`, `webui/src/tests/projects-view.test.tsx`, `webui/src/tests/home-view.test.tsx` |

- Neither track modifies `kohaku/projects/store.py`, `kohaku/projects/__init__.py`, `kohaku/session/`, `kohaku/agent/loop.py`, or `kohaku/context/`.
- `WP-7A` does not edit `webui/`; `WP-7B` does not edit `kohaku/` or `mobile/contracts/`.
