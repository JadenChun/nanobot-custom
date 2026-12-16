# SuperAgent Increment 1 — Wave 2 Wire & API Contract

**Status:** Frozen for Wave 2 parallel development (`WP-3 projection + WP-4` and `WP-5`)  
**Scope:** Read-only Projects overview & detail across Desktop and paired Mobile (`/mobile/v1`). No production write/link/seeding routes in Increment 1 (fixtures are created in test setup).

---

## 1. HTTP Endpoints

### `GET /api/projects/overview`
- **Mobile operation ID:** `projects.overview.read` (`scope: "chat.read"`, `replay: "none"`, `method: "GET"`)
- **Allowed query params:** `limit` (int, default `50`, max `100`), `cursor` (opaque string), `include_archived` (`"true"` | `"false"`, default `"false"`)
- **Response (`200 OK`, `application/json`):** `ProjectsOverviewResponse`
- **Errors:**
  - `401` / `403`: unauthorized or revoked token → client **must evict** cached overview and detail data immediately.
  - `503`: `{"error": "projects_unavailable", "detail": "..."}` when work store is unavailable → client shows stale/unavailable state without affecting chat or Stop.

### `GET /api/projects/{project_id}`
- **Mobile operation ID:** `projects.detail.read` (`scope: "chat.read"`, `replay: "none"`, `method: "GET"`)
- **Allowed query params:** `include_history` (`"true"` | `"false"`, default `"false"`)
- **Response (`200 OK`, `application/json`):** `ProjectDetailResponse`
- **Errors:** `401`, `403`, `404 {"error": "project_not_found"}`, `503 {"error": "projects_unavailable"}`.

---

## 2. WebSocket Invalidation Event (Content-Free)

Sent by the gateway bus subscriber to authorized Desktop and paired Mobile clients whenever project-relevant state changes (run state, direction, plan, approval, turn settlement, work fixture write, or access change):

```json
{
  "event": "projects_invalidated",
  "reason": "run_state",
  "project_ids": ["proj_abc123"]
}
```

- `reason`: `"run_state" | "direction" | "plan" | "approval" | "settlement" | "work" | "access"`
- `project_ids`: `string[] | null` (`null` means refresh full overview)
- Must be coalesced and content-free (never carries private titles, prose, or evidence).
- Missing an invalidation frame must be harmless because `useProjectsOverview` enforces finite freshness deadlines even on all-idle pages.

---

## 3. JSON Schema (Shared by Python WP-4 & TypeScript WP-5)

```ts
export type ModelLocality = "local" | "cloud" | "unknown";
export type OriginStatus = "verified" | "mismatch" | "missing" | "unknown";
export type LiveActivityState =
  | "running"
  | "waiting_approval"
  | "stopping"
  | "idle"
  | "unknown";
export type SettlementCoverageStatus =
  | "covered"
  | "unconfirmed"
  | "failed"
  | "stopped"
  | "interrupted"
  | "unknown"
  | "none";
export type EvidenceAvailability = "available" | "unavailable" | "none";

export interface ProjectsFreshnessPolicy {
  active_refresh_ms: number;  // default 5000
  idle_refresh_ms: number;    // default 30000
  active_stale_ms: number;    // default 10000 (2 missed active intervals)
  idle_stale_ms: number;      // default 60000 (2 missed idle intervals)
}

export interface SourceOriginPayload {
  store_identity: string;
  session_key: string;
  incarnation: string;
  generation: number;
}

export interface ApprovalTargetPayload {
  approval_id: string;
  control_session_key: string;
  session_key: string;
  session_incarnation: string | null;
  run_id: string | null;
  turn_id: string | null;
  effect_id: string | null;
  generation: number | null;
  kind: "native" | "external_harness" | "delegated_child";
  tool_name: string | null;
  summary: string;
  command: string | null;
  save_exclusion_command: string | null;
  child_id: string | null;
}

export interface AttentionItemPayload {
  id: string;
  kind: "question" | "review" | "approval";
  project_id: string;
  project_name: string;
  outcome_id: string | null;
  assignment_id: string | null;
  session_key: string | null;
  chat_id: string | null;
  title: string;
  prompt: string;
  created_at: string | null;
  approval_target: ApprovalTargetPayload | null;
}

export interface SessionLiveActivityPayload {
  state: LiveActivityState;
  direction: string | null;
  direction_sequence: number | null;
  run_id: string | null;
  turn_id: string | null;
  started_at: number | null;
  can_stop: boolean;
}

export interface SessionProgressPayload {
  last_result_summary: string | null;
  last_result_at: string | null;
  next_action: string | null;
  settlement_status: SettlementCoverageStatus;
  last_settled_at: string | null;
  last_settled_disposition: "completed" | "failed" | "stopped" | "interrupted" | null;
  evidence_status: EvidenceAvailability;
}

export interface SessionAttentionPayload {
  external_wait: string | null;
  open_questions: AttentionItemPayload[];
  pending_approvals: ApprovalTargetPayload[];
  needs_review_reason: string | null;
}

export interface SessionAssignmentRowPayload {
  assignment_id: string;
  project_id: string;
  outcome_id: string | null;
  role: string;
  session_key: string;
  chat_id: string | null;
  title: string;
  origin: SourceOriginPayload;
  origin_status: OriginStatus;
  model_preset: string | null;
  model_locality: ModelLocality;
  live_activity: SessionLiveActivityPayload;
  progress: SessionProgressPayload;
  attention: SessionAttentionPayload;
}

export interface OutcomeOverviewPayload {
  id: string;
  project_id: string;
  objective: string;
  criteria: string;
  disposition: "open" | "accepted" | "cancelled";
  held: boolean;
  next_action: string | null;
  revision: number;
  sessions: SessionAssignmentRowPayload[];
}

export interface ProjectCountsPayload {
  open_outcomes: number;
  accepted_outcomes: number;
  cancelled_outcomes: number;
  active_runs: number;
  needs_attention: number;
}

export interface ProjectOverviewPayload {
  id: string;
  name: string;
  purpose: string;
  workspace_refs: string[];
  archived: boolean;
  revision: number;
  summary: string;
  counts: ProjectCountsPayload;
  attention_items: AttentionItemPayload[];
  outcomes: OutcomeOverviewPayload[];
  project_sessions: SessionAssignmentRowPayload[];
}

export interface ProjectsOverviewResponse {
  observed_at: string;
  freshness: ProjectsFreshnessPolicy;
  has_active_runs: boolean;
  active_run_count: number;
  needs_attention_count: number;
  top_attention: AttentionItemPayload | null;
  projects: ProjectOverviewPayload[];
  next_cursor: string | null;
  total_projects: number;
}

export interface ProjectDetailResponse {
  observed_at: string;
  freshness: ProjectsFreshnessPolicy;
  project: ProjectOverviewPayload;
  historical_assignments: SessionAssignmentRowPayload[];
}
```

---

## 4. Kohaku Home Navigation State Contract (WP-5)

- Persist `home_session_key: string | null` inside the existing owner-scoped sidebar state (`/api/webui/sidebar-state` / `SidebarState`) so Desktop and paired Mobile resolve the same stable Home conversation.
- **Lazy allocation:** Viewing Home or Projects never creates a session. First user input in an empty Home allocates a normal WebUI session once via existing chat creation and records `home_session_key`.
- **Reset / Delete / Archive:**
  - Archiving hides Home from the sidebar list; clicking **Kohaku** (`⌘⇧O`) still returns to Home.
  - Resetting (`/new`) keeps the Home route and invalidates old draft bindings keyed by full origin.
  - Deleting Home clears `home_session_key` and shows an empty Home until the next input.
- **Manual chats:** `Chats +` creates a fresh ordinary manual chat independently of Home.
