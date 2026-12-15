# SuperAgent Increment 4 (WP-11, WP-12, WP-13 + Pre-Write Overlap) — Frozen Wave 1 Contract

**Status:** Frozen for Increment 4 Wave 1 (`wp11-session-ordering`, `wp12-dispatcher-overlap`, `wp13b-webui-dispatch` in parallel; `wp13a` HTTP/Mobile/Gateway integration + Exit Test 4 follows in Wave 2).  
**Base branch:** `feat/superagent-inc4` (branched from verified `feat/superagent-inc3`).  
**Hard rules:**
- `kohaku/session/*` and `kohaku/agent/loop.py` MUST NOT import `kohaku.projects`.
- Enable `start`, `steer`, and `next_turn` delivery independently via capability switches.
- Apply `checkout_overlap.py` checks BEFORE any write-capable coordinated dispatch.
- NEVER silently turn a rejected `steer` into `next_turn`, NEVER divert an ordinary direct user message or consume its detached `NextTurnPreferences`, and NEVER replay from absence of evidence.

---

## 1. Schema V4 (`kohaku/projects/store.py`)

`CURRENT_SCHEMA_VERSION = 4` adds `dispatch_attempts` to `work.db`:
- `action_id TEXT PRIMARY KEY`, `operation_id TEXT NOT NULL` (unique index `idx_dispatch_attempts_operation_id`)
- `project_id`, `outcome_id`, `step_id`, `step_revision` (partial unique index `idx_dispatch_attempts_step_claim` on `(project_id, step_id, step_revision) WHERE status NOT IN ('withdrawn', 'rejected')` — guarantees ONE active dispatch claim per step revision across devices!)
- `assignment_id`, `assignment_revision`, `mode` (`'start' | 'steer' | 'next_turn'`), `actor_kind`, `actor_id`
- Exact `SourceOrigin`: `source_store_identity`, `source_session_key`, `source_incarnation`, `source_generation`
- `target_run_id`, `target_turn_id`, `predecessor_turn_id`, `payload_digest`, `instruction`
- `required_inputs_json` (map of `subject -> required_revision` checked atomically during authorization against corrections!)
- `model_binding_json` (one-action bound preset/provider/locality/effort/fingerprint — leaves `NextTurnPreferences` untouched!)
- `status`: `'pending_claim' | 'claimed' | 'queued' | 'authorized' | 'consumed' | 'held' | 'rejected' | 'unconfirmed' | 'withdrawn'`
- `hold_reason`, `review_flagged`, `destination_receipt_json`, `created_at`, `updated_at`.

---

## 2. Decoupled Destination Queue Protocol (WP-11 <-> WP-12 Boundary)

Defined in `kohaku/session/routed_queue.py` (with zero `kohaku.projects` imports) and consumed structurally by `kohaku/projects/dispatcher.py`:

- **Pre-release gate type:**
  ```python
  PreReleaseGate = Callable[[RoutedInputRecord], Awaitable[PreReleaseDecision]]
  # PreReleaseDecision: allowed: bool, status: Literal["authorized", "held", "rejected", "unconfirmed"], reason: str | None, review_flagged: bool = False
  ```
- **`RoutedInputMode = Literal["start", "steer", "next_turn"]`**
- **`RoutedInputStatus = Literal["queued", "authorized", "consumed", "held", "rejected", "unconfirmed", "withdrawn"]`**
- **Durable destination record (`RoutedInputRecord`):**
  `action_id`, `session_key`, `owner_id`, `mode`, `source_origin` (`store_identity`, `session_key`, `incarnation`, `generation`), `instruction`, `payload_digest`, `predecessor_turn_id`, `target_run_id`, `target_turn_id`, `order_index` (position relative to direct input), `one_action_model_binding`, `status`, `receipt_id`, `followup_id`, `admitted_turn_id`, `hold_reason`, `created_at`, `updated_at`.
- **Operations on `DestinationRoutedQueue`:**
  - `submit_start(...)` -> verifies idle matching `SourceOrigin`, checks capacity bounds (`max_pending_per_owner`, `max_pending_per_session`), runs `pre_release_gate`, binds action to one admitted turn (never queues if busy!).
  - `submit_steer(...)` -> verifies exact active `target_run_id`, `target_turn_id`, and steer capability; retains `followup_id` through admission & consumption; runs `pre_release_gate` immediately before making guidance available; NEVER turns rejection into `next_turn`; records uncertain state on ambiguous false return for reconciliation.
  - `enqueue_next_turn(...)` -> persists durable record with predecessor, `SourceOrigin`, `action_id`, and `order_index` relative to direct input BEFORE acknowledging `queued`.
  - `release_next_eligible(session_key, *, pre_release_gate=...)` -> releases ONLY after verified clean predecessor settlement; Stop, replacement, unresolved direct input, or unknown effects transition record to `held`. Runs `pre_release_gate` while retaining queue position.
  - `withdraw_action(session_key, action_id)` -> atomic withdrawal if still unclaimed/queued; if already claimed/authorized/consumed, returns current durable receipt for reconciliation (never fakes Stop!).
  - `reconcile_session(session_key)` / `lookup_receipt(session_key, action_id)` -> recovers durable destination truth across restarts even with zero connected clients.

---

## 3. Owner Dispatch Wire Contract (`WP-13` — Desktop + Mobile + WebUI)

### Actions & Routes
| Action (`operations-v1.json` & `webui_request`) | HTTP POST Path | Scope | Replay |
| --- | --- | --- | --- |
| `projects.dispatch.confirm` | `/api/projects/dispatch/confirm` | `owner` | `submit` |
| `projects.dispatch.withdraw` | `/api/projects/dispatch/withdraw` | `owner` | `submit` |

### `projects.dispatch.confirm`
Request:
```json
{
  "operation_id": "op_...",
  "project_id": "proj_acme",
  "outcome_id": "out_1",
  "step_id": "step_cost_draft",
  "step_revision": 1,
  "assignment_id": "asgn_drafting",
  "assignment_revision": 2,
  "mode": "start | steer | next_turn",
  "instruction": "Draft the cost section using RM 22,000.",
  "required_inputs": { "budget_ceiling": 2 },
  "expected_origin": { "store_identity": "store-1", "session_key": "websocket:drafting", "incarnation": "inc-1", "generation": 1 },
  "target_run_id": null,
  "target_turn_id": null,
  "predecessor_turn_id": "turn_4",
  "model_binding": {
    "preset": "strata",
    "provider": "lmstudio",
    "model": "qwen2.5-32b",
    "locality": "local",
    "reasoning_effort": null,
    "config_fingerprint": "sha256:..."
  },
  "allow_manual_overlap_override": false
}
```
Response (`200 OK`):
```json
{
  "operation_id": "op_...",
  "replayed": false,
  "action_id": "act_...",
  "project_id": "proj_acme",
  "assignment_id": "asgn_drafting",
  "session_key": "websocket:drafting",
  "mode": "next_turn",
  "status": "pending_claim | claimed | queued | authorized | consumed | held | rejected | unconfirmed | withdrawn",
  "delivery_label": "Queued after turn 4",
  "hold_reason": null,
  "review_flagged": false,
  "destination_label": "Drafting",
  "model_label": "strata (Local)",
  "overlap_warning": null,
  "receipt": { "receipt_id": "rcpt_...", "admitted_turn_id": null, "followup_id": null }
}
```
Error codes (4xx/503):
- `409 duplicate_step_claim` (another device already claimed `(project_id, step_id, step_revision)`)
- `409 stale_required_input` (`Held · budget changed` — correction won the race!)
- `409 checkout_overlap_refused` (unproven overlapping writable root / Git checkout)
- `409 mode_disabled` (specific delivery mode `start`/`steer`/`next_turn` switch is off)
- `409 capacity_exceeded` (pending action bound exceeded for owner or session)
- `409 origin_mismatch` / `409 worker_busy` / `409 steer_unavailable` / `409 model_binding_changed` / `409 payload_conflict`
- `503 projects_unavailable`

### `projects.dispatch.withdraw`
Request: `{ "operation_id": "op_...", "project_id": "proj_acme", "action_id": "act_..." }`  
Response (`200 OK`):
```json
{
  "operation_id": "op_...",
  "replayed": false,
  "action_id": "act_...",
  "status": "withdrawn | authorized | consumed | unconfirmed | held",
  "withdrawn_before_claim": true,
  "reconciliation_requested": false,
  "delivery_label": "Withdrawn"
}
```

- `queued` and `held` attempts are always withdrawable. Held attempts count toward
  destination capacity until the owner withdraws them; they are never released
  automatically.
- Optional `"acknowledge_uncertain": true` (owner only; must be a JSON boolean, else
  `400`) closes an `unconfirmed` attempt as **not delivered, do not resend**. The
  attempt becomes `withdrawn` with the destination reason `marked_not_sent` and the
  label **`Marked not sent`**. This frees the session and the step claim, and the
  attempt is never replayed. It has no effect on `authorized` or `consumed`. The flag
  is part of the operation digest, so reusing an `operation_id` with a different flag
  value returns `payload_conflict`.

### Delivery Status Display Labels (WebUI & Projection)
- Pre-send: **`Ready`**
- After owner clicks confirm (in-flight): **`Send pending`**
- On durable `queued` receipt: **`Queued after…`** (only with durable receipt!)
- On `authorized` (`start` before worker start confirmed): **`Start authorized · awaiting worker`**
- On `consumed` (`steer`): **`Guidance applied`** (ONLY on verified consumption!)
- On `unconfirmed`: **`Delivery unconfirmed`**, with the owner action **`Mark as not sent`**
- On a failed or interrupted pre-release gate: **`Held · Projects unavailable`**,
  **`Held · authorization timed out`** or **`Held · authorization interrupted`**
- On restart with no destination receipt: **`Not admitted · interrupted before delivery`** (`rejected`)
- On `held` with stale input: **`Held · budget changed`** (or specific hold reason)
- On active Stop: **`Stopping`** until confirmed; stale Projects controls NEVER simulate Stop.

### Additive Projection Field (on `ProjectDetailResponse` / `SessionAssignmentRowPayload`)
- `dispatch_capabilities?: { start: boolean; steer: boolean; next_turn: boolean }`
- `active_dispatches?: DispatchStatusPayload[]` (matching the `projects.dispatch.confirm` response shape)

---

## 4. Parallel File Ownership (Increment 4 Wave 1 — 3 Disjoint Sessions)

| Track | Branch / Worktree | Owned Files (100% disjoint) |
| --- | --- | --- |
| **WP-11** (Destination-owned ordering, receipts & bounds) | `feat/superagent-wp11-session-ordering` (`wp11-session-ordering`) | `kohaku/session/input_attempt.py`, `kohaku/session/routed_queue.py`, `kohaku/agent/loop.py` (minimal wake/one-action-model admission hook only — ZERO `kohaku.projects` imports!), `tests/session/test_routed_queue.py`, `tests/session/test_input_attempt_evidence.py` |
| **WP-12** (Dispatcher, correction race & pre-write checkout overlap) | `feat/superagent-wp12-dispatcher-overlap` (`wp12-dispatcher-overlap`) | `kohaku/projects/checkout_overlap.py`, `kohaku/projects/dispatcher.py`, `tests/projects/test_checkout_overlap.py`, `tests/projects/test_dispatcher.py` |
| **WP-13B** (WebUI dispatch confirmation, withdrawal & delivery status UI) | `feat/superagent-wp13b-webui-dispatch` (`wp13b-webui-dispatch`) | `webui/src/lib/projects-types.ts`, `webui/src/lib/api.ts`, `webui/src/components/projects/DispatchStatusBadge.tsx`, `webui/src/components/projects/WorkProposalCard.tsx`, `webui/src/components/projects/ProjectsView.tsx`, `webui/src/components/home/HomeView.tsx`, `webui/src/i18n/locales/*/common.json`, `webui/src/tests/dispatch-controls.test.tsx`, `webui/src/tests/work-proposal-card.test.tsx` |

- None of the 3 Wave 1 tracks edit `kohaku/projects/store.py`, `kohaku/projects/__init__.py`, `kohaku/webui/ws_http.py`, `kohaku/cli/gateway_runtime.py`, or `mobile/contracts/` (those are wired cleanly in Wave 2 `WP-13A` + full Exit Test 4 once WP-11, WP-12, and WP-13B merge!).
