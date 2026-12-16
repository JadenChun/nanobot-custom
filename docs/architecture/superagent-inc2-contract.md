# SuperAgent Increment 2 — Frozen Schema V2 & Parallel Wave 1 Contract

**Status:** Frozen for Increment 2 Wave 1 (`WP-6` and `WP-8` in parallel; `WP-7` follows in Wave 2).  
**Base branch:** `feat/superagent-inc2` (branched from verified `feat/superagent-inc1`).

## 1. Hard Build-Order & Isolation Rules

From `docs/architecture/superagent-implementation-plan.md`:

- **Privacy before live linking:** `WP-8` (reuse policy, memory/Dream exclusion, and shared artifacts) **must** be merged and verified before `WP-7` enables live linking or owner mutation routes.
- **Zero `kohaku.projects` imports in core runtime/context:**
  - `kohaku/session/*`, `kohaku/agent/loop.py`, `kohaku/agent/runner.py`, `kohaku/agent/tools/context.py`, and `kohaku/context/memory_pipeline.py` **must not** import `kohaku.projects`.
  - Cross-boundary wiring belongs only in `kohaku/cli/gateway_runtime.py` or `kohaku/projects/*`.
- **Zero parallel edits to `kohaku/projects/store.py`:**
  - Schema V2 tables and `WorkStore.run_read` / `WorkStore.run_write` / `run_read_sync` / `run_write_sync` are already landed on `feat/superagent-inc2`.
  - Neither `WP-6` nor `WP-8` needs to modify `kohaku/projects/store.py`.

## 2. Schema V2 Tables (`kohaku/projects/store.py`)

`CURRENT_SCHEMA_VERSION = 2` adds three additive tables to `work.db`:

1. **`operation_receipts`** (owned by `WP-6` for worker reports; reused by `WP-7` for owner mutations):
   - `operation_id TEXT PRIMARY KEY`
   - `operation_kind TEXT NOT NULL` (e.g. `'worker_report'`, `'resolve_question'`, `'correct_decision'`, `'attach_assignment'`, `'end_assignment'`, `'reconnect_assignment'`, `'update_outcome'`, `'share_artifact'`)
   - `project_id TEXT NULL` (FK -> `projects(id) ON DELETE RESTRICT`)
   - `actor_kind TEXT NOT NULL`, `actor_id TEXT NOT NULL`
   - `source_store_identity TEXT NULL`, `source_session_key TEXT NULL`, `source_incarnation TEXT NULL`, `source_generation INTEGER NULL`
   - `tool_execution_id TEXT NULL`
   - `payload_digest TEXT NOT NULL` (canonical SHA-256 of input payload: identical replay returns saved receipt; changed payload raises conflict)
   - `status TEXT NOT NULL CHECK (status IN ('committed', 'rejected'))`
   - `entry_id TEXT NULL`
   - `result_json TEXT NOT NULL`
   - `created_at TEXT NOT NULL`
   - Unique index `idx_operation_receipts_tool_exec` on `(source_store_identity, source_session_key, source_incarnation, source_generation, tool_execution_id) WHERE tool_execution_id IS NOT NULL`.

2. **`shared_artifacts`** (owned by `WP-8`):
   - `id TEXT PRIMARY KEY`, `project_id TEXT NOT NULL`, `target_assignment_id TEXT NOT NULL`
   - `source_store_identity`, `source_session_key`, `source_incarnation`, `source_generation`
   - `target_store_identity`, `target_session_key`, `target_incarnation`, `target_generation`
   - `source_path TEXT NOT NULL`, `snapshot_path TEXT NOT NULL`, `sha256_digest TEXT NOT NULL`, `byte_size INTEGER NOT NULL`
   - `media_type TEXT NOT NULL`, `label TEXT NOT NULL`, `shared_by_actor_id TEXT NOT NULL`
   - `status TEXT NOT NULL CHECK (status IN ('active', 'revoked', 'expired'))`
   - `revoked_reason TEXT NULL`, `expires_at TEXT NULL`, `created_at TEXT NOT NULL`, `revoked_at TEXT NULL`
   - FK `(project_id, target_assignment_id) REFERENCES assignments(project_id, id) ON DELETE RESTRICT`.

3. **`memory_exclusions`** (owned by `WP-8`):
   - `id TEXT PRIMARY KEY`, `store_identity TEXT NOT NULL`, `session_key TEXT NOT NULL`
   - `incarnation TEXT NULL`, `generation INTEGER NULL`
   - `reason TEXT NOT NULL` (`'project_linked'`, `'home_session'`, `'manual_exclusion'`)
   - `project_id TEXT NULL` (FK -> `projects(id) ON DELETE RESTRICT`)
   - `created_at TEXT NOT NULL`
   - Note: `MemoryGuard` checks **both** `memory_exclusions` **and** `assignments` (active and historical `active = 0`), failing closed if `WorkStore` cannot be queried.

## 3. Parallel File Ownership (Increment 2 Wave 1)

| Track | Branch / Worktree | Owned Files (disjoint) |
| --- | --- | --- |
| **WP-6** (Worker reports & receipts) | `feat/superagent-wp6-worker-reports` (`wp6-worker-reports`) | `kohaku/session/turn_writer.py`, `kohaku/agent/tools/context.py`, `kohaku/agent/runner.py`, `kohaku/projects/receipts.py`, `kohaku/projects/reporting_tool.py`, `tests/session/test_tool_execution_identity.py`, `tests/projects/test_reporting_tool.py` |
| **WP-8** (Reuse policy, memory/Dream exclusion, shared artifacts) | `feat/superagent-wp8-privacy-memory-shared` (`wp8-privacy-memory-shared`) | `kohaku/context/memory_pipeline.py`, `kohaku/agent/loop.py` (minimal eligibility-callback wiring only), `kohaku/cli/gateway_runtime.py` (wiring `MemoryGuard` into pipeline/search), `kohaku/projects/reuse_policy.py`, `kohaku/projects/memory_guard.py`, `kohaku/projects/shared_artifacts.py`, `tests/projects/test_reuse_policy.py`, `tests/projects/test_memory_isolation.py`, `tests/projects/test_shared_artifacts.py` |

- Neither track modifies `kohaku/projects/store.py`, `kohaku/projects/__init__.py` (we will export new public symbols at Wave 1 integration), or `webui/`.
- Neither track enables live linking or write HTTP/mobile routes (reserved for `WP-7` in Wave 2).

## 4. Shared Interfaces Prepared for WP-7 (Wave 2)

- **WP-6 exposes** (`kohaku/projects/receipts.py`):
  - `OperationReceipt` (Pydantic model), `OperationPayloadConflictError`, `canonical_payload_digest(payload)`
  - `record_receipt_in_tx(conn, ...)` and `get_receipt_by_operation_id(...)` / `get_receipt_by_tool_execution(...)`
  - `ReportWorkUpdateTool` in `kohaku/projects/reporting_tool.py` with factory/visibility helper `is_reporting_tool_eligible(...)` (linked active workers only; never main assistant, unassigned manual chats, or helpers).
- **WP-8 exposes**:
  - `ReuseDecision`, `ReusePolicy`, `evaluate_assignment_reuse(...)` in `kohaku/projects/reuse_policy.py`
  - `MemoryEligibilityChecker` protocol (in `kohaku/context/memory_pipeline.py`) + `ProjectMemoryGuard` in `kohaku/projects/memory_guard.py` (exposes `is_session_memory_eligible(...)`, `mark_session_excluded(...)`, `is_prompt_context_eligible(...)`)
  - `SharedArtifactRecord`, `SharedArtifactStore` in `kohaku/projects/shared_artifacts.py` (`share_snapshot(...)`, `read_snapshot(...)`, `revoke_for_assignment(...)`, `revoke_for_origin(...)`, `revoke_artifact(...)`, `cleanup_expired_and_revoked(...)`).
