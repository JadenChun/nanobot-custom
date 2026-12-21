# Kohaku work dispatch and Work status

Proposed repair plan for revision `eaa8b8635`. The desktop rail is the selected design. Mobile uses the same information in an expandable summary.

## Expected behavior

The owner can see what each session does, what stopped, and what needs attention. The only action button in Work status is **Accept** for a valid manual dispatch. Selecting a session opens its chat. Projects keeps the detailed controls for dismissal, withdrawal and delivery review. Chat and Projects keep their existing runtime approval controls.

The gateway owns proposal validation and dispatch. The destination session owns admission and execution. The assistant and all views read the same facts.

## Starting evidence

| Observation | Repair |
| --- | --- |
| A completed worker and its final report shared a run ID. The turn IDs differed. The overview returned `unconfirmed`. | 1 |
| Two next-turn proposals lacked a predecessor and a step ID. Neither reached the dispatcher. The saved warning did not identify the failed check. | 2 |
| The overview marked all 14 presentations resolved. The WebUI test for five distinct proposals returned one. | 3 |
| The fresh launch depends on a separate chat send from the client. The latest observed launch succeeded. | 4 |
| The desktop rail counts approval waits as running. The mobile summary can describe unknown sessions as idle. | 5 |

The latest commit already changes interruption recovery and sidebar synchronization. Preserve its successful continuation and navigation behavior. Check the remaining failure cases below.

## 1. Match worker reports to the correct turn

**Scope** — [agent loop](../../kohaku/agent/loop.py), [reporting tool](../../kohaku/projects/reporting_tool.py), [projection](../../kohaku/projects/projection.py).

- Pass the admitted root turn ID to worker reporting for direct and routed work. Keep the internal tracing ID separate.
- Keep the checks for session origin, assignment, run, turn, revision and final coverage. Preserve existing behavior for sessions without a turn ID.
- Reconcile older records only when durable evidence identifies one exact turn. Leave ambiguous results unconfirmed. Never rerun a task to repair its display.

**Done when** the overview recognizes a matching final report after reload. A different turn, an earlier assignment or an intermediate note cannot confirm the result.

## 2. Align eligibility, permission and recovery

**Scope** — [assistant tools](../../kohaku/projects/assistant_tools.py), [reuse policy](../../kohaku/projects/reuse_policy.py), [dispatcher](../../kohaku/projects/dispatcher.py), [session recovery](../../kohaku/session/recovery.py), [creation](../../kohaku/projects/creation.py).

- Return an available action or a specific reason and safe next step. Use the same decision for the assistant, Home and Projects.
- Require an eligible idle destination for start, an exact live target for steering and a verified predecessor for the next turn.
- If the target changes, invalidate the action. Never substitute a different session, mode, model, folder or predecessor.
- Separate permission to dispatch from folder access and runtime tool approval. A project folder reference alone cannot establish owner permission to write.
- Keep manual confirmation as the default. Honor automatic launch only for a new session with verified prior folder authorization and current owner policy.
- Keep eligibility and overlap checks read-only. Before recovery, reserve the action and validate the exact interrupted turn under the session owner's lock.
- Preserve unresolved effects and checkpoints. Match the transcript tail to its turn before closing it. Keep the existing direct continuation path.

**Done when** a missing predecessor produces a clear explanation without an Accept button. A rejected overlap or stale confirmation leaves recovery intact. A valid continuation does not repeat a tool. An owner can still approve an exact runtime request independently.

## 3. Track proposals by identity across devices

**Scope** — [work store](../../kohaku/projects/store.py), [presentations](../../kohaku/projects/presentations.py), [projection](../../kohaku/projects/projection.py), [proposal extraction](../../webui/src/lib/workProposals.ts), [app](../../webui/src/App.tsx).

- Persist the confirmed scope of each proposed action before offering it. Bind the proposal ID to the owner, source, target, instruction, model and relevant revisions.
- Return pending proposals from the gateway. Use the transcript as display history. Stop inferring resolution from project activity, role or timestamps.
- Record acceptance, dismissal, expiry or explicit replacement against one proposal ID. Keep the linked dispatch receipt visible after acceptance.
- Deduplicate repeated deliveries of the same ID. Apply display limits after filtering. Keep distinct requests for the same role and outcome accessible.
- Use an additive work-store migration. Preserve existing claims and receipts. Treat legacy cards without verifiable bindings as history. Never launch them during migration.

**Done when** two requests for the same role survive refresh on both devices. Handling one leaves the other pending. A later clarification has no effect on either. The existing five-ID regression passes.

## 4. Give the gateway responsibility for fresh launches

**Scope** — [creation](../../kohaku/projects/creation.py), [lifecycle](../../kohaku/projects/lifecycle.py), [gateway dispatch](../../kohaku/projects/gateway_dispatch.py), [destination queue](../../kohaku/session/routed_queue.py), [proposal card](../../webui/src/components/projects/WorkProposalCard.tsx).

1. Show the instruction, destination, folder, model locality and any replacement before approval. Bind confirmation to that exact proposal revision.
2. Claim the proposal once across devices. Reuse the launch reservation to allocate and link one session.
3. Submit its instruction through the existing dispatcher and destination queue. Link the reservation, action, receipt and admitted turn.
4. After a disconnect or restart, reconcile the same action. If delivery is uncertain, show that state and withhold automatic retries.
5. Remove the separate chat send and automatic launch effect from Home. Keep ordinary empty session creation independent.

Use an explicit operation or capability for creation with dispatch. Preserve the existing creation-only contract for older clients. Prevent an older client from sending a second first message. Update Desktop and Mobile contracts, owner checks and replay handling together.

**Done when** simultaneous confirmations create one assignment and one admitted instruction. Closing Home after acceptance does not stop delivery. A lost acknowledgement cannot cause a duplicate send. A linked session alone never appears as running.

## 5. Make Work status easy to scan

**Scope** — [Home](../../webui/src/components/home/HomeView.tsx), [mobile summary](../../webui/src/components/projects/LiveWorkStrip.tsx), [shared formatting](../../webui/src/components/projects/project-format.ts), [Projects](../../webui/src/components/projects/ProjectsView.tsx), [assistant context](../../kohaku/projects/context_provider.py).

Group sessions by project. Give each row a readable session name, explicit status, short progress sentence and last meaningful update time. Use text and an icon with each color. Keep the full instruction and required disclosures accessible before acceptance.

| Evidence | Work status display |
| --- | --- |
| Valid proposal with manual confirmation pending | **Needs approval** with one **Accept** button |
| Missing binding, changed target or disabled mode | **Cannot dispatch** with the reason and next step |
| Owner accepted, destination has not acknowledged | **Sending** while the request is in progress. **Delivery unconfirmed** if its outcome becomes uncertain. |
| Durable queue receipt or authorization | **Queued** or **Starting**, according to the receipt |
| Live execution | **Running** with the latest safe description |
| Runtime approval, open question or external dependency | **Needs tool approval**, **Needs your answer** or **Waiting on external work** |
| Stop requested or execution ended early | **Stopping**, **Stopped**, **Interrupted** or **Failed**, according to the session owner |
| Completed turn | **Completed** with its verified result, or **Run ended · result unconfirmed** |
| Stale connection or unavailable evidence | **Last known status** with time, or **Status unknown**. Disable dispatch until refresh. |

Show pending work separately from the active turn when both exist. A queued follow-up must not hide a running session. Count only actual running sessions as running. Keep interrupted work visible on mobile. Avoid repeated model labels, raw identifiers and management buttons in normal rows.

**Done when** the desktop rail and mobile summary agree after focus, resume and reconnect. A long title wraps without clipping at 320 px. Keyboard and touch users can open a chat without accepting a proposal. Acceptance removes the button immediately and preserves the row until the gateway reports the outcome.

## Delivery and verification

Deliver each numbered repair separately. Start with the turn ID correction. Define the shared state and reason fields in repair 2. Use them for the UI while the proposal and launch changes proceed. Release the new confirmation flow only after both gateway and client support it.

| Change | Focused checks |
| --- | --- |
| 1 | Worker reporting, input receipts and project projection. Follow one real admission through reporting and settlement in an isolated workspace. |
| 2 | Assistant tools, reuse policy, recovery, overlap refusal and owner permissions. |
| 3 | Work-store upgrade and reopen, proposal extraction, Home, Projects and cross-device replay. |
| 4 | Creation recovery, dispatch interruption matrix, Desktop HTTP and Mobile owner mutation tests. Include a disconnect between linking and first admission. |
| 5 | Home, dispatch controls, shared formatting and overview refresh. Inspect wide and narrow layouts with stale, blocked and concurrent work. |

Use existing focused tests first. For new behavior cases, use a separate requirements-only session under the repository instructions. Follow the [migration validation rules](../migration/p6-error-attribution.md) for repair batches. Keep source hashes, matched checker environments and before-and-after reports. Reject new diagnostic signatures across all files.

If delivery evidence becomes unreliable, suspend new coordinated sends. Preserve ordinary chat, targeted Stop and receipt inspection. Reconcile existing attempts before resuming. Do not replay historical proposals or silently switch to a client chat send.
