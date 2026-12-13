# Increment 5 handoff — create and replace sessions

Start from `feat/superagent-inc5`. Read the [implementation plan](superagent-implementation-plan.md#increment-5--create-and-replace-sessions),
[replacement sequence](../superagent-projects-and-routing.md#replacing-just-the-drafting-session)
and [checkout rules](../superagent-projects-and-routing.md#two-coding-sessions-in-one-checkout).
The following prompts define two independent first-wave tasks. Integration follows both.

## WP-14 · Session lifecycle

Use `codex/superagent-wp14-lifecycle`. Own `kohaku/projects/lifecycle.py`,
`kohaku/projects/store.py`, allocator changes under `kohaku/session/` and corresponding
lifecycle, migration and allocator tests. Keep session code independent of Projects.

1. Add the V4 → V5 migration for owner-scoped launch reservations. Bind a request
   ID to an immutable digest of the confirmed inputs. Reject changed payloads on
   replay. Reserve a predecessor revision before allocation so only one contender wins.
2. Persist the same identity at the allocator. Create one ordinary Sandbox session
   with the verified title, preset, effort and scope. Recover it by identity after
   a lost reply. Keep an unknown allocation on hold and an allocated but unlinked
   session visible for reconciliation. Do not start a turn.
3. Recheck origin, revision, permitted inputs and history eligibility. Hold old
   deliveries and resolve pending admissions and active writers before handoff.
   Retire the old assignment and activate its successor in one work transaction.
   Keep old evidence attributed and direct chat accessible. Never copy history,
   approvals, queues, steers, execution leases or file grants.
4. Test upgrades with existing dispatch receipts, concurrent replacements, late
   reports, and process loss before and after allocation and before linking.
   Reopen real stores and assert a single allocation and current successor.

Accept an already verified workspace scope. Leave Git operations to WP-15 and
transport, public exports, UI and dispatch wiring to integration.

## WP-15 · Explicit Git worktree creation

Use `codex/superagent-wp15-worktree`. Own `kohaku/projects/worktree.py`,
`kohaku/projects/checkout_overlap.py` and their focused tests. Keep the existing
overlap assessment API compatible with WP-12.

1. Prepare a preview of the canonical source checkout, base commit, proposed
   branch and new destination. Surface shared refs, databases, ports and outputs,
   plus integration and cleanup responsibilities.
2. Require explicit owner confirmation for the exact preview. Revalidate it
   before creation. Reject changed or unproven paths, existing unrelated
   destinations, branch collisions and stale bases. Do not force, merge, clean
   or delete. Reconcile a lost reply against Git's worktree inventory.
3. Return the verified checkout root and branch for integration. Creation grants
   no session access and starts no work. Preserve refusal for unknown writers,
   active helpers and processes without adding a global execution lock.
4. Test with disposable repositories, including linked checkouts, symlink
   aliases, competing requests, lost replies and isolated edits. Verify the
   original checkout, including uncommitted files, is unchanged.

## Integration and Exit Test 5

Merge both reviewed tracks into `feat/superagent-inc5`. Wire owner operations,
reconciliation and projection through Projects, Desktop and paired Mobile.
Keep both operation manifests, edge allowlists and desktop parity in sync.
Use shared UI controls and translations. Reconcile after Desktop hide/focus
and Mobile sleep/reconnect without replaying a creation request.

Require fresh scope authorization for the verified checkout. Confirm any
initial instruction separately or bind it to the exact original confirmation.
Use WP-11–13 for delivery. Preserve all existing dispatch switches.

Run [Exit Test 5](superagent-implementation-plan.md#wp-15--handle-shared-edits-and-evaluate-automation-separately)
across both stores and real temporary Git repositories. Include scoped Stop,
ordinary helpers with one busy inference slot, direct access, sandbox and
approval checks. Record results before marking the increment complete.
Keep automatic continuation disabled.
