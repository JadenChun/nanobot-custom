# Kohaku Plans & Pending Work Index

Use this index to find **not-yet-implemented** designs, pending improvements, and active plans. Existing file paths are kept intact so cross-references do not break.

## Pending / Planned Work

| Topic | Status | Area | Summary | Document |
| --- | --- | --- | --- | --- |
| Project files across model and harness changes | `planned` | `projects`, `sessions`, `harness` | Keep the working folder, project instructions and file locations consistent across model changes and resumed work. | [Implementation plan](project-workspace-continuity.md) |
| Chrome browser and profile selection | `planned` | `desktop`, `agent`, `webui`, `remote` | Use one Chrome engine with device-local profiles, background operation, and interactive viewing. | [Implementation plan](chrome-browser.md) |
| Response stream cleanup and live checklist revisions | `in-progress` | `agent`, `sessions`, `webui` | Remove duplicate updates, isolate task context, and revise working steps and formal plans when the approach changes. | [Implementation plan](live-checklist-revisions.md) |
| Kohaku Home clear chat and history | `in-progress` | `sessions`, `webui`, `mobile` | The owner can browse past conversations by date. The Home agent can search them on demand. | [Implementation plan](kohaku-home-clear-chat.md) |
| Android session notifications | `in-progress` | `mobile`, `remote`, `webui` | Send encrypted alerts through FCM and restore session state after sleep. | [Implementation plan](android-session-notifications.md) |
| WebUI duplicate / Desktop-only cleanup | `planned` (needs scoping doc) | `webui`, `desktop` | `desktop/electron/` is already the single desktop shell; remaining work is scoping any obsolete WebUI-only code vs. the shared Desktop/Mobile UI in `webui/` (and keeping Desktop build docs clear). | *(needs doc)* |
| Reusable WebUI / Desktop visual test harness (Playwright) | `planned` (needs scoping doc) | `webui`, `desktop`, `testing` | Add a standard real-browser harness (`webui/e2e/` + `bun run test:e2e`) with mocked WS/REST fixtures for desktop (`1280×800`) and mobile (`390×844`) viewports, console-error checks, and screenshots — so agents verify UI work consistently instead of building throwaway harnesses. Keep `desktop/electron` `bun run smoke` for full Electron + gateway lifecycle checks. | *(needs doc)* |
| SuperAgent defect improvements | `review` (check against current `staging`) | `superagent` | Follow-up defects left open after the SuperAgent merge-blocker fixes. | [superagent-defect-improvements.md](../architecture/superagent-defect-improvements.md) |
| Hybrid cloud + local model cooperation | `design-notes` | `agent`, `providers`, `context`, `delegation` | Research direction for using local models as high-concurrency read-only research/summarization helpers to keep the cloud model's context clean and cost-effective. | [hybrid-cloud-local-cooperation.md](hybrid-cloud-local-cooperation.md) |
| Context compaction improvements | `in-progress` | `context`, `sessions`, `agent` | Phase 1 (`search_session_history` + `read_history_span`) and Phase 2 (append-only tiered checkpoint segments preserving prefix cache) implemented. Remaining: Phase 3 large-window threshold tuning/eval. | [context-compaction-improvements.md](context-compaction-improvements.md) |

## Research & Comparisons

| Topic | Area | Document |
| --- | --- | --- |
| Orca Bots & T3 Code comparison | `superagent` | [superagent-orca-t3code.md](../superagent-orca-t3code.md) |
| SuperAgent compared with herdr | `superagent` | [superagent-herdr-comparison.md](../architecture/superagent-herdr-comparison.md) · [triage note (H5 shipped in `02c61b5ae`)](../architecture/superagent-herdr-improvements-plan.md) |
| Original SuperAgent research & session direction | `superagent` | [superagent-research-and-session-direction.md](../superagent-research-and-session-direction.md) |
| Work tracking architecture research | `superagent`, `projects` | [work-tracking.md](../architecture/work-tracking.md) |
| Projects, work tracking & session routing | `superagent`, `projects` | [superagent-projects-and-routing.md](../superagent-projects-and-routing.md) |
| Open-source agent skills & harness study (`pstack`, `billion-context`, `oh-my-pi`) | `agent`, `context`, `delegation`, `skills` | [open-source-agent-skills-study.md](open-source-agent-skills-study.md) |

## Canonical Designs & Implemented Records

| Topic | Document |
| --- | --- |
| Source ownership & runtime flow | [architecture.md](../architecture.md) |
| SuperAgent architecture (v3) | [superagent.md](../architecture/superagent.md) |
| Home permissions, MCP access & standalone chats | [Implementation and checks](home-and-standalone-sessions-plan.md) · [Design](../architecture/superagent-home-permissions-and-adhoc-sessions.md) |
| SuperAgent implementation plan & Inc 1–5 contracts | [superagent-implementation-plan.md](../architecture/superagent-implementation-plan.md) · `docs/architecture/superagent-inc*-contract.md` |
| Desktop browser panel (merged in PR #46, `6a286f4d3`) | [desktop-browser-panel-plan.md](../desktop-browser-panel-plan.md) |
| Permission model review (Phases 1–3 implemented) | [permission-model-review.md](../architecture/permission-model-review.md) |
| Kohaku Board v1 design & plan | [board.md](../architecture/board.md) · [board-implementation-plan.md](../architecture/board-implementation-plan.md) |
| Coding harness session design | [coding-harness-session-design.md](../architecture/coding-harness-session-design.md) |
| External harness standardization (Antigravity ACP & Claude Code SDK) | [external-harness-standardization.md](external-harness-standardization.md) |
| Shared engineering playbook skills (`engineering-mode`, `verify-and-unslop`) | [engineering-playbook-skills.md](engineering-playbook-skills.md) · [`kohaku/skills/`](../../kohaku/skills/README.md) |
| Work-type / role-based model routing foundation | [role-based-model-routing.md](role-based-model-routing.md) |
| Managed process control plane | [managed-process-control-plane-design.md](../architecture/managed-process-control-plane-design.md) |
| Chat page history & composer design | [gui-session-history-design.md](../architecture/gui-session-history-design.md) |
| A3 architecture record (frozen) | [a3/README.md](../architecture/a3/README.md) |

## Conventions for New Docs

1. Put new **pending plans and design notes** in `docs/roadmap/` (note: `docs/plans/` is gitignored for local scratch plans) and add a row to the **Pending / Planned Work** table above.
2. Start every plan/design note with a short header:
   ```markdown
   Status: design-notes | planned | in-progress | implemented | archived
   Area: superagent | webui | permissions | mcp | desktop | mobile | ...
   Updated: YYYY-MM-DD
   ```
3. When work lands, update `Status` to `implemented`, move the entry out of **Pending / Planned Work**, and link it from the relevant canonical doc in `docs/architecture/`.
4. Keep `docs/README.md` focused on user guides and references.
