# Desktop browser panel: implementation plan

> **Historical plan.** This document records the original Electron panel design. The status below describes the original proposal.
> See the [current browser architecture](architecture/browser.md) and [Chrome migration plan](roadmap/chrome-browser.md) for subsequent work.

Status: ready for implementation, revised 2026-12-18 after review and the bounded Spike 2.
Design base: `staging` at `ad704730e`; workspace rechecked at `059da9bb2`. Electron shell,
SuperAgent, desktop zoom and context menu are merged. Only throwaway feasibility code has run;
no production feature is implemented. Initial hidden-view capture remains an implementation
acceptance gate, described below.

## Goal

The agent's browser runs inside Kohaku Desktop instead of opening Chrome on the machine. The
user sees it live in the right panel (and in the floating preview), and can click and type in
it, for example to sign in. The agent and the user share one Kohaku browser profile, separate
from the user's own Chrome profile.

Non-goals for the first release: the user's real Chrome profile (stays available through the
existing `cdp_url` setting), cookie import, downloads and uploads, more than one tab per
session, request interception (`network route`), DevTools.

## Decisions

| Topic | Decision | Why |
| --- | --- | --- |
| Engine | An Electron `WebContentsView` per root Kohaku session, in its own persistent partition `persist:kohaku-browser` | Real Chromium in the panel. OpenCode does the same (`packages/gui-plugins/src/browser/chromium.ts`). |
| Agent control | Keep the `agent_browser` tool and agent-browser CLI. Point it at a page-level CDP socket that the desktop app serves for that session's view only. | Spike 1 showed every command it tried works this way. The Python tool changes little. |
| Isolation | Every CDP message goes through a filter in the Electron main process: an allowlist of individual methods, target filtering, and URL checks. The browser session also blocks requests at the network layer. | Electron's `webContents.debugger` sees every page in the app, and CDP navigation skips Electron's navigation events (review finding 2). |
| Handoff to the gateway | A new desktop adapter command writes a private descriptor file next to the state file of the gateway the app started or attached to | Works for both gateway kinds. No secret passes through the chat page or the environment. |
| One browser per session | Views are keyed by the root session key. Delegated children share their parent's view. | SuperAgent runs sessions at the same time. Today every session shares agent-browser session `default`; children already share the parent's browser. |
| No desktop app running | Fall back to today's behavior: `cdp_url` if set, else the isolated agent-browser session | No regression for cron, a CLI-only gateway or mobile-only use. |
| Mobile and floating preview | Frames captured by the Electron main process from the same view, relayed through the existing Live View events | A native view exists only in the desktop window. A second CDP client would fight the agent's over one debugger session. |

## Evidence so far

### Spike 1 (2026-12-18)

A throwaway Electron 45.7.0 app (the shipped version) held a hidden browser window and a hidden
"chat" window with a fake secret. A loopback bridge forwarded one WebSocket to
`webContents.debugger` of the browser window, behind a random token in the path. agent-browser
0.45.0 was pointed at `ws://127.0.0.1:<port>/devtools/page/<token>`.

- snapshot with refs, click, fill, eval, screenshot and `open` worked, with the window hidden.
- A wrong token got a 403. A connection with an `Origin` header was refused.
- **Leak:** without filtering, `tab list` showed the chat window with its URL, and a fresh
  agent-browser session picked the chat window as its active tab.
- CDP methods used: `Accessibility.enable`, `Accessibility.getFullAXTree`, `Browser.getVersion`,
  `DOM.enable`, `DOM.getContentQuads`, `DOM.getNodeForLocation`, `DOM.resolveNode`,
  `Input.dispatchMouseEvent`, `Input.insertText`, `Network.enable`, `Page.captureScreenshot`,
  `Page.enable`, `Page.getFrameTree`, `Page.getLayoutMetrics`, `Page.navigate`,
  `Runtime.callFunctionOn`, `Runtime.enable`, `Runtime.evaluate`, `Runtime.releaseObjectGroup`,
  `Runtime.runIfWaitingForDebugger`, `Target.attachToTarget`, `Target.getTargets`,
  `Target.setAutoAttach`, `Target.setDiscoverTargets`, `WebMCP.enable`.

The same commands worked against a page socket of a plain headless Chrome, so the page-socket
path is a supported agent-browser mode.

### Review (2026-12-18)

An independent review of the first draft, with probes on Electron 45.7.0 and agent-browser
0.45.0, found these problems. The sections below are revised for each.

1. Allowing whole CDP domains let `DOM.setFileInputFiles` attach a local file that the page
   then read. `Network.getCookies`, `deleteCookies` and `clearBrowserCache` also passed.
2. CDP `Page.navigate` to `file:` loaded the file without firing `will-navigate`,
   `will-frame-navigate` or `will-redirect`. An exact-origin gateway check also misses
   `localhost` versus `127.0.0.1`, and `fetch`, iframes and WebSockets are not navigations.
3. Tool results include the full `command` and `cdp_url` (`agent_browser.py` result metadata),
   so a page token would reach the transcript. `get cdp-url` prints it. The config-owned option
   list does not block `connect`, `--auto-connect`, `--profile`, `--state` or `close --all`.
4. The agent-browser daemon keeps its socket open between commands and reconnects when the URL
   changes, so "one connection at a time" with a fresh token per call breaks it.
5. Take-over that only blocks input still lets `Runtime.evaluate` and snapshots read what the
   user types while signing in.
6. Gateway instances share one `run/` directory and differ by file stem, so a fixed descriptor
   name collides. A foreground gateway resolves its instance without the workspace, unlike the
   adapter.
7. The chat window also loads the setup page, so a view placed only by the WebUI can outlive
   its page. The overlay list missed `AlertDialog`, `Tooltip` and direct Radix dialogs. A static
   preload cannot know the backend capability by itself.
8. The bridge had no way to push status, so user navigation, take-over and crashes never
   reached the gateway. Stop on a tile only reaches computer use (`computer_use_ws.py`).
9. Delegated browser tools are read-only; a private view would start blank and be useless.
10. The new zoom shortcuts (`lifecycle.ts`) and edit context menu (`context-menu.ts`) attach to
    the chat window only, and macOS menu zoom may act on the focused browser view.

## Architecture

```
 WebUI (chat page, gateway origin)                Electron main
 ┌───────────────────────────────┐   IPC          ┌──────────────────────────────────────┐
 │ Browser panel tab             │ browser:place  │ BrowserHost                          │
 │  placeholder rect, address    ├───────────────►│  views: root session key → view      │
 │  bar, take-over button        │ browser:event  │  park window (hidden) / main window  │
 │                               │◄───────────────┤  network block on browser session    │
 └──────────────┬────────────────┘                │  CdpBridge: loopback HTTP + WS       │
                │ WebSocket (existing)            │   POST /views, DELETE, GET           │
 ┌──────────────▼────────────────┐                │   WS /events       (host token)      │
 │ Gateway                       │  HTTP + WS     │   WS /views/<id>/frames (host token) │
 │  agent_browser tool ──────────┼───────────────►│   WS /devtools/page/<page token>     │
 │   agent-browser --cdp <ws>    │                │   CdpFilter per connection           │
 │  DesktopBrowserHost client    │                └──────────────────────────────────────┘
 │   reads descriptor file ◄──── written by kohaku.desktop adapter (op browser_host)
 └───────────────────────────────┘
```

## Phase 0: Bounded Spike 2 — complete for planning

The scope was reduced to architecture questions. Electron 45.7.0 and agent-browser 0.45.0
ran against local fixture pages on macOS; no real account or live gateway was used.

| Check | Observed result | Implementation consequence |
| --- | --- | --- |
| Identify the view | `Target.getTargetInfo` without arguments returned the browser view's own page target. Raw `Target.getTargets` still saw three app targets. | Learn the owned target directly; filter all discovery, attachment and target-info paths. |
| Basic agent control | Through the filtered bridge, `snapshot -i`, `fill #i spike-check` and `get value #i` succeeded. `tab list` showed exactly the fixture page, with no chat or park target. | Keep agent-browser and the page socket. This proves the basic path, not the complete production filter. |
| File navigation | `onBeforeRequest` cancelled CDP navigation to the fixture file with `ERR_BLOCKED_BY_CLIENT`. With that rule removed the fixture text was readable; a session `file` protocol handler also replaced it with a refusal. | Use network blocking plus CDP URL checks. The file protocol handler is available as defense in depth. |
| Internal-service requests | Gateway-port navigation and fetch were blocked for `localhost`, `127.0.0.1`, `[::1]` and `0.0.0.0`. Gateway iframe, image and WebSocket attempts were cancelled in the request log. The fixture gateway received zero requests; a different dev-server port remained reachable. | Keep the network-layer policy; navigation events alone are insufficient. These samples do not prove every address alias or DNS case. |
| Page-initiated file access | Fetch failed and the file iframe timed out. Neither reached the request log in this HTTP-page test. | Do not attribute these two results to webRequest; retain explicit file-navigation tests during implementation. |
| Move the same view | Moving from the hidden park window into another hidden window preserved the URL, title and debugger attachment, and changed `innerWidth` to 560. Moving back preserved attachment and restored width 1280. | Reparent the existing view; do not create another browser or CDP client for placement. |
| Capture while hidden | In the initial park: zero subscribed frames and zero RAF ticks over three seconds; `capturePage()` rejected with `UnknownVizError`. After reparenting: 81 frames over three seconds and a nonempty 1120×1200 capture. Both windows remained hidden. | Frame production depends on view/compositor lifecycle. A timer calling `capturePage()` is not yet a proven fallback. |

The initial harness used the incorrect name `stopFrameSubscription`; the rerun used Electron's
`endFrameSubscription`. The capture observations above are from the corrected run.

Sequential CLI calls used the same named daemon and page URL successfully. The CLI reported
“launched browser” on initial attachment; this is not proof that a separate Chrome was opened.
Newest-connection-wins replacement, debugger reset, ref survival after reconnect, all supported
commands and cross-platform rendering remain tests of the implementation, not a second
standalone research project.

**Decision:** proceed with Phases 1–3. In Phase 1, establish a reliable initial paint/capture
lifecycle without showing or focusing an extra window. Phase 4 cannot ship until capture works
from a newly created hidden view as well as after reparenting, hide/show and sleep/wake. If that
needs a different rendering strategy, decide it before building the frame relay. The native
right-panel work can proceed independently of that capture gate.

## Phase 1: Desktop browser host (Electron) — about 1.5–2 weeks

New files under `desktop/electron/src/main/browser/`, each with vitest tests in
`desktop/electron/tests/`.

### 1.1 `host.ts`: views and their lifetime

- `BrowserHost` owns `Map<rootSessionKey, BrowserViewEntry>`. Keys are validated: 1–256 chars,
  no control characters.
- One persistent session: `session.fromPartition("persist:kohaku-browser")` on macOS and Linux.
  The chat window's in-memory partition on macOS stays as it is (`windowPartition` in
  `main/electron-host.ts`). Root sessions have separate views, but share browser cookies and
  storage through this partition; they are not separate sign-in identities.
- `WebContentsView` web preferences: `sandbox: true`, `contextIsolation: true`,
  `nodeIntegration: false`, `webSecurity: true`, `webviewTag: false`, `devTools: false`,
  `backgroundThrottling: false`, `focusOnNavigation: false`, no preload.
- **Park window.** A view that is not in the panel lives in one hidden `BrowserWindow`
  (`show: false`, skip taskbar) at its last panel size, default 1280×800. When the panel shows a
  session, the view moves to the main window's `contentView` (`removeChildView` /
  `addChildView`), and back when the panel hides. Do not assume a newly parked view paints:
  Spike 2 initially produced no frames. **Implementation finding (Phase 1 smoke test):** a view
  in a park window that was never shown also ignores `Input.dispatchMouseEvent` (both through
  the debugger and `sendInputEvent`), so `agent-browser click` reported "Done" and did nothing.
  The park window is therefore *shown* with `showInactive()`, but made unseeable: frameless,
  transparent, `setIgnoreMouseEvents(true)`, not focusable, opacity 0 where supported, and off
  screen on Windows and Linux. With that, click, snapshot and screenshot work while parked.
  Still to verify for Phase 4: that this window does not appear in Mission Control or the
  window list, does not take focus on macOS, and that capture produces frames from it.
- **Main hides views on its own,** without waiting for the WebUI: when the chat window starts a
  main-frame navigation away from the current gateway (including the setup page), when its
  renderer crashes or reloads, on gateway change, and when the window hides.
- Limits: at most 6 live views. Opening a seventh closes the least recently used view that is
  not on screen and not mid-command. Views still being created count toward the limit. A view
  idle for 30 minutes is closed. Closing a view sends
  `view_closed` on `/events` (1.4) so the gateway also closes that session's agent-browser
  daemon. The profile (cookies, storage) stays.
- Crash handling: on `render-process-gone`, close the view's bridge connections and send
  `crashed`.
- App quit and gateway change close every view and connection.

### 1.2 `policy.ts`: navigation, network, popups, permissions, downloads

The app installs its chat navigation policy on every new web contents in
`app.on("web-contents-created")` (`main/index.ts`, `main/navigation.ts`). That handler skips
contents whose session is the browser session, and `policy.ts` installs its own. Navigation
events alone are not enough (review finding 2), so the rules apply in three places:

- **Network layer** (`session.webRequest.onBeforeRequest` on the browser session, covering
  navigation, subresources, `fetch`, iframes and WebSockets): refuse `file:`, `chrome:`,
  `devtools:`, the setup scheme, URLs with credentials, and **any loopback address on the
  gateway's port or the bridge's port**. Loopback means every alias: `localhost`, `127.0.0.0/8`,
  `[::1]`, `0.0.0.0`. Other loopback ports stay allowed, so the agent can test local dev servers.
  A public name can also point at this machine, so a request by name to one of those ports is
  looked up first and refused when any address is protected or the lookup fails.
- **CDP layer** (in the filter, 1.3): `Page.navigate` and `Page.navigateToHistoryEntry` are
  checked against the same rules before they are sent, so the agent gets a clear error.
- **Navigation events**: kept as a third check for page-initiated navigations. Top-level
  `data:`, `javascript:` and `view-source:` are refused.

Also:

- `setWindowOpenHandler`: deny the popup and load the URL in the same view when it passes the
  rules. (Tabs come later.)
- Permissions: separate request and check handlers on the browser session. Deny everything in
  v1 except `clipboard-sanitized-write` and `fullscreen`.
- `will-download`: cancel in v1 and report `download_blocked`.
- Certificate errors: Electron's default (refuse).
- The view gets the edit context menu (`installEditContextMenu`) and the Linux zoom and quit
  shortcuts from `lifecycle.ts`. Zoom acts on the view's own page. The macOS View menu zoom items
  target the chat window's contents explicitly, never the focused contents.

### 1.3 `cdp-filter.ts`: what the agent may do

Each bridge connection has a `CdpFilter` bound to one view. It is a pure module so it can be
tested without Electron. It allows **individual methods**, never whole domains.

- **Allowed** (candidate list; validate each supported tool command during implementation):
  - `Accessibility.enable`, `getFullAXTree`, `getPartialAXTree`, `queryAXTree`
  - `DOM.enable`, `getDocument`, `describeNode`, `resolveNode`, `requestNode`, `querySelector`,
    `querySelectorAll`, `getBoxModel`, `getContentQuads`, `getNodeForLocation`, `focus`,
    `scrollIntoViewIfNeeded`, `pushNodesByBackendIdsToFrontend`, `getAttributes`
  - `Runtime.enable`, `evaluate`, `callFunctionOn`, `getProperties`, `releaseObject`,
    `releaseObjectGroup`, `runIfWaitingForDebugger`
  - `Page.enable`, `getFrameTree`, `getLayoutMetrics`, `captureScreenshot`, `navigate`*,
    `navigateToHistoryEntry`*, `getNavigationHistory`, `reload`, `stopLoading`,
    `handleJavaScriptDialog`, `setLifecycleEventsEnabled`
  - `Input.dispatchMouseEvent`, `dispatchKeyEvent`, `insertText`, `dispatchTouchEvent`
  - `Network.enable`, `disable`, `getResponseBody`
  - `Log.enable`, `WebMCP.enable`, `Browser.getVersion`
  - `Target.getTargets`, `setDiscoverTargets`, `setAutoAttach`, `attachToTarget`,
    `getTargetInfo` (filtered, below)

  \* URL-checked against 1.2.
- **Refused explicitly**, and kept as named test cases: `DOM.setFileInputFiles`,
  `Page.setDownloadBehavior`, `Browser.setDownloadBehavior`, every `Network` cookie and cache
  method (`getCookies`, `getAllCookies`, `setCookie`, `setCookies`, `deleteCookies`,
  `clearBrowserCookies`, `clearBrowserCache`), `Storage.*`, `Fetch.*`, `IO.*`, `Target.createTarget`,
  `closeTarget`, `activateTarget`, `createBrowserContext`, `exposeDevToolsProtocol`. Anything
  else not on the allowed list is refused with `-32601 method not allowed`.
- **Targets:** the filter learns the view's own target id from `Target.getTargetInfo` when the
  connection opens, and the child sessions created under it (iframes, workers) from
  `Target.attachedToTarget`. Results and events about any other target are dropped, and
  `attachToTarget` or `getTargetInfo` with a foreign id is refused. Validate method parameters
  as well as names; the scratch bridge is not the production security filter.
- **Session ids:** a command with a `sessionId` the filter did not see created for this view is
  refused.
- **Take-over:** while the user holds control (3.4), **every** command from the agent connection
  is refused with `-32000 user_has_control`, reads included. Stop forwarding page events and
  pending command results as well. Detach/reset the agent debugger sessions to terminate
  pending evaluations before acknowledging that take-over is active; block new commands
  throughout the transition. Reconnect on handback and require a fresh snapshot. Test an
  in-flight evaluation and enabled event subscriptions, not only commands started after
  take-over.
- Size limit: incoming message 4 MiB.

Tests: one table-driven test per rule, replay the observed basic-command method log, and
collect additional methods while exercising each supported command in 2.2. Add each refused
method above, a `Page.navigate` to `file:` and to the gateway-port alias cases, and a test that
a second view's target and the chat window never appear. Canonicalize IP literals and test
alternate numeric forms, IPv4-mapped IPv6 and local hostname resolution during implementation;
the four aliases sampled in Spike 2 are not a complete network-policy test suite.

### 1.4 `bridge.ts`: loopback endpoint

- HTTP server on `127.0.0.1`, OS-assigned port, started lazily. Uses the `ws` package (added to
  `desktop/electron/package.json`).
- **Host token** (32 random bytes) for the control routes, as `Authorization: Bearer <token>`:
  - `POST /views` `{session_key}` → `{view_id, ws_url}`. Creates or returns the view. Failures:
    503 `view_limit` when every view is busy, 502 with a code for other known failures, else 500.
  - `DELETE /views/<view_id>`: closes the view.
  - `GET /views/<view_id>`: `{url, title, loading, crashed, user_control}`.
  - `WS /events`: one stream for the gateway. On connect it sends a snapshot of every view, then
    `view_opened`, `view_state` (URL, title, loading, back/forward), `user_control`, `crashed`
    and `view_closed` as they happen.
  - `WS /views/<view_id>/frames`: JPEG frames for the floating preview and Mobile (Phase 4).
    Frames are captured in main, independently of the CDP session. Prefer
    `beginFrameSubscription`/`endFrameSubscription` once the view paints. Use `capturePage()`
    for stills only after its hidden-view lifecycle is verified; Spike 2 did not establish it
    as a reliable initial fallback.
- **Page token**: one per view, created with the view and stable for its lifetime, so the
  agent-browser daemon can reconnect with the same URL. A new connection on the same token
  replaces the old one (newest wins); the bridge then resets debugger state for that view by
  disabling enabled domains and detaching child sessions. An ordinary disconnect gets the same
  reset.
- WebSocket upgrades: the path must match, the `Host` must be loopback, and any request with an
  `Origin` header is refused, so no web page can connect.
- Every other path gets 404, including `/json/*`.
- Token comparisons are constant-time. The bridge redacts tokens from its own logs.

### 1.5 Handing the host to the gateway

- New adapter op in `kohaku/desktop/protocol.py` and `adapter.py`: `browser_host` with params
  `{handle, url, token, pid}` (the Electron main process id) or `{handle, clear: true}`.
  Advertise capability `browser-host-v1` in `_hello_result`.
- The adapter writes `<stem>.browser.json` (`{url, token, pid, written_at}`, mode 0600,
  atomic replace) next to the state file of **the gateway it actually started or attached to**,
  taken from that gateway's identity, not recomputed from the selection. Instances share
  `run/` and differ only by stem (`gateway.json`, `gateway.<suffix>.json`; see
  `GatewayInstance.for_instance` in `kohaku/gateway/runtime.py`), and a foreground gateway
  resolves its instance without the workspace (`kohaku/cli/gateway_runtime.py`), so a
  recomputed path could point at the wrong file. Phase 1 adds a test for each gateway kind.
- The gateway passes its own instance's descriptor path into the tool factory at startup. A file
  whose `pid` is not alive, or whose host refuses the token, counts as absent.
- The controller clears the descriptor on quit and on gateway change. The adapter process is
  disposable, so clearing goes through the op, never through adapter shutdown.
- `desktop/backend-compat.json` keeps `managed-gateway-v1` as required. The shell offers the
  in-app browser only when the backend has `browser-host-v1`.

### 1.6 Electron tests

- Unit: filter rules, network block table, bridge auth and path checks, newest-wins
  replacement, events snapshot, view LRU and idle closing, main-side hiding on chat navigation,
  park/attach bookkeeping (Electron objects faked as `tests/navigation.test.ts` does).
- Smoke (`tests/e2e.smoke.ts`): against a real gateway, create a view through `POST /views`,
  run `agent-browser snapshot`, `click` and `screenshot` through the socket, check `tab list`
  shows exactly one tab, and check a `Page.navigate` to the gateway URL is refused.

## Phase 2: Gateway — about 1 week

### 2.1 `kohaku/agent/browser_host.py` (new)

- `DesktopBrowserHost.from_descriptor(path) -> DesktopBrowserHost | None` validates the file
  (size cap, keys, loopback URL only, live pid).
- `async view_for(root_session_key) -> ViewHandle` calls `POST /views` with `httpx`. The
  `ws_url` is cached for the view's lifetime.
- Keeps one `/events` connection while a host exists, reconnecting with backoff. Events update
  the cache, feed `browser_view_state` to the WebUI (2.4), and on `view_closed` close that
  session's agent-browser daemon.

### 2.2 `agent_browser` tool (`kohaku/agent/tools/agent_browser.py`)

- **Session key:** resolve the calling session as `computer_use._session_from` does (move it to
  `kohaku/agent/tools/context.py` so both tools share it), then map a delegated child to its
  root session so children share the parent's view, as they share the parent's browser today.
  Check how `unified_session` keys map to chat keys before relying on this.
- **Target** per call, from a new config field (2.3):
  1. `desktop`: the session's view, `--cdp <ws_url> --session kohaku-desktop-<sha256(key)[:16]>`,
     no `--pin-tab`.
  2. `external`: today's `cdp_url` path.
  3. `isolated`: today's isolated session.
- **Allowed subcommands on the desktop target** (allowlist, not a denylist): `open`/`navigate`,
  `back`, `forward`, `reload`, `snapshot`, `click`, `dblclick`, `fill`, `type`, `press`,
  `hover`, `focus`, `check`, `uncheck`, `select`, `scroll`, `scrollintoview`, `wait`, `get`
  (except `get cdp-url`), `is`, `find`, `eval`, `screenshot` (temporary or workspace path, as
  today), `dialog`, `console`, `errors`, `network requests`, `url`, `title`, `close` (own
  session only). Refused, with a message: `connect`, `tab …`, `state …`, `cookies`, `storage`,
  `network route`, `stream`, `record`, `profiler`, `trace`, `close --all`, and the flags
  `--auto-connect`, `--profile`, `--state`, `--provider`, `--executable-path`, `--args`,
  `--extension`, plus everything already in `_CONFIG_OWNED_OPTIONS`.
- **Redaction:** on the desktop target, the `command` list and `browser_session` metadata in
  tool results replace the WebSocket URL with `desktop:<view_id>`. No token reaches the
  transcript, logs or WebUI events. A test checks the full serialized tool result.
- **Take-over check:** before running a command, read the cached `user_control`. If the user
  holds control, return "The user is controlling the browser. Wait, or ask them to hand it
  back." without calling the CLI. The bridge refuses anyway, as a second check.
- **Errors:** `crashed` → reopen the view and retry once for read-navigation actions only
  (`classify_browser_action`); state-changing actions are never retried.
- `browser_session` metadata gains `target: "desktop"` and `view_id`, so the WebUI can open the
  right panel tab from the tool row.
- The tool description says, on the desktop target, that the browser is visible to the user in
  Kohaku and uses Kohaku's own profile.

### 2.3 Config (`kohaku/config/schema.py`, `AgentBrowserConfig`)

Add `target: Literal["auto", "desktop", "external", "isolated"] = "auto"`. `auto` means desktop
when a host is discovered, else external when `cdp_url` is set, else isolated. An existing
`cdp_url` user moves to the in-app browser under `auto` while the desktop app runs; the release
notes must say so, and `target: "external"` keeps the old behavior. Expose it in Settings next
to the other agent-browser fields (`WebSettings.tsx` and `useCapabilitySettingsActions.ts` under
`webui/src/components/settings/capabilities/`), and extend `_browser_session_status` in
`kohaku/webui/settings_capabilities.py` to report the target in use and whether a desktop host
is discovered.

### 2.4 WebUI-facing events

- Gateway → WebUI: `browser_view_state {session_key, view_id, url, title, loading,
  user_control, crashed}` from the `/events` stream, plus a snapshot of all views when a WebUI
  connection subscribes, so a reconnecting or waking client catches up. A view appears as soon
  as it opens, not after the first command finishes. Only authenticated WebUI connections get
  it, like `computer_use_state` (`kohaku/webui/computer_use_ws.py`).
- WebUI → gateway: `browser_take_control {session_key, held}` for clients that are not the
  desktop window (Phase 4). The desktop panel uses the Electron bridge directly (3.1).

### 2.5 Python tests

`tests/agent/test_browser_host.py` (descriptor validation per gateway kind, stale pid, token
refusal, events reconnect and snapshot, daemon close on `view_closed`) and additions to the
agent-browser tool tests (target choice, root-session mapping for children, subcommand
allowlist, redaction of the full result, take-over pre-check, no retry of state-changing
actions).

## Phase 3: Right-panel Browser tab — about 1 week

### 3.1 Chat-page bridge (Electron preload and main)

Follow the theme precedent: `preload/chat.ts` exposes functions and main accepts messages only
from the current gateway's top frame (`installThemeBridge` in `main/theme.ts`).

- `kohakuDesktop.browser`:
  - `available(): Promise<boolean>`: asks main, which knows whether the backend has
    `browser-host-v1`. The preload is static and cannot know this itself.
  - `place({session_key, rect, visible})`: rect in CSS pixels of the chat page.
  - `navigate({session_key, action: "back" | "forward" | "reload" | "stop" | "go", url?})`.
  - `takeControl({session_key, held})`.
  - `onEvent(callback)`: `{session_key, url, title, loading, can_go_back, can_go_forward,
    user_control, crashed, still?}`.
- Main validates every message: sender is the gateway top frame, the session key has a live
  view, the rect is finite and clamped to the window's content bounds, `go` URLs pass 1.2.
  Invalid messages are dropped.
- The chat page's zoom factor (now user-adjustable through the View menu and Linux shortcuts)
  is applied when turning the rect into window coordinates, and placement is recomputed on
  zoom change.

### 3.2 WebUI tab

- `webui/src/components/thread/inspector-tabs.ts`: add `"browser"` to `InspectorTabKey`.
- New `webui/src/components/thread/browser/BrowserPanel.tsx`:
  - An empty placeholder `div` that measures itself with a `ResizeObserver` plus window resize
    and scroll, and calls `place` at most once per animation frame.
  - Address bar, back, forward, reload, and the take-over button.
  - Native view only on Desktop when `available()` is true. Elsewhere the tab shows the
    streamed view from Phase 4, or is absent before Phase 4 lands.
- `ThreadShell.tsx` adds the tab to `inspectorTabs` when the session has a view
  (`browser_view_state`) and opens it from the agent-browser tool row.
- Desktop hide and show: `place({visible: false})` on `nanobot:desktop-hide`, place again on
  `nanobot:desktop-show` (`webui/src/lib/task-notifications.ts` and `useVoiceRecorder.ts`
  already listen to these). Main also hides views itself (1.1).

### 3.3 Overlays

A native view draws above all page HTML, so WebUI menus, dialogs, tooltips and toasts would be
hidden under it.

- Detect overlays generically instead of listing components: a `MutationObserver` on
  `document.body` watches for portal content (`[role=dialog]`, `[role=alertdialog]`,
  `[role=menu]`, `[role=listbox]`, `[role=tooltip]`, `[data-radix-popper-content-wrapper]`,
  toasts). When any of them intersects the placeholder's rect, the panel calls
  `place({visible: false})` and shows a still of the page instead. This covers `AlertDialog`,
  `Tooltip` and direct Radix uses such as `ImageLightbox` and `ThreadInspector`.
- A test renders each overlay type over the panel and checks the view hides.
- The still comes from main: capture the last painted page before hiding it for an overlay,
  then send it through `onEvent` as `still`. If capture fails or no frame exists yet, hide the
  native view anyway and show a placeholder. Never leave it over an interactive dialog while
  waiting for a capture.
- Inspector full view, the side sheet on narrow windows, and the floating preview drag ghost
  also hide the view.

### 3.4 Take-over

- The take-over button sets `user_control` for that view. While it is on, the bridge refuses
  every agent command (1.3), the tool refuses before calling the CLI (2.2), and the panel shows
  that the agent is paused.
- Stop on a browser tile in the floating preview means take-over, not a run stop. The
  computer-use Stop path (`computer_use_ws.py`) does not apply to browser tiles.
- Clicking into the view does not take control by itself; the user may want to scroll while the
  agent works.
- Handing back clears the flag. The next tool result tells the agent the user had control, so
  it takes a fresh snapshot. Steer (`run_control.py`) remains the way to say what changed.

### 3.5 WebUI tests

Placement for resize, zoom and hide; overlay detection; the tab appearing on
`browser_view_state`; absence when `available()` is false. A desktop smoke step opens the tab
and checks the view's bounds match the placeholder.

### 3.6 Implementation status

Done: the chat-page bridge (`desktop/electron/src/main/browser/chat-bridge.ts`, preload
`kohakuDesktop.browser`), the Browser tab (`webui/src/components/thread/browser/`), the
`browser_view_state` subscription (`hooks/useBrowserViews.ts`), overlay detection, and the unit
and ThreadShell tests listed in 3.5. Placement is read once per animation frame, not only on
resize, because the panel slides open and the clipped aside would otherwise leave the view
misplaced. Modal dialogs and alert dialogs hide the view wherever they are; menus, listboxes,
tooltips, popper wrappers and toasts hide it only when they overlap it.

The smoke scenario "shows the page in the Browser tab and moves it with the panel" checks the
real app on macOS: the tab opens by itself, the native view's bounds match the placeholder and
follow a window resize, a modal dialog hides the view, and the address bar, Take over and Hand
back work. It needs an up-to-date WebUI bundle in `kohaku/web/dist`.

Not done: opening the tab from the agent-browser tool row (the tab opens when a page appears
and from a header button). The tab is shown only in the docked panel; the narrow-window sheet shows a message
instead of the view. The floating-preview drag ghost and the inspector full view are covered in
4.1.

## Phase 4: Floating preview and Mobile — about 1 week

Deliver the Desktop floating preview first (4A); Mobile contracts and view-only access follow
as 4B. Ship 4A as part of the requested Desktop feature. Mobile does not block its release.

**Capture gate:** before building the relay, verify that a newly created hidden view produces
frames, then repeat after reparenting, panel hide/show and sleep/wake. Verify on macOS and
Linux without showing an extra window or taking focus. A last-known still with an explicit
paused/unavailable state is acceptable during interruption; it is not a working live preview.
If the compositor issue requires a different capture strategy, revise that part of Phase 1
before proceeding. Basic command compatibility and target filtering alone do not pass this gate.

- Generalize the Live View broker (`kohaku/computer_use/live_view.py`) to accept more than one
  frame source. Today subscribing is a no-op when `computer_use` is disabled
  (`_default_live_view` in `kohaku/webui/computer_use_ws.py`); browser tiles must work on their
  own.
- Frames come from `WS /views/<view_id>/frames` (1.4), opened by the gateway only while someone
  subscribes with frames. They become `computer_use_frame` events with window ids
  `browser:<view_id>`, at the existing tile size (640 px) and fps setting.
- `ComputerUsePip` and the dock show browser tiles. Their Stop button maps to take-over (3.4).
  On Desktop, the panel tab uses the native view and the floating preview uses frames.
- Mobile: add the Live View and `browser_view_state` envelopes and events to
  `kohaku/remote/contracts/operations-v1.json`, `mobile/contracts/operations-v1.json`,
  `mobile/contracts/desktop-parity.json` and the allowlists in `kohaku/remote/edge.py` and
  `operations.py`, with a lower fps cap over Tailscale. This also gives Mobile the computer-use
  preview, which it lacks today. Mobile is view-only, plus take-over through
  `browser_take_control`.

### 4.1 Implementation status (4A, Desktop floating preview)

Done:

- Electron: `WS /views/<id>/frames` on the bridge (host token, binary JPEG, `max_edge` and `fps`
  query, 2 MB backlog drop, 16-socket cap) and `BrowserHost.startFrames`. It polls
  `capturePage()` at the requested rate, scales to the longest edge, and sends only changed
  pictures. Watching is not "use", so the idle sweep still closes the view.
- Gateway: `DesktopBrowserHost.frames()` and `kohaku/webui/browser_live.py`
  (`BrowserLiveSource`), wired into `ComputerUseWire`, so browser tiles work with `computer_use`
  disabled. It reconciles host views against what each connection was told, emits
  `computer_use_state` (`working`, `paused` for user control, `stopped` for a crash, `released`),
  and runs one frame pump per view while any connection watches frames, retrying with backoff.
- WebUI: browser tiles (`window_id` `browser:<view_id>`) in the preview. Stop becomes
  Take over (Hand back while paused), through `kohakuDesktop.browser.takeControl`, or the
  gateway's `browser_take_control` without the desktop bridge (4.2). "Stop all" shows only when
  a screen window is present.
  The preview card and drag ghost carry `data-browser-overlay`, which the placement code treats as
  an overlay, so the native view hides when the preview floats over it.
- Inspector full view needs no extra hiding (the placeholder tracking follows the layout); the
  narrow sheet already shows a "widen" message instead of the view.

Capture gate (smoke scenario "captures frames of a view that is parked, shown and hidden
again"): on macOS a view produces JPEG frames while parked, after it is placed visible, after it
is hidden again, and while the chat window is hidden. The park window never takes focus (it is
the only extra window, and is not focusable). **Not verified:** Linux, and real sleep/wake.
Both stay open; until Linux is checked, treat the capture gate as passed on macOS only.

Not done: opening the tab from the agent-browser tool row; translated labels (the new strings
fall back to English).

### 4.2 Implementation status (4B, Mobile)

Mobile runs the shared WebUI, so the floating preview and its tiles need no Mobile-only UI. What
4B adds is the path through the remote edge, and a take-over that does not need the Electron chat
page.

Done:

- Electron bridge: `POST /views/<id>/control {held}` (host token; 204, 400, 404) calls
  `setUserControl`, the same path as the chat page's take-over.
- Gateway: `DesktopBrowserHost.set_user_control`, and the `browser_take_control {session, held}`
  envelope on `BrowserViewWire`. It finds the session's view, and answers `browser_view_unavailable`
  when there is no host or view. The WebUI uses it when there is no desktop bridge
  (`KohakuClient.takeBrowserControl`); Desktop still uses its own bridge.
- Contracts: five rows in `mobile/contracts/desktop-parity.json` (`chat.live_view.subscribe` and
  `.unsubscribe`, `chat.browser_view.subscribe` and `.unsubscribe`, `chat.browser.take_control`),
  and `operations-v1.json` regenerated in both places (152 operations).
- Scopes (`kohaku/remote/operations.py`): the four subscribe frames need the owner and
  `chat.read` (view-only); take-over needs the owner and `chat.write`. `computer_use_stop` and
  `computer_use_stop_all` are deliberately not exposed to Mobile.
- Rate: a mobile connection gets at most one picture per second per window
  (`MOBILE_FRAME_INTERVAL_S`, applied to computer-use and browser tiles alike). The gateway pump
  still runs at the configured rate while a Desktop viewer shares it.

Not done / not verified: nothing was run on a phone, a simulator or over Tailscale; only the
gateway contract, scope and rate behaviour are tested. The frame cap is per window and fixed,
not adaptive to the link. `mobile/contracts/desktop-parity.json` marks these rows
`mobile_implementation: partial`.

## Later

Cookie import from Chrome, Firefox and Safari; multiple tabs per session; downloads and uploads
with per-site rules; request interception; a fixed agent viewport independent of panel size;
DevTools; user input to the stream from Mobile.

## Security review checklist

Required before the first build is shared.

- [ ] No page and no other local process can reach the bridge without the host or page token.
- [ ] The filter reveals no target other than the session's view; the chat window, setup page,
      park window and other sessions' views are invisible and unattachable (test with two views
      and the chat window open).
- [ ] No allowed method reads local files or reaches partition-wide cookies, storage, cache or
      download settings. `DOM.setFileInputFiles` is refused.
- [ ] The browser cannot load `file:`, the setup scheme, or the gateway or bridge port on any
      loopback alias, whether by CDP navigation, page navigation, `fetch`, iframe or WebSocket.
- [ ] Page tokens never appear in tool results, transcripts, logs or WebUI events, and the model
      cannot run `get cdp-url`, `connect`, `--auto-connect`, `--profile`, `--state` or
      `close --all`.
- [ ] While the user holds control, the agent can neither act nor read the page.
- [ ] The descriptor file is 0600, sits next to the right gateway's state file, and is cleared
      on quit and gateway change.
- [ ] The chat-page bridge accepts messages only from the gateway top frame, and every field is
      validated in main. Views hide when the chat window leaves the gateway.
- [ ] Page content stays untrusted in tool results (the agent-browser trust-boundary rules
      already apply).

Known exposure: the page socket URL, page token included, is passed to agent-browser as
`--cdp <url>`, so another account on the same machine can read it from the process list
while a command runs. The URL works only on loopback and only for that one view. agent-browser
0.45 also reads `AGENT_BROWSER_CDP`, but the tool runs an unpinned `npx agent-browser`. An
older version that ignores the variable would start its own Chrome instead of failing. Switch
to the variable once the package version is pinned to one that reads it.

Residual risk: the name lookup in 1.2 and the connection that follows are separate, so a name
whose DNS answer changes in between (DNS rebinding) could still reach the gateway or bridge
port. Such a request still carries the outside name as its `Host`. The bridge refuses that
outright, and the gateway does not issue a bootstrap token for it (`is_local_browser_request` in
`kohaku/webui/http_utils.py`).

## Gates

- Electron: `cd desktop/electron && bun run typecheck && bun run test`, and `bun run smoke` after
  `bun run build` there and in `webui/` (a stale WebUI bundle fails the panel and theme scenarios).
- Python: ruff, the type-regression check against a base worktree
  (`scripts/check_type_regressions.py`, `PASS_NO_NEW_DIAGNOSTICS`), and the pytest suite set,
  compared with a failing-test list captured before the change.
- WebUI: `cd webui && bun run test` and `bun run build`.
- Manual: macOS and Linux, window hidden while the agent works, two sessions using the browser
  at the same time, a delegated child using its parent's view, sign-in to a real site through
  the panel with take-over, zoom in and out with the panel open, Desktop sleep and wake.

## Estimates and order

| Phase | Work | Estimate |
| --- | --- | --- |
| 0 | Bounded Spike 2: control, network blocking, view movement, capture observation | Complete for planning |
| 1 | Electron browser host, policy, filter, bridge, events, adapter handoff | 1.5–2 weeks |
| 2 | Gateway client, tool target choice and allowlist, redaction, config, events | ~1 week |
| 3 | Chat-page bridge, Browser tab, overlays, take-over | ~1 week |
| 4A | Live View browser source and Desktop floating preview, after capture gate | Part of ~1 week for Phase 4 |
| 4B | Mobile contracts and view-only preview | Remainder of Phase 4 |

Start Phase 1 with one view and a real agent-browser command through the production filter,
then add lifecycle and host handoff. Do not begin with the full UI or a full command matrix.
Phases 1 and 2 can be built side by side once the bridge routes in 1.4 are fixed. Phase 3 needs
both. Phase 4 needs Phase 1, the events from 2.4 and the capture gate above.

The right-panel milestone (Phases 1–3) is about 4–5 weeks. The requested Desktop release also
needs 4A; allow roughly 5–6 weeks, and 5–7 weeks with Mobile and polish. These are engineering
estimates, not measured schedules; unresolved compositor work may extend them. There is no
additional 2–3 day spike required before starting. Full command coverage, reconnect and
platform checks belong to the phases that implement them.

## V1 defaults and remaining validation

These defaults let implementation start without another product decision:

- **No desktop app:** keep the existing external/isolated fallback described in 2.3.
- **Viewport:** follow the panel size; on reparent or resize, require a fresh agent snapshot
  before the next action that uses element refs. Fixed-viewport scaling can follow later.
- **Idle limits:** start at six live views and 30 minutes idle, as in 1.1; validate against
  concurrent root sessions and delegated children.
- **Local dev servers:** allow other loopback ports as in 1.2. This permits page access to other
  local services, so do not describe the browser as a general local-network sandbox. Blocking
  Kohaku's own services must also account for their configured bind addresses and resolved
  aliases, rather than relying only on the four literal hosts used in the spike.

Remaining validation is part of implementation: the production method/parameter filter,
newest-wins reconnect and debugger reset, take-over during active work, full supported command
coverage, initial hidden-view capture and platform lifecycle checks. The basic probes above
support the chosen architecture; they do not replace those release gates.
