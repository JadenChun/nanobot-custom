# Desktop shell: Tauri → Electron implementation plan

Status: plan, 2026-12-10. The decision and its reasons are in
[desktop-stack-evaluation.md](desktop-stack-evaluation.md).

## Scope

The migration replaces the native shell only. These stay as they are:

- The Python desktop adapter (`kohaku/desktop/`: `adapter.py`, `protocol.py`,
  `gateway_child.py`) and its NDJSON protocol v1. The new shell spawns the same
  `python -I -m kohaku.desktop`.
- `desktop/backend-compat.json` (protocol 1, backend 0.3.0, `managed-gateway-v1`).
- The shared WebUI. Mobile (Capacitor Android) is unaffected.
- Notifications. They already go through the gateway (`desktop.notify` →
  `/api/desktop/notify` in `kohaku/webui/ws_http.py`), not Tauri.

This replaces `desktop/src-tauri` (about 4,500 lines of Rust) and the
`@tauri-apps/api` dependency in `desktop/ui`.

## What the Tauri shell does today (port checklist)

| Area | Source | Electron equivalent |
| --- | --- | --- |
| Setup IPC commands: `desktop_state`, `choose_path`, `select_backend`, `retry_backend`, `open_chat`, `change_selection`, `quit_desktop` | `main.rs` | `ipcMain.handle`, used only from the setup page. Each call checks `event.senderFrame.url` against the bundled setup URL. |
| Pushing state to setup UI (`__KOHAKU_DESKTOP_STATE__`) | `controller.rs` `publish` | `webContents.send("desktop-state", snapshot)`, which the setup preload passes to the same callback |
| Controller state machine: job queue, admission gate and quit latch, start/stop/status advance, status debounce (3 failures, 1–8 s backoff), foreground attach, selection lock | `controller.rs` (1,720 lines, 10 tests) | `main/controller.ts` as a single async queue. Port all tests. |
| Pipe adapter: spawn with `-I`, `cwd /`, no `PYTHONPATH`, 64 KiB frame limit, request deadlines, write deadline, sanitized error codes | `protocol.rs` (3 tests) | `main/adapter.ts` using `child_process.spawn` and a line-framed reader. Port all tests. |
| Bootstrap: validate the loopback origin and ws URL, load `origin#/?bootstrapSecret=…`, reuse the window on the same origin and dispatch `nanobot:desktop-gateway-ready` | `controller.rs` `load_bootstrapped_chat` | `loadURL` and `executeJavaScript`, with the same validation |
| Preferences (16 KiB cap, private dir/file modes, profile dir, setup defaults, bundled interpreter beside the executable) | `preferences.rs` (3 tests) | `main/preferences.ts`. The bundled-interpreter lookup must use `process.resourcesPath` or the app root, not `current_exe`. |
| Single instance: `host.lock` flock, `activate.sock`, Linux instance-name check (1 test) | `native.rs` | `app.requestSingleInstanceLock()` and `second-instance` → focus. That lock is per app, so it does not see a running Tauri build. Until phase 6, the Electron build also connects to the Tauri `activate.sock` at startup; if it connects, it sends `activate\n` and exits. Nothing in `kohaku/desktop/` reads `host.lock`, so the flock itself can go after cutover. |
| Tray with a status item, open, retry and quit, and a 500 ms poll of the Linux tray host (`IsStatusNotifierHostRegistered` on D-Bus) | `native.rs` `install_tray`, `tray_host_available` | `Tray` and `Menu`. Electron (since PR #36333) draws the Linux tray as a StatusNotifierItem over D-Bus, without libappindicator. Electron has no API for tray-host detection, so keep the poll by running `gdbus call` from the main process (no native module). Several Electron 43.x releases broke the tray on GNOME; pin a version with those fixes and check the tray in phase 0. |
| Hide on close: dispatch `nanobot:desktop-hide`, wait for the page callback, then hide. Show dispatches `nanobot:desktop-show`. (2 tests) | `native.rs` | `close` event with `preventDefault`, then `await webContents.executeJavaScript(HIDE_SCRIPT)`, then `hide()`. Keep the single-hide guard and the late-completion rule. Port both tests. |
| Setup-only command ACL (1 test: `generated_setup_acl_allows_local_setup_commands_on_chat_only`) | `capabilities/setup.json` | The sender-frame check in `ipc.ts`. Replace the test with one that calls each handler from a gateway-origin frame and expects a rejection. |
| Navigation policy: allow only the setup origin and the selected loopback gateway, deny URLs with credentials, open safe external links in the system browser | `native.rs` (`navigation_allowed`, `classify_link`; 5 tests) | `will-navigate`, `will-frame-navigate`, `will-redirect`, `setWindowOpenHandler` → `shell.openExternal`. Port the tests. |
| Microphone: macOS AVFoundation status and request; Linux prompt with a remembered choice | `microphone.rs` | `systemPreferences.askForMediaAccess` (macOS), `session.setPermissionRequestHandler` and `setPermissionCheckHandler` limited to the gateway origin, and a dialog with the remembered choice (Linux) |
| macOS app menu with managed quit, Reopen → focus, ExitRequested → orderly quit | `main.rs`, `native.rs` | `Menu.setApplicationMenu`, `activate`, `before-quit` with `preventDefault` until the controller confirms |
| Window state (size, plus position on macOS; maximized) | `tauri-plugin-window-state` | Small JSON store in `main/window-state.ts`. Linux keeps no position, because Wayland does not allow it. |
| macOS chat webview `incognito: true` | `tauri.macos.conf.json` | An in-memory `partition` (no `persist:` prefix) for the chat session on macOS |
| `--version`, `--check-install` | `main.rs` | Handle in `main/index.ts` before `app.whenReady()`. Nothing in the repo calls `--check-install`. On Linux, Electron can fail before reaching this code when no display is available, so test both flags in a headless shell. Drop `--check-install` if they fail there and no packaging step needs it. |
| Linux 60 fps workaround and FPS overlay | `rendering.rs` | Drop it. Chromium follows the display rate. Keep `KOHAKU_DESKTOP_FPS_OVERLAY` only through phase 5 for comparisons. |

## Target layout

```
desktop/
  electron/
    package.json            electron, electron-builder, typescript, vitest
    electron-builder.yml    mac (app/dmg) and linux (rpm) targets, fuses, resources
    src/main/               index.ts, controller.ts, adapter.ts, preferences.ts,
                            navigation.ts, window.ts, tray.ts, microphone.ts,
                            window-state.ts, ipc.ts
    src/preload/setup.ts    contextBridge: invoke-style setup API and the state callback
    src/preload/chat.ts     contextBridge: window.kohakuDesktop = { shell: "electron", platform }
    tests/                  port of the Rust unit tests
  ui/                       existing setup UI with a bridge shim in place of @tauri-apps/api
  backend-compat.json
```

The main and preload code is built with `bun build --target=node --format=cjs`.
Electron's main process runs on its own Node. No Bun APIs are used at runtime.

### Security baseline (required before the first build is shared)

- All windows use `contextIsolation: true`, `sandbox: true`,
  `nodeIntegration: false` and `webSecurity: true`.
- The gateway page gets no privileged IPC, which matches the Tauri capability
  `setup-only`. The chat preload exposes only constants plus the existing
  `nanobot:desktop-*` DOM events.
- Every `ipcMain.handle` checks the sender frame URL. The setup page has a strict
  CSP.
- Fuses: `RunAsNode` off, `EnableNodeOptionsEnvironmentVariable` off,
  `EnableNodeCliInspectArguments` off, `OnlyLoadAppFromAsar` on,
  `EnableEmbeddedAsarIntegrityValidation` on, `EnableCookieEncryption` on.
- Permission handlers deny everything except microphone (and notifications, if
  needed) for the exact gateway origin.

## Phases

### Phase 0: benchmark spike (skipped)

Skipped by owner decision on 2026-12-11. The move goes ahead on the evaluation's
grounds, without a go/no-go measurement. The Linux GPU and tray risks this phase
would have caught are now checked during phase 5 validation. The original scope
is kept below for reference.

- Write a throwaway Electron main of about 100 lines that loads a running
  `kohaku gateway` WebUI URL. Do not port the controller.
- On the same Fedora 44 and macOS machines, compare Tauri and Electron. Test with
  WebKit fallbacks on (current) and off (force `isLinuxWebKitRuntime()` false).
  Use the existing FPS overlay script for fps and worst frame. Scenarios:
  - scroll a 500-message thread
  - stream a long reply with markdown and code
  - open and close the inspector dock
  - open and close the PDF and file previews
- Also record cold start to first chat paint, idle and active RSS, and bundle
  size.
- **Gate:** Electron must be clearly better on Linux with the effects restored and
  no worse on macOS. Save the numbers under `.assets/validation/`. If it fails,
  stop and revisit the evaluation.

### Phase 1: scaffold and the setup window

- Create `desktop/electron/` with the security baseline, fuses and packaging
  config.
- In `desktop/ui/src/main.ts`, replace `invoke` from `@tauri-apps/api` with a
  `desktopBridge.invoke(command, args)` exposed by the setup preload. Keep the
  same command names and argument names, so the setup UI runs under both shells
  during the transition.
- **Done when:** `electron .` opens the setup screen, and the file pickers and
  quit work. `tsc`, eslint and vitest pass.

### Phase 2: core logic port (no UI changes)

- Port `preferences.rs` → `preferences.ts`, `protocol.rs` → `adapter.ts` and
  `controller.rs` → `controller.ts`, one module at a time. Port each Rust test to
  vitest first and make it pass.
- Add an integration test that runs the real `python -I -m kohaku.desktop` from
  the repo venv. It covers hello, start, status, bootstrap and stop against a
  temp config, following `tests/desktop/test_adapter.py` fixtures.
- **Done when:** all ported tests pass, and a headless run starts and stops a
  gateway through the adapter.

### Phase 3: native behavior

- Chat window lifecycle, hide on close, tray, single instance, navigation policy,
  microphone, macOS menu and Reopen, window state, `--version` and
  `--check-install`.
- **Done when:** every row of the port checklist above has a test or a recorded
  manual check. Manual checks cover these Desktop lifecycle cases from
  `AGENTS.md`:
  - hide and focus without a page reload
  - close to tray while a turn streams, followed by a notification
  - reconnect after sleep
  - gateway restart, which leads to `gateway-ready` and a revive

### Phase 4: WebUI host detection

- Add `webui/src/lib/desktop-host.ts` with `isDesktopShell()`. It returns true when
  `window.kohakuDesktop` exists, or when `window.__TAURI_INTERNALS__` exists until
  phase 6.
- Replace the direct `__TAURI_INTERNALS__` checks:
  - `lib/task-notifications.ts:48`
  - `lib/runtime.ts:90`
  - `components/settings/overview/OverviewSettings.tsx:248`
  - `components/thread/ThreadComposer.tsx:2180`
- Keep the `nanobot:desktop-hide`, `-show` and `-gateway-ready` event names
  unchanged.
- Update the WebUI tests that stub `__TAURI_INTERNALS__` so they use the helper.
- Check that `kohaku/remote` contracts and `mobile/contracts/desktop-parity.json`
  need no change. No Tauri references were found there.
- **Done when:** `bun run test` and `bun run lint` pass, and both shells show
  identical behavior.

### Phase 5: packaging and parallel beta

- macOS: `.app` and `.dmg`, ad hoc signed as today, with the microphone
  entitlement and hardened runtime. Set `NSMicrophoneUsageDescription` through
  `extendInfo`. Plan Developer ID signing and notarization separately; see the
  persistent-permission notes in `MACOS.md`.
- Fedora: RPM with `webkit2gtk4.1` and `libappindicator-gtk3` removed from the
  dependencies (the Electron tray talks to D-Bus directly). Set `StartupWMClass` and `desktopName` so
  the KDE Wayland icon still associates (see `VALIDATION.md`, RPM 0.3.0-4). Use
  the Wayland ozone hint (`--ozone-platform-hint=auto`).
- Resources: `backend-compat.json`, `LICENSE`, and `THIRD_PARTY_NOTICES.md` with
  Electron and Chromium notices added.
- Ship the beta next to the Tauri build. Only one can run at a time, which is
  intended: the Electron build defers to a running Tauri build through
  `activate.sock` (see the single-instance row). The reverse is not guarded: the
  Tauri build only checks its `flock`, which Node cannot take without a native
  module. Beta notes must say to quit the Electron build before starting the
  Tauri one. Give the beta a distinct package name
  (`kohaku-desktop-electron`) so the RPMs do not conflict.
- CI: add a `desktop` job to `.github/workflows/ci.yml` (typecheck, lint, vitest,
  and `electron-builder --dir` on Linux). Today there is no desktop CI.
- **Done when:** the `VALIDATION.md` and `MACOS.md` checklists are re-run on the
  Electron build with evidence recorded, and the phase 0 benchmark is repeated on
  the real shell.

**Status (2026-12-11):**

- Done: `.app` and `.dmg` build with fuses on; arm64 and x86_64 RPMs build and install in
  Docker; the CI `desktop` job is written; beta notes and checklists are in
  [`desktop/`](../desktop/README.md).
- Pending: the PENDING rows in [`MACOS.md`](../desktop/MACOS.md#electron-checklist) and
  [`VALIDATION.md`](../desktop/VALIDATION.md#electron-checklist), including every
  packaged macOS launch and Fedora KDE Wayland hardware; a first CI run on GitHub.
- The phase 0 benchmark repeat stays skipped by owner decision.
- Backend stop deadlock found in Linux testing (`GatewayRuntime.begin_orphan_shutdown` blocked
  the gateway's event loop while a stop held the transition lock): fixed, under review.
- Backend startup-claim stall, now abortable: fixed, under review.
- Remaining limit, older than the beta: a stop during MCP connect or the recovery scan can still
  time out.

### Phase 6: cutover and cleanup

- Make the Electron build `kohaku-desktop` 0.4.0. Its RPM `Obsoletes` the Tauri
  package.
- Delete `desktop/src-tauri/` and the `@tauri-apps/api` dependency, and remove the
  `__TAURI_INTERNALS__` fallback in `desktop-host.ts`.
- Remove the WebKit-only paths and re-enable the effects:
  - `main.tsx:51` and the `.webkit-runtime` rules in `globals.css` (around
    lines 655–690 and 1083–1090)
  - `isLinuxWebKitRuntime` and `isLinuxDesktopWebKit` in `lib/runtime.ts`
  - their uses in `MarkdownTextRenderer.tsx`, `PdfPreview.tsx`,
    `AssetPreview.tsx`, `ImageLightbox.tsx` and `FilePreviewPanel.tsx`, plus
    their tests
  - The `mobile` branch in `ImageLightbox.tsx` stays.
- Keep a generic `webkit-runtime` CSS hook (driven by the user agent) only if an
  iOS client is planned.
- Docs: `desktop/README.md`, `VALIDATION.md`, `MACOS.md`,
  `docs/feature-map.md:11` ("Tauri shell"), and the AGENTS.md architecture
  section.

**Status (2026-12-11): done on macOS; Linux pending.**

- Done: the Electron app is the only desktop shell, named `Kohaku` (`org.kohaku.desktop`, user
  data `Kohaku`, version 0.4.0, Linux package `kohaku-desktop`). `desktop/src-tauri/`, the
  `@tauri-apps/api` dependency, the WebUI's Tauri detection and the WebKit-only paths are
  removed, with no `webkit-runtime` hook kept. The status of Phase 5 above and the Tauri
  references in earlier phases describe the plan as it was.
- Pending: the RPM `Obsoletes` rule and the upgrade from the Tauri RPM; any Linux run of 0.4.0;
  the PENDING rows in the [macOS](../desktop/MACOS.md#electron-checklist) and
  [Fedora](../desktop/VALIDATION.md#electron-checklist) checklists.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Chromium GPU problems on some Linux drivers and Wayland setups | Phase 5 validation runs on the target Fedora machine. Keep a `KOHAKU_DESKTOP_DISABLE_GPU=1` escape hatch (`app.disableHardwareAcceleration()`). |
| Bundle size and memory grow | Accepted in the evaluation. Measure in phase 0 and report it in release notes. |
| Electron security cadence (a major about every 8 weeks) | Pin the exact Electron version. Upgrade on a schedule and stay within the 3 supported majors. |
| Changes in controller behavior during the port | Port the tests before the logic, and keep the Python adapter and protocol fixed. Run both shells against the same backend in the beta. |
| GNOME without an AppIndicator extension has no tray | Same as today. Keep the `tray_available` state and the setup-window fallback. |
| macOS microphone grant lost across rebuilds (ad hoc signing) | Same limitation as today, documented in `MACOS.md`. A stable Developer ID removes it. |

## Rough sizing

| Phase | Effort |
| --- | --- |
| 0 | 2–3 days |
| 1 | 2 days |
| 2 | 4–6 days (the controller is most of it) |
| 3 | 4–5 days |
| 4 | 1 day |
| 5 | 3–4 days, plus validation |
| 6 | 1–2 days |

The total is about 4 working weeks. Phase 4 does not depend on the others and can
start any time.
