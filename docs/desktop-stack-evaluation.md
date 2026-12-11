# Desktop stack evaluation

Status: decided 2026-12-11 (Electron). Implemented in desktop/electron; see desktop-electron-migration-plan.md.

## Problem

The desktop app is a Tauri 2 shell (`desktop/src-tauri`, about 4,500 lines of Rust).
It renders the shared WebUI with the platform webview: WKWebView on macOS and
WebKitGTK on Linux. Performance fixes so far have treated WebKit symptoms one at a
time:

- `desktop/src-tauri/src/rendering.rs` removes WebKitGTK's ~60 fps rendering
  preference by looking up symbols at runtime.
- `webui/src/lib/runtime.ts` (`isLinuxWebKitRuntime`) plus `.webkit-runtime` rules in
  `webui/src/globals.css` turn off backdrop blur, the animated glow and sheen, the
  dock width animation, and word reveal (`MarkdownTextRenderer.tsx`), and change
  video handling (`ImageLightbox.tsx`).

Each new effect or heavy view can bring the same problem back. The underlying
cause is the engine: WebKitGTK is slower than Chromium for this UI, and it differs
from both the Chromium engine used in development and the Android Capacitor app.

## What comparable clients use

| Client | Desktop stack | Notes |
| --- | --- | --- |
| OpenCode | Electron (moved from Tauri 2 in 2026) | Gave two reasons: WebKit rendered more slowly and less consistently than Chromium on macOS and Linux, and its bundled CLI sidecar was slow to start and unreliable on Windows. Accepted the larger bundles. |
| OpenAI Codex app (now part of ChatGPT desktop) | Electron | OpenAI said Electron "lets us iterate faster" and makes Windows and Linux possible. |
| ChatGPT desktop | Electron since July 2026 (the Codex app became the ChatGPT app) | The earlier native Swift/AppKit Mac app remains as "ChatGPT Classic". Reported sizes: about 159 MB native vs about 1.5 GB for the combined Electron app. |
| Claude desktop | Electron | One React codebase for macOS and Windows. Not re-verified for this document. |

All four now ship Chromium through Electron. The one native client, the original
ChatGPT Mac app, was replaced by the Electron app and kept only as a legacy option.

## Recommendation

Move the desktop shell from Tauri to Electron, so the same engine runs everywhere.

- Rendering would be Chromium on macOS, Linux and Windows. It would match
  `bun run dev` in Chrome and the Android Capacitor WebView. After the move, the
  WebKit-only branches and `rendering.rs` can be deleted, not maintained.
- The shell would be TypeScript, like `webui/` and `desktop/ui/`. Rust would no
  longer be needed to maintain the desktop app.
- The Python gateway does not change. Unlike OpenCode, Kohaku cannot embed its
  server in the main process, so the Electron main process spawns
  `python -I -m kohaku.desktop` with the same private NDJSON pipe. The protocol in
  `protocol.rs` and `backend-compat.json` carries over as is.

Costs to accept:

- Bundles grow by roughly 100 to 250 MB, and baseline memory rises.
- Electron releases a major version about every 8 weeks, so the shell needs a
  scheduled upgrade lane to keep Chromium security fixes current.
- Packaging and signing move to Electron Forge or electron-builder: macOS
  notarization, the microphone entitlement, and the Fedora RPM.
- About 4,500 lines of Rust need porting. The controller state machine, pipe
  protocol, tray, single-instance, window state and preferences are the bulk of
  it. Electron has built-in APIs for tray, single-instance lock, `safeStorage`
  and the native dialog, and `shell.openExternal` covers external links.

Alternatives considered:

- **Stay on Tauri and keep patching.** This is cheap each time, but the cost keeps
  coming back and the UI quietly degrades on Linux.
- **Tauri with a CEF/Chromium runtime.** This would keep Rust and add Chromium. It
  is not yet a stable, supported Tauri backend; recheck before committing to it.
- **Native UI like ChatGPT macOS.** This would fork the shared WebUI, which is
  meant to serve Desktop and Mobile.

## Plan with gates

1. **Measurement spike (go/no-go).** Write a minimal Electron shell that loads the
   gateway WebUI URL. On the same Fedora and macOS machines, compare it with Tauri
   using the existing FPS overlay script (fps plus worst frame), scrolling a long
   thread, streaming, and opening and closing the dock with WebKit fallbacks
   turned off. Record cold start time, RSS and bundle size. Continue only if
   Chromium clearly wins on Linux and does not lose on macOS.
2. **Port the shell.** Port the controller and protocol to the Electron main
   process with matching tests, and reuse `desktop/ui` as the setup renderer.
   Window lifecycle (hide, focus, close-to-tray) must keep the Desktop behaviors
   listed in `AGENTS.md`.
3. **Parallel beta.** Ship the Electron build next to the Tauri build, as OpenCode
   did, until it reaches parity on setup, tray, notifications, microphone,
   external links and reconnect.
4. **Remove WebKit code.** Delete `src-tauri`, `rendering.rs`,
   `isLinuxWebKitRuntime` and `isLinuxDesktopWebKit`, and the `.webkit-runtime` CSS,
   and re-enable the effects that were turned off.

## Mobile impact

None. The Android app stays on Capacitor and keeps packaging the same `webui/`
build. The shared UI detects the desktop host in a few places through
`window.__TAURI_INTERNALS__` (`lib/runtime.ts`, `lib/task-notifications.ts`,
`ThreadComposer.tsx`, `OverviewSettings.tsx`). Replace those checks with a small
`window.kohakuDesktop` bridge that the Electron preload script exposes. Mobile
already works this way through `window.kohakuMobilePairing`.

If an iOS app is added later, WebKit returns for that target alone. Keep using the
`.webkit-runtime` mechanism there instead of designing the shared UI around WebKit.
