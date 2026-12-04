# macOS desktop usage and validation

Kohaku uses AppKit and WKWebView through Tauri. It does not bundle a
second backend or a browser, change the existing CLI installation, or add a
LaunchAgent. On first launch, the setup window suggests `~/.kohaku/config.json`
and a managed Python install (`~/.local/share/kohaku/desktop-current` first,
then `current`). It remembers the resolved release rather than the moving
selector. You can choose different paths before clicking **Connect**.

If the standard config is missing, **Connect** creates a private loopback
config with a generated WebUI auth secret and the usual Kohaku defaults.
It never replaces an existing file, uses the fallback for a missing custom
path, or rewrites a config that fails validation. No gateway starts before
the normal provider and runtime checks pass; a fresh profile still needs a
model provider if one is not configured in the environment.

Kohaku opens a centered window with a default content size of 1120 × 780
points. On smaller displays, it reduces the starting size to fit the usable
area and leave room for the native title bar, subject to the window's minimum
size. Setup and chat share the resizable window, so connecting or reopening
it from the Dock does not reset its size.

Both the gateway management and WebSocket listeners must be
loopback-only. WebSocket authentication must be configured. A management bind
of `0.0.0.0` is not eligible, even if WebSocket is already on loopback. The app
does not rewrite either listener setting.

The shell remembers selectors under
`~/Library/Application Support/kohaku-desktop/preferences.json` (or the
explicit `XDG_CONFIG_HOME`). Chat's website data uses a nonpersistent
WKWebView store; backend chat history remains in the selected profile. The
host grants navigation only to the packaged setup page and the verified
gateway origin. Off-site `http`/`https` links and popups (without embedded
credentials) open in the system browser instead of the webview; every other
scheme is denied, and the webview never opens a second window. Native
commands are exposed only to the local setup page. macOS asks for microphone permission
after Kohaku opens chat for the first time. If you deny access, use
**Privacy & Security** in System Settings to permit access. The qualification
below predates the microphone change.

The menu bar icon is shown while Desktop is running and the selected gateway is
verified ready. Closing the chat window keeps the gateway and menu bar icon
available. Reopen chat from the Dock or choose **Open Chat** in the menu bar.
If the gateway stops, the icon disappears; the Dock still opens the status
window. Readiness changes never restore the window or take focus.

When the optional desktop-use tool is enabled, the app-managed gateway sets a
background-only AppKit activation policy. Screen and input operations still use
the existing macOS permissions, but the gateway does not add a separate Python
icon to the Dock or app switcher.

### Code signing and persistent privacy permissions

macOS attributes the gateway's Accessibility, input-posting, and screen
permissions to `Kohaku.app`, because the app launches the gateway.
`tauri.macos.conf.json` uses ad hoc signing (`"signingIdentity": "-"`) so
anyone can build without a certificate. An ad hoc bundle's designated
requirement is its CDHash. Every rebuild gets a new hash, so macOS stops
honouring the earlier grant. System Settings still shows Kohaku as enabled,
but input tools fail until you remove the entry and add the app again.

For a long-lived install, sign with a stable identity at build time instead of
editing the config:

```bash
security find-identity -v -p codesigning   # pick an "Apple Development" hash
APPLE_SIGNING_IDENTITY=<hash> cargo tauri build --bundles app -- --locked
codesign -d -r- path/to/Kohaku.app        # expect: identifier "org.kohaku.desktop" and anchor apple generic ...
```

With a certificate-based designated requirement, grants survive rebuilds that
use the same team. After you switch from an ad hoc build, grant permissions
once more. Also stop the gateway (`kohaku gateway stop`) before relaunching:
a gateway adopted from the previous app keeps that app's identity.

If the matching profile is already running under `kohaku gateway --foreground`,
Desktop connects to that gateway without starting a second one or taking over
its lifecycle. It reconnects when the same profile comes back. **Quit Kohaku**
(Cmd+Q) exits Desktop and removes its icon, but does not stop a CLI-owned
gateway. Use `kohaku gateway stop` with the same config to stop that gateway.
If Desktop started or adopted a managed gateway instead, **Quit Kohaku** still
stops that gateway before exiting. Force Quit and external app termination are
not managed shutdowns; the persistent gateway can remain available for
reconciliation on relaunch. On stop, the adapter revalidates the selected
process and uses a Darwin audit token (which includes a PID generation) to
send SIGTERM. It then waits for that process's kqueue exit event. It does not
fall back to a PID-only signal or SIGKILL. Linux retains its existing pidfd
path.

## Verification (2026-11-18)

- Apple Silicon, macOS 27.0.1, Xcode 27.0, Rust 1.100.0, Tauri CLI 2.10.1.
  Native release bundle built, passed its install check, and passed strict
  ad hoc code-signature verification. Intel, older macOS versions, and
  notarized distribution were not verified.
- Locked Rust tests: 17 passed, including local-only setup ACL and gateway
  navigation policy. Focused Python desktop tests: 14 passed and 7 skipped
  (Linux-only paths). Full-source BasedPyright: zero diagnostics before
  and after. Fedora runtime was not requalified by this run.
- Launch Services opened the bundle. Native setup selected a separate config
  and port-capable backend. WKWebView connected and received a streamed reply
  from a loopback scripted provider. Reopen and a second executable launch
  retained the original desktop host and gateway. Cmd+Q exited both
  captured processes and closed the fixture's two listeners.
- The operator config was left byte-for-byte unchanged and was not used for
  the run. No live provider credentials or jobs were used.

First-run follow-up: the rebuilt app prefilled the standard config and the
managed interpreter in two disposable homes. One-click Connect used the
existing profile unchanged, streamed a reply, and stopped both test listeners
on Cmd+Q. In the empty home it created a mode-0600 loopback config only on
Connect and showed the missing model-provider guidance without starting a
gateway. The updated suite passed 18 locked Rust and 17 Python desktop tests
(7 existing Linux-only skips); full-source type checking remained clean.
