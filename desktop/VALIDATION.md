# Fedora desktop usage and validation

Kohaku Desktop is an Electron shell for an already installed Kohaku Python backend. The RPM
(`kohaku-desktop` 0.4.0) holds the shell, setup page, icon, compatibility manifest and license
notices. It does not install Python, the WebUI chat, Python packages or a gateway service. It
does not depend on WebKitGTK or AppIndicator.

Linux validation of 0.4.0 is deferred. The target is Fedora 44 with KDE Plasma on Wayland.

## Build, install and use

Build with `bun run dist:linux` in `desktop/electron` (needs `rpm-build` and `libxcrypt-compat`),
or with the [Docker helpers](electron/README.md#linux-in-docker). Install the RPM with the system
package manager, then open **Kohaku** from the application menu or run `kohaku-desktop`.

On first use, select the existing config and Python interpreter and connect. The shell validates
the installation before it opens chat, and never installs or updates that environment. The
selection is saved to `~/.config/kohaku-desktop/preferences.json` (or the XDG config directory).

Closing the window hides it, or minimizes it when there is no tray host. The gateway keeps
running. To stop a managed gateway and exit, choose **Quit** in the tray or setup controls, or
press Ctrl+Q, and wait for the confirmed stop. Uninstalling the RPM does not stop a gateway.

Chromium needs user namespaces (or its setuid helper) even for `--version`, so the app does not
start in a container that blocks them.

Upgrading from an RPM of the earlier shell, including the `Obsoletes` rule for it, is not done
yet.

## Voice input

Kohaku asks for microphone access after it opens chat for the first time. If you select **Not
now**, it asks again when the page next wants audio. The choice is saved to
`kohaku-desktop/microphone` in the configuration directory.

## Electron checklist

These statuses were recorded on 2026-12-11 on the pre-cutover build
(`kohaku-desktop-electron` 0.3.0). None has been re-run on `kohaku-desktop` 0.4.0.

- **Verified**: run on that date, by the method given.
- **Automated**: covered by tests with fakes or stubs; not observed in a real session.
- **PENDING**: needs Fedora KDE Wayland hardware or the owner.

All Linux runs so far used `fedora:44` in Docker: arm64 native and x86_64 emulated, headless
under Xvfb (X11, not Wayland). Local evidence is in `electron/release/linux-arm64/` and
`electron/release/linux-x64/` (gitignored).

| Item | Status |
| --- | --- |
| RPM builds | Verified: arm64 and x86_64 (`build.log`) |
| Payload and dependencies; no WebKitGTK or AppIndicator | Verified: both arches (`verify.log`) |
| Install in a clean container | Verified: `dnf install`, no missing libraries (`verify.log`) |
| Upgrade, downgrade, uninstall, reinstall | PENDING |
| `--version`, `--check-install` without a display | Verified: both arches, seccomp unconfined |
| Installed RPM renders setup and quits on SIGTERM | Verified: both arches (`setup-screenshot.png`, `gui.log`) |
| Renderer sandbox active | Verified: arm64. x86_64 not read |
| Installed RPM starts an installed backend | PENDING |
| Real gateway start, chat page and stop | Verified: arm64, unpackaged build, stand-in tray host (`smoke-trayhost-final.log`). x86_64 tests not run |
| Stop does not hang | Backend deadlock (4 of 22 runs) and startup-claim stall: fixed; Linux rerun PENDING. A stop during MCP connect or recovery scan can still time out |
| Cross-session-bus single instance | PENDING |
| Close-to-hide and tray restore | Verified with the stand-in tray host; real tray host PENDING |
| Draft, attachment and text retained while hidden | PENDING |
| Five minutes hidden, ten close/restore cycles, resource use | PENDING |
| Renderer stalled | Automated (hide timeout); native PENDING |
| Renderer killed | PENDING |
| Tray Quit during a streaming run | PENDING |
| No tray host: window minimizes | Automated. Smoke passed on arm64 with openbox and a container copy of the test with the hide expectation hard-coded off (`smoke-notray-wm.log`); rerun with the repository test PENDING |
| Window, tray and launcher icons; KDE Wayland association | PENDING. Icon, desktop file and `StartupWMClass` are in the RPM |
| Single window from setup to chat | Verified under Xvfb (smoke); on hardware PENDING |
| Frame rate, black content, GPU drivers | PENDING |
| Voice input prompt and remembered "Not now" | Automated; real microphone PENDING |
| Task-completion notification | PENDING |
| Sleep and reconnect; gateway restart and revive | PENDING |
| x86_64 on real hardware | PENDING |
