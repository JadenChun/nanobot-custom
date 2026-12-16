# macOS desktop usage and validation

Kohaku Desktop is an Electron app that renders the shared WebUI from a local gateway. It does
not bundle a second backend, change the existing CLI installation or add a LaunchAgent. See
[README.md](README.md) to build and install it.

## Setup

On first launch the setup window suggests `~/.kohaku/config.json` and a managed Python install
(`~/.local/share/kohaku/desktop-current` first, then `current`). It remembers the resolved
release rather than the moving selector. You can choose other paths before clicking
**Connect**.

If the standard config is missing, **Connect** creates a private loopback config with a
generated WebUI auth secret. It never replaces an existing file, uses the fallback for a missing
custom path, or rewrites a config that fails validation. A fresh profile still needs a model
provider if the environment does not configure one.

The gateway management and WebSocket listeners must both be loopback-only, and WebSocket
authentication must be configured. The app does not rewrite either listener setting.

The selection is saved to `~/Library/Application Support/kohaku-desktop/preferences.json` (or
under `XDG_CONFIG_HOME`). Electron's own data, including `window-state.json`, is in
`~/Library/Application Support/Kohaku`. Web storage is kept in memory only; chat history stays
in the selected profile.

## Behavior

- The window opens at 1120 x 780, shrunk to fit smaller displays, and keeps its size between
  runs. Setup and chat share it.
- Closing the window hides it. The Dock icon or a second launch brings it back.
- The menu bar icon is shown only while the gateway is verified ready.
- Off-site `http`/`https` links open in the system browser. Native setup commands are exposed
  only to the local setup page. See [Behavior](electron/README.md#behavior) for the limits.
- A gateway already running under `kohaku gateway --foreground` with the same profile is
  attached, not taken over. Quitting Desktop leaves it running; use `kohaku gateway stop`.
- Quitting stops a gateway that Desktop started or adopted. Force Quit is not a managed
  shutdown; the gateway may stay up and is reconciled on relaunch.

## Code signing and privacy permissions

macOS attributes the gateway's Accessibility, input-posting and screen permissions to
`Kohaku.app`, because the app launches the gateway. The build is ad hoc signed
(`identity: "-"` in `electron/electron-builder.yml`), so its designated requirement is its
CDHash. After every rebuild macOS stops honoring the earlier grants: System Settings still shows
Kohaku as enabled, but input tools fail until you remove the entry and add the app again.

To avoid this, install with `KOHAKU_SIGN_IDENTITY` set to an Apple Development certificate
(see [README.md](electron/README.md)).

Grant the microphone, Accessibility and Screen Recording again after replacing an app with a
different signature. Stop the gateway (`kohaku gateway stop`) before relaunching: a gateway adopted
from a previous app keeps that app's identity.

## Electron checklist

Apple Silicon. These statuses were recorded on 2026-12-11 on the pre-cutover build (0.3.0, named
`Kohaku Electron`).

On `Kohaku` 0.4.0 the same day, these were run again and passed: type check, unit tests, smoke,
`bun run dist:dir`, strict signature, `Info.plist`, fuses, and packaged `--version` and
`--check-install`. The other rows, including the `.dmg` build, have not been re-run.

- **Verified**: run on that date, by the method given.
- **Automated**: covered by tests with fakes or stubs; not observed in a real session.
- **PENDING**: needs the owner at the Mac.

"Smoke" means `bun run smoke`: the unpackaged build against a real managed gateway in a
temporary HOME. It is not the packaged app. Local evidence for packaging is the built app under
`electron/release/` (gitignored).

| Item | Status |
| --- | --- |
| Release `.app` and `.dmg` build | Verified: `bun run dist:mac` |
| Packaged `--version` and `--check-install` | Verified: exit 0 with a temporary HOME |
| Strict ad hoc signature | Verified: `codesign --verify --deep --strict`; hardened runtime on |
| Entitlements, `Info.plist`, fuses | Verified by readback: microphone is the only usage string |
| Designated requirement with a stable identity | PENDING: needs a certificate |
| dmg mounts and installs | PENDING |
| Packaged GUI launch (setup page, tray icon, user data location) | PENDING |
| Type check and unit tests | Verified: `bun run typecheck`, `bun run test` |
| Launch Services opens the bundle; native file pickers | PENDING. Picker commands: automated |
| Chat connects to a managed gateway | Verified: smoke loads the WebUI chat page |
| Streamed reply from a scripted provider | PENDING |
| Second launch brings the window back | Verified: smoke |
| Dock click reopens | PENDING |
| Tray Quit, SIGTERM, SIGINT stop the gateway and close its ports | Verified: smoke |
| Cmd+Q keystroke | PENDING. Menu item to controller: automated |
| First run: default selection and config creation | Automated |
| First run: 0600 config only on Connect, provider guidance, operator config unchanged | PENDING |
| Window size, small displays, size kept on reconnect | Automated; on screen PENDING |
| Foreground gateway attach, not stopped on quit; loopback-only chat origin | Automated; end to end PENDING |
| Off-site links open in the system browser | Verified: smoke, with the browser call stubbed. Real browser PENDING |
| Menu bar icon only while ready | Automated; appearance PENDING |
| No extra Dock icon for the gateway | PENDING |
| Accessibility and screen grants attach to the app; rebuild loses them | PENDING |
| Microphone TCC dialog and denial | Automated with a stubbed system dialog; real dialog PENDING |
| Notifications | PENDING |
| Sleep and reconnect | PENDING |
| Gateway restart and revive | Controller logic automated; real restart PENDING |
