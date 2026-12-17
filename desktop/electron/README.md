# Kohaku Desktop

The Electron shell of Kohaku for macOS and Linux. It runs the controller, so with a saved
selection or an installed backend it starts or attaches to a gateway.

## Install on macOS

On an Apple Silicon Mac, in this directory:

```bash
bun install
bun run install:mac              # builds, then installs ~/Applications/Kohaku.app
bun run install:mac --replace    # the same, over an installed Kohaku
```

An absolute `.app` path as the last argument installs there instead. `--replace` moves the old
app to `<target>.backup-<time>` and prints that path. Quit the running app first.

To keep macOS permission grants across rebuilds, sign with an Apple Development certificate
(`security find-identity -v -p codesigning` lists them):

```bash
KOHAKU_SIGN_IDENTITY="<name, team code or hash>" bun run install:mac --replace
```

Later `--replace` installs reuse the certificate of the app they replace. Without one the build is
ad hoc signed, and macOS may ask for the microphone, Accessibility and Screen Recording again.

## Develop

```bash
cd ../ui && bun install && bun run build   # the setup page served by the shell
cd ../electron
bun install
bun run build       # main process and preloads into dist/
bun run start       # electron .
bun run typecheck
bun run test
bun run smoke       # the built app against a real gateway; run `bun run build` first
```

`bun run smoke` opens a window and, on macOS, a menu bar icon for a few seconds. It keeps
HOME, the XDG directories, user data, config and ports in a temporary directory. It needs
`../ui/dist`, `../../.venv` and a built WebUI in `../../kohaku/web/dist`. To test an installed
backend and its WebUI instead, set `KOHAKU_SMOKE_PYTHON` to that backend's interpreter.

Both builds are separate: rebuild the one you changed.

```bash
./node_modules/.bin/electron . --version
./node_modules/.bin/electron . --check-install   # checks ../backend-compat.json
```

Renderer console messages are printed to stdout in unpackaged runs.

## Package

| | |
| --- | --- |
| Display name | Kohaku (`Kohaku.app`) |
| Bundle id | `org.kohaku.desktop` (Computer Use relies on it) |
| Executable, RPM, `/opt` directory, desktop file, icon, `StartupWMClass` | `kohaku-desktop` |
| User data | `Kohaku` under the platform's application data directory |

The preference file, the microphone choice and the theme are in `kohaku-desktop` under the
configuration directory.

```bash
bun install          # in this directory
bun run dist:dir     # unpacked app for this platform
bun run dist:mac     # on macOS: .dmg and .app
bun run dist:linux   # on Linux: RPM (needs rpm-build and libxcrypt-compat)
```

Cross-building the RPM on an arm64 host with `--x64` is untested.

Output goes to `release/`. Each script builds `../ui` (no dependencies) and the bundles first. Use these scripts rather than `electron-builder` alone: they set the Linux product
name (`build.ts`).

The setup page (`ui/`) and `backend-compat.json` are inside `app.asar`; the tray icon, licenses
and notices are beside it in the resources directory. `build/` holds the packaging sources.

Fuses, set before signing (`electron-builder.yml`):

| Fuse | State |
| --- | --- |
| `RunAsNode` | off |
| `EnableNodeOptionsEnvironmentVariable` | off |
| `EnableNodeCliInspectArguments` | off |
| `OnlyLoadAppFromAsar` | on |
| `EnableEmbeddedAsarIntegrityValidation` | on (Electron does not enforce it on Linux) |
| `EnableCookieEncryption` | on |
| `GrantFileProtocolExtraPrivileges` | off |

macOS builds are ad hoc signed with the hardened runtime and are not notarized. A rebuild loses
the microphone and other permission grants. `Info.plist` asks only for the microphone, and App
Transport Security allows only local networking (`build/after-pack.cjs`).

## Behavior

- Closing the window hides it (Linux without a tray host: minimizes). Quit goes through the
  controller, also for Ctrl+Q (Linux), SIGTERM and SIGINT; if stopping the gateway cannot be
  confirmed the app stays running, and the setup page offers Retry (click the Dock icon on
  macOS). A second signal ends the process without waiting.
- A second launch brings the running window forward.
- The tray has the state, Open Chat, Retry and Quit. On macOS it is shown only while the
  gateway is running. A Linux tray host that disappears does not bring a closed window back;
  launching the app again does.
- Window size and maximized state (and position on macOS) are saved to
  `window-state.json` in the user data directory.
- Web storage is in memory on macOS and persistent on Linux.
- The app owns the light/dark theme: the WebUI's toggle sends it (`light`, `dark` or `system`)
  over the one message a gateway page may send, accepted only from the current gateway's top
  frame. It is saved in `theme` and applied with `nativeTheme.themeSource`, so the startup
  page, the chat page, the title bar and the window background follow it and keep it across
  restarts. Without a saved choice the system appearance is used.
- The startup page and the WebUI share colours (`webui/src/theme/tokens.css`) and the loading
  screen (`boot-splash.css`), which `../ui/build.ts` copies in. The window background comes
  from the same tokens (`theme.json`).
- External links open in the system browser only within 5 s of a click or key press, and at
  most once a second. Subframe navigations are blocked. `window.open` does not say which
  frame called it, so nothing opens externally while the page has any subframe or no frame
  has focus.
- Web permissions are denied, except for the current gateway: the microphone (audio only),
  clipboard writes and full screen. The first chat page asks for the microphone. Linux
  remembers the answer; after "Not now" it asks again when the page wants audio.
- There is an application menu on macOS only.
- `KOHAKU_DESKTOP_DISABLE_GPU=1` turns hardware acceleration off, for machines whose GPU
  driver breaks rendering.
- `KOHAKU_DESKTOP_FPS_OVERLAY=1` shows a frame-rate readout on gateway pages (Linux).
- `KOHAKU_DESKTOP_TEST_USER_DATA` moves user data for the smoke test. Packaged builds ignore
  it.

## Linux in Docker

The [helper scripts](scripts/linux-docker/) need Docker and network access. They mount the
repository read-only and write to `release/linux-<arch>/`. Run them from this directory.

| Command | Does |
| --- | --- |
| [`build-rpm.sh arm64\|x64`](scripts/linux-docker/build-rpm.sh) | builds the RPM; x64 is emulated on Apple Silicon |
| [`verify-rpm.sh arm64\|x64`](scripts/linux-docker/verify-rpm.sh) | inspects, installs and runs the command line checks |
| [`gui.sh arm64\|x64`](scripts/linux-docker/gui.sh) | launches the installed app under Xvfb |
| [`TRAY_HOST=fake smoke.sh arm64`](scripts/linux-docker/smoke.sh) | unit tests and smoke with a stand-in tray host; needs a built WebUI |

`verify-rpm.sh` and `gui.sh` expect exactly one RPM in the output directory. They run the
container with `seccomp=unconfined` so that Chromium's sandbox can create namespaces.

Without `TRAY_HOST=fake` there is no tray host, so the smoke test expects the window to
minimize, and the helper starts openbox for that. This mode has not been run since the helper
and the test's tray-host check changed.

Results are in the [Electron checklist](../VALIDATION.md#electron-checklist). Logs and
screenshots are local evidence in `release/linux-arm64/` and `release/linux-x64/`.
