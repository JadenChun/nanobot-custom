# Kohaku desktop app

Kohaku Desktop is an [Electron shell](electron/README.md) for macOS and Linux around an already
installed Kohaku Python backend. The bundle holds the shell, the setup page (`ui/`), the icon,
license notices and `backend-compat.json`. It does not install Python, the WebUI chat, pip
packages or a gateway service. The setup window selects a config file and an installed
interpreter; the shell runs that interpreter with `-I -m kohaku.desktop` over a private NDJSON
pipe.

> **Where Desktop UI changes go:** The main chat, settings, composer, and Projects UI shown inside Kohaku Desktop is **`../webui/`** (built into `kohaku/web/dist/` and served by the Python gateway). `desktop/ui/` is **only** the pre-gateway setup/loading screen, and `desktop/electron/` is **only** the native shell.
>
> | To update... | Edit | Rebuild / apply |
> | --- | --- | --- |
> | Chat, composer, settings, Projects UI | `webui/src/` | `cd webui && bun run build`, then reload/restart the gateway |
> | Window, tray, menus, zoom, browser host | `desktop/electron/` | `bun run install:mac` or `bun run dist:linux` |
> | Pre-gateway setup / loading screen | `desktop/ui/` | Rebuild/reinstall the Desktop package |

| | |
| --- | --- |
| Name | Kohaku (`Kohaku.app` on macOS) |
| Version | 0.4.0 |
| Bundle id | `org.kohaku.desktop` |
| Linux package and executable | `kohaku-desktop` |

## Install

Build from `desktop/electron` with Bun 1.4.2 and Node 24:

```sh
bun install --frozen-lockfile
bun run install:mac   # Apple Silicon: build and install ~/Applications/Kohaku.app
bun run dist:mac      # macOS: .app and .dmg, ad hoc signed, not notarized
bun run dist:linux    # Linux: RPM
```

See the [Electron README](electron/README.md#install-on-macos) for `install:mac --replace`,
development commands and the Docker RPM helpers.

## Compatibility

[`backend-compat.json`](backend-compat.json) pins desktop protocol 1, backend version 0.3.0 and
the `managed-gateway-v1` capability. macOS also requires `darwin-identity-stop-v1`, so the legacy
Nanobot 0.3.0 wheel is not sufficient. A version or capability mismatch leaves the setup controls
visible and does not start a gateway.

## Usage and validation

- [macOS](MACOS.md): config requirements, behavior, permissions and checklist.
- [Fedora](VALIDATION.md): install, usage and checklist.

Neither the packaged macOS app's GUI nor the app on Fedora desktop hardware has a recorded
validation run yet.
