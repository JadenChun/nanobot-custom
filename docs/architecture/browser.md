# Kohaku browser architecture

**Status** — Proposed Chrome design. The current Desktop release still uses Electron for the browser panel.

## Decision

Keep one **Browser** interface and use Google Chrome for both agent work and manual browsing.
Let the user select a profile on each device. The default is a persistent profile that Kohaku creates for that device.
Keep Electron as the Desktop shell. Retire its embedded browser only after the [migration checks](../roadmap/chrome-browser.md) pass.

This design keeps one set of controls for development previews, authenticated websites, and ordinary browsing.
It avoids a second personal-browser integration. Streaming adds latency and can change how dialogs and keyboard input work.
The migration must measure those costs before replacing native interaction.

## Current implementation

The [Electron host](../../desktop/electron/src/main/browser/host.ts) assigns a page to each root chat.
The [Electron runtime](../../desktop/electron/src/main/browser/electron.ts) uses a shared persistent partition and parks hidden pages.
The [agent tool](../../kohaku/agent/tools/agent_browser.py) prefers the Desktop host in automatic mode when that host is available.
An external debugging connection and isolated automation are separate tool options.

The [right panel](../../webui/src/components/thread/browser/BrowserPanel.tsx) can display a preview or the native page on Desktop.
The [gateway](../../kohaku/webui/browser_view_ws.py) sends view state and frames to authorized subscribers.
Mobile can preview the page and request control. It does not forward general page input.

### New tab in the right panel

On a supported Desktop build, select **+** in the chat or panel header.
The [New tab panel](../../webui/src/components/thread/NewTabPanel.tsx) puts the cursor in a central search field.
Enter a web address and press **Enter** to open the page.
Select **Browser** to restrict the field to addresses. Otherwise, the field also searches the loaded session artifacts.
The other shortcuts open Changes, Artifacts, or Processes in the same panel.

The Desktop host checks the address before it creates a page. The user has control from the first page event.
The gateway reports the page to the chat. The user can select **Hand back** to let the agent continue.
If the chat already has a page, **Browser** returns to that page. The host rejects a second request during page creation.
The launcher does not send a chat message. Mobile and older Desktop builds retain their existing controls.

## Linux Chrome prototype

The [managed launcher](../../desktop/electron/src/main/browser/managed-chrome.ts) discovers standard native and Flatpak installations.
It creates a dedicated profile for each installation type. It refuses a locked profile.
The Desktop main process owns the Chrome pipe. Chrome does not need a TCP debugging listener.
The prototype attaches a separate session to each new page and captures JPEG frames on request.
Only trusted host code can use the raw connection. Keep the existing page filter between the agent and Chrome.
See the [initial results](../roadmap/chrome-browser.md#initial-results) for the streaming comparison and outstanding checks.

## Proposed components

```text
Desktop settings ──► Local profile and process manager ──► Chrome
                                                           ▲
Agent ──► agent_browser ──► session and control checks ──► agent-browser
                                   ▲                       │
Desktop viewer ──► authorized input┘                       │ frames
                                                           ▼
Floating preview / right panel / full-size viewer ◄── Kohaku gateway
```

| Component | Responsibility |
| --- | --- |
| Desktop shell | Discover installations, manage local preferences, and start or attach to a compatible Chrome instance. |
| Browser host | Bind each chat to its permitted tab IDs. Check ownership, destinations, commands, and control state. |
| Agent tool | Keep the existing agent-facing interface. Use `agent-browser` for snapshots, navigation, and actions through the Chrome DevTools Protocol (CDP). |
| Stream adapter | Connect the authorized tab to the viewer. Translate input coordinates and discard stale frames. |
| Gateway and WebUI | Reuse the existing session routing, status, navigation, takeover controls, and floating preview. |

The [upstream streaming API](https://agent-browser.dev/streaming) supports browser frames and mouse, keyboard, and touch events.
Test the installed CLI version with an attached Chrome tab before selecting this transport.
A stream that accepts input must stay behind Kohaku's control checks. Never give a preview subscriber direct access to that stream or CDP.

## Profile selection

A [Chrome user data directory](https://chromium.googlesource.com/chromium/src/+/HEAD/docs/user_data_dir.md) can contain several profile directories.
Store the installation, user data directory, and profile directory together in device-local settings.
Use display names only as labels. Resolve paths in the installation's environment, including the Flatpak sandbox.

| Choice | Behavior |
| --- | --- |
| Kohaku profile | Create a separate user data directory on first use. Keep cookies and storage across restarts. |
| Existing profile | Let the user select a discovered, compatible profile. Explain that the agent can use its signed-in accounts. |
| Browse for a profile | Validate a user-selected directory under the same rules. This is another way to select a profile. |

[Chrome 136 and later](https://developer.chrome.com/blog/remote-debugging-port) restrict remote debugging in the default user data directory.
Choosing another profile inside that directory does not remove the restriction.
Show restricted profiles with a reason. Offer the Kohaku profile and an ordinary sign-in flow.
Never copy cookies, migrate credentials, change desktop shortcuts, or change the system browser default.

Discovery must distinguish available, connected, in-use, restricted, and missing profiles.
Reuse a connection only when Kohaku can verify its identity, selected profile, and permitted tabs.
If another process holds the directory, leave it running. Never remove a profile lock or start a second writer.
If an existing browser is visible, explain that attaching leaves it visible.
For a profile change, finish or explicitly stop affected work before switching. Keep the previous selection if validation fails.

The profile belongs to the device. Tabs belong to chats. Cookies and site storage can cross chat boundaries within the same profile.
Never present separate tabs as separate accounts. Do not expose unrelated tabs to an agent.
A paired mobile client uses the host browser. It cannot select a host filesystem path.

## Display and control

| Surface | Behavior |
| --- | --- |
| Background | Run without a separate Chrome window, taskbar entry, or focus change when Kohaku launches Chrome privately. Stop frame delivery without viewers. |
| Floating preview | Show the active chat's page and status. Minimize without closing the tab or stopping work. |
| Right panel | Open Browser manually or from the preview. Support addresses, search, navigation, tab selection, and manual interaction. |
| Full-size viewer | Enlarge the same stream. Return to the panel without restarting Chrome or moving a window between displays. |

Changing the display does not change control. **Take over** stops new agent actions on the selected page.
Wait for any action in progress to settle before granting manual input. **Hand back** restores agent access explicitly.
Keep control paused after a viewer disconnects until the owner resolves it.
During a login or payment handoff, suspend agent observation and exclude sensitive input and frames from logs and history.

Close a tab only on an explicit close action. Close only the current chat's owned tabs on session reset.
On shutdown, stop processes that Kohaku owns. Detach from an existing browser without terminating it.
After a crash or reconnect, refresh tab identity, control state, and viewport size before accepting input.
Reject events for a previous tab or connection. Never replay a click, submission, or payment automatically.

## Security and compatibility

- Bind automation and streaming endpoints locally. Allocate ports dynamically where supported. Authenticate the connection and restrict permitted origins.
- Preserve the [navigation policy](../../desktop/electron/src/main/browser/policy.ts) and [command restrictions](../../desktop/electron/src/main/browser/cdp-filter.ts) across automation, manual navigation, redirects, popups, and subresource requests.
- Keep the gateway, browser control endpoints, and other protected local services inaccessible from page content. Allow approved local development previews.
- Keep uploads and downloads blocked until file permissions, destination checks, and explicit user controls apply.
- Separate preview access from input, takeover, and close permissions. Keep Mobile preview-only for page input during the initial migration.
- Record sanitized failure categories, status codes, and blocked actions. Omit credentials, cookies, query strings, page bodies, and keystrokes.

If the replacement cannot enforce these boundaries, keep the current browser implementation in service.
