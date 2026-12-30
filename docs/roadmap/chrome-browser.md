# Move the Kohaku browser panel to Google Chrome

Status: planned

Area: desktop, agent, webui, remote, mobile

Updated: 2026-12-30

## Outcome

Users choose one Chrome profile on each device. The agent and user share the same page through the existing Browser interface.
Kohaku can work in the background on Fedora without opening a separate desktop window.
The user can watch, take over, and return control without losing the page.

Follow the [browser architecture and interaction design](../architecture/browser.md).
Keep the current Electron browser available for rollback during migration.
Exclude personal-browser extensions, silent profile imports, and a permanent browser engine selector from this project.

## 1. Establish feasibility on Fedora and Wayland

- Record the installed Chrome package, sandbox, and `agent-browser` version. Check which stream and tab controls that version supports.
- Use a disposable profile and a local test page. Compare the existing Electron panel, headless Chrome, and graphical Chrome on a private display.
- Measure startup time, input latency, text clarity, CPU, GPU, and memory with the panel open, minimized, and hidden.
- Verify that the agent and viewer use the same tab. Check typing, scrolling, drag, zoom, resize, keyboard layouts, dialogs, and popup handling.
- Verify that Chrome stays out of the taskbar and does not steal focus. Confirm that a hidden viewer stops frame delivery.
- Test a login with user participation. For Invoicely, distinguish a site response from a local policy refusal or a failed redirect.

**Decision gate.** Record the comparison and select one background launch method.
Use upstream streaming only if it preserves tab ownership, control handoff, and input isolation.
Document gaps before adding a custom transport. Do not infer website compatibility from the browser name.

## 2. Add device-local profile settings

- Add **Settings → Browser** with installation detection, profile selection, compatibility status, and an option to browse for a directory.
- Default new devices to the Kohaku profile. Detect native Linux and Flatpak installations first. Validate Windows and macOS discovery before enabling those targets.
- Support existing compatible profiles after explicit selection. Validate the parent directory, profile, and lock state before launch.
- Detect existing configured connections as candidates. Require confirmation before adopting an external profile.
- Test fresh installations, duplicate labels, unavailable paths, a restricted default directory, a busy profile, and a second device.

**Exit check.** No machine-specific path, account name, profile name, or debugging port is required. A failed selection preserves the previous configuration.

## 3. Connect automation and manage ownership

- Adapt `desktop/electron/src/main/browser/`, `kohaku/agent/browser_host.py`, and `kohaku/agent/tools/agent_browser.py`.
- Launch on demand or attach to a verified compatible process. Track process ownership and the tabs assigned to each root chat.
- Preserve `agent_browser` as the agent tool. Prevent unrestricted access to other tabs, the browser profile, and local control endpoints.
- Apply navigation and file policies before enabling agent use. Test two concurrent chats, redirects, popups, local previews, and unauthorized actions.

**Exit check.** Each chat controls only its own tabs. Closing one chat leaves other chats and independently started Chrome processes intact.

## 4. Integrate the viewer and control handoff

- Adapt `BrowserPanel`, `BrowserPreviewPip`, `useBrowserViews`, and the gateway's browser view handlers.
- Preserve the **+ New tab** launcher, address field, file search, and panel shortcuts.
- Let each new address open an independent Chrome tab in the same chat. Track each tab by its stable ID.
- Keep the agent on its assigned tab when the user selects another tab. Require explicit handoff to change the agent target.
- Test two pages in one chat. Close one page and check the other page for unchanged history and form data.
- Reuse the selected tab across preview, interactive panel, and full-size viewer.
- Keep preview subscribers read-only. Test takeover during an agent action, private login, explicit handback, and a disconnect during takeover.
- Reconcile state after Desktop hide and restore, Mobile sleep, reconnect, and browser restart. Reject stale input and frames.
- For new remote operations, update the gateway contract, edge checks, operation registry, mobile contract copy, and parity inventory together.

**Exit check.** Control has one owner. Changing the viewer preserves the page, form state, and login. No background stream runs without a subscriber.

## 5. Validate and roll out

1. Run focused browser host, agent tool, Electron, WebUI, remote authorization, and mobile parity checks.
2. Build the WebUI and Desktop package. Verify a packaged installation on Fedora and record the comparison with phase 1.
3. Exercise a development preview and an authenticated workflow with the user's consent. Record failures without capturing private content.
4. Enable Chrome for a limited rollout only after the functional and security checks pass. Keep the prior release and its Electron profile intact.
5. If the rollout fails, restore the prior release and the previous local settings. Preserve both profiles. Never switch authenticated identities silently.
6. After acceptance, remove the embedded browser view, parking window, native placement logic, and redundant frame capture. Retain the Electron shell.
7. Update the architecture, feature map, and user guide. Record the validated platforms and remaining limitations.

**Completion criteria.** The owner can browse manually, delegate a tab, complete a private handoff, and resume the same task.
A clean device starts with an isolated profile. An existing compatible profile remains usable without changing the user's normal launcher.
The release passes isolation, background operation, recovery, and rollback checks.
