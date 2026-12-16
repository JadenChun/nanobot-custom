# Kohaku WebUI: Browser Workbench for Self-Hosted AI Agents

<!-- Meta description: Run Kohaku from a browser WebUI with persistent and temporary chats, visible tool activity, workspace controls, Apps, skill discovery, settings, and Automations. -->

The WebUI is Kohaku's browser workbench for persistent topics, temporary
chats, visible agent activity, workspace controls, Apps, skill discovery,
settings, and Automations in one place. It shares the gateway and saved sessions
with the native terminal client.

For a visual tour, see the [README feature gallery](../README.md#-webui).
This guide follows the current source tree; some features are newer than the
published release.

The Kohaku wheel already includes the WebUI bundle. You only need
the `webui/` source directory when you are changing the frontend itself.

## Open the WebUI

Use the launcher:

```bash
kohaku webui
```

`kohaku webui` creates the config/workspace when needed, enables the local
WebSocket channel after confirmation, generates a WebUI bootstrap secret when
one is missing, starts or joins the same on-demand gateway used by the native
TUI, and opens the browser. With a fresh config,
it can open before a model is configured so you can finish setup in **Settings
→ Models**. The first-run path binds the WebUI to `127.0.0.1` by default, so
it is not available from other devices on your LAN. While the launcher remains
attached, it mirrors new log output from that exact gateway instance in the
terminal without replaying older logs.

After model setup, explicitly promote the shared gateway when you do not want to keep a client open:

```bash
kohaku gateway --background
```

`kohaku webui --background` is retained only to print migration guidance. This keeps one
unambiguous owner for persistent process lifecycle.

Each foreground WebUI or TUI launcher releases only its own client. The last
interactive launcher stops an on-demand gateway. `kohaku gateway --background` makes the
gateway persistent; manage it with `kohaku gateway status`, `kohaku gateway
logs`, `kohaku gateway restart`, and `kohaku gateway stop`.

Manual config still works. Same-machine localhost WebUI access can run without
a browser password. Set `tokenIssueSecret` when you intentionally expose the
WebUI beyond localhost or want a browser password:

```json
{
  "channels": {
    "websocket": {
      "enabled": true,
      "host": "127.0.0.1",
      "tokenIssueSecret": "your-webui-password",
      "websocketRequiresToken": true
    }
  }
}
```

The WebUI is served by the WebSocket channel on port `8765` by default. The
gateway health endpoint, `18790` by default, is not the browser UI.

## First 10 Minutes

Use the WebUI as the primary setup surface:

1. Open **Settings → Models** and configure a provider, credential, and active model preset.
2. Send `Hello!` in a new topic to prove the selected model works.
3. Use **Working in** to focus the current topic on a folder (which is writable in Sandbox by default), and use **Settings → Folders & projects** if you need extra writable roots or explicit read-only overrides.
4. Add only one capability next: a chat channel in **Settings → Channels**, a web/voice/image provider in **Settings**, or an App/MCP integration in **Apps**.
5. Restart when the WebUI shows a restart requirement, then test that capability with the smallest possible request.

This path avoids hand-editing `config.json` for normal setup. Use the reference docs when you need an option the WebUI does not expose or when you manage config as code.

## What It Is For

| Area | Use it for |
|---|---|
| Topics | Start persistent topics or temporary chats; switch, search, reorder, fork, or delete persistent topics |
| Agent activity | See thinking, tool calls, file edits with diffs, command output, and generated artifacts in context |
| Context usage | Inspect current context size, per-round token and cache usage, and compaction progress |
| Working in | Focus the current topic on a writable workspace folder without creating a new topic |
| Folders & projects | Review folder grants and remembered repository details |
| Composer | Send text, images, voice input, slash commands, and `@` mentions for topics, Apps, or MCP presets |
| Channels | Connect and validate chat platforms, install their optional support, and manage saved channel setup |
| Apps | Install, test, update, and use local CLI App adapters and MCP presets |
| Skills | Inspect and manage installed skills, or discover skills from supported marketplaces |
| Automations | Review, search, run, pause, edit, and delete scheduled and local-trigger agent turns |
| Settings | Adjust models, providers, image generation, voice, web tools, runtime, and safety options |

## Topic Workspace

The sidebar is the topic switcher. Each topic keeps its own history, title,
workspace selection, and linked automations. Use a new topic when you want a
separate context; use fork when you want to continue from an existing point
without changing the original thread.

Drag a topic within its current sidebar group to keep frequently used work in
your preferred order. Drag a topic from the sidebar into the composer when you
want to reference it in the next message instead of switching to it.

To bring another topic's work into a conversation, select it from the `@` menu
or drag it from the sidebar into the composer. The agent can read the selected
session and exchange messages with other saved sessions. See [Composer](#composer)
for the distinction between an attached reference and plain text.

### Activity and context usage

The message timeline shows replies and agent activity. Expand the **Worked for**
section to inspect the reasoning and tool activity for a completed turn.

When the agent writes or edits files, the activity item shows the target path,
status, and changed line counts. Choose **Settings → Appearance → File edit
display** to control the detail: **Summary** shows the change summary, **Diff**
shows available unified patches inline, and **Collapsed diff** lets you expand
them with **View diff**. Large diffs may hide unchanged lines or truncate the
inline preview. Select the filename in the activity row to open the read-only
file preview panel.

Select a subagent activity row to see its read-only history. On a wide screen,
file previews and subagent activity open as tabs in the same side panel. Drag
the divider to resize the panel. On a phone, subagent activity fills the screen.
Select the arrow beside the task title to return to the chat.

File previews follow the active topic's effective access. In managed mode, a
preview is available only when the server grants read access to that folder;
choosing **Full access** in older clients cannot expand those grants. Legacy
gateways continue to use their existing access mode.

Open the context indicator beside the composer model badge to see how much of
the model's context window is in use. The **Recent rounds** chart shows input
tokens for each logical model round, including tool-call rounds. Hover or focus
a bar for input tokens, output tokens, generation time, and the KV cache hit
rate when reported. Provider usage may be estimated or unavailable; these
figures are not a billing statement.

When Kohaku compacts context, the timeline shows its progress and outcome.
The compacted summary keeps earlier work available while recent messages remain
in context. See [Memory](./memory.md) for compaction and Dream consolidation.

### Session summary and side panel

The **Session details** button in the topic header opens a summary of the chat:
artifacts, processes, subagents, and changed files, plus the repository, branch,
and line totals when the folder is a git repository. A window wide enough to
show the summary card beside the chat keeps showing it; at every other width,
including a phone, the button opens the same content as a menu or bottom sheet.

Each item opens as its own tab in the side panel:

- **Changes** lists the files the agent edited in this chat. Where the folder
  is a git repository, the scope control also offers **Uncommitted** (the
  working tree against `HEAD`) and **Branch** (against a base you pick, by
  default the upstream merge base). The list refreshes when a turn ends, when
  you press refresh, and when the window regains focus. Diffs load per file.
- **Processes** opens a terminal tab for one managed process, with its output,
  status, and **Stop**.
- **Artifacts** lists generated and edited files in a sources-style view.
  Select one to preview it. Image previews have zoom and fit controls.

On a wide window, the **Enter full view** button in the tab header expands the
panel over the chat. The composer floats at the bottom and keeps its draft.
Press Esc or select **Exit full view** to restore the layout. Full view is not
offered in a narrow window or on a phone.

On a phone, the panel is a full-screen view. Items you open from the summary
return to it: press Back (or close the item) and the summary reappears.
Items you open from the chat, such as a file reference, return to the chat.

The changes API is read-only and reads git through a hardened command line
(no hooks, external diff, or text conversion filters). On a paired phone it
needs owner access. The routes are `/api/sessions/{key}/workspace-changes` and
`/api/sessions/{key}/workspace-changes/diff`
([source](../kohaku/webui/workspace_changes.py)).

### Managed background processes

The Managed Process Control Plane tracks long-running commands that the agent
starts with `exec`. A process indicator appears in the topic header when a
shell is running or the gateway is resuming the session after exit.

Select the indicator to open **Processes** in the session inspector. The list
shows the command or its summary, its status, and the elapsed time. Select a
process to open its terminal tab and read the output. Select **Stop** to
terminate that process.

Desktop and Mobile receive `process_state` events over WebSocket. The apps refresh
the process list through HTTP when you attach to a topic, reconnect, or return
to the app. The output tail loads on demand. **Stop** sends the WebSocket action
`process.terminate`. See the [session process routes](./websocket.md#session-process-http-api)
and the [WebSocket action](./websocket.md#terminate-a-managed-process).

## Temporary Chats

Use a temporary chat for a conversation that should not be added to Kohaku's
topic history or long-term memory:

1. Select **New topic**.
2. Select the **Temporary chat** control in the page header.
3. Send the first message.

You can keep more than one temporary chat open and switch between them under
**Temporary chats** in the sidebar while the current WebUI connection remains
open. Reloading or closing the page, restarting the gateway, or losing the
WebSocket connection ends all of them. They cannot be recovered afterward.

Temporary does not mean consequence-free. Requests still go to the configured
model provider, and tools can still change files, run commands, or affect
external services. Temporary chats always use the default workspace in Sandbox
mode; the **Working in** control and **Full access** option are
unavailable. Commands
and tools that create durable goals, automations, or subagent work are also
unavailable. Use a regular topic when you need reusable context, scheduled work,
or a result you must retain.

## Folders, projects, and access

Every regular topic shows **Working in** with its current folder and access
status. Selecting a folder in **Working in** makes that workspace writable in
Sandbox; **Settings → Folders** adds extra writable roots or explicit read-only
overrides (which take precedence over the workspace). Choose **Agent home** to
return to the configured agent workspace, or enter an absolute path or use
**Browse…** to focus the same conversation on a different folder. A folder
change keeps the conversation, history, memory, and runtime in place. The
operating-system folder chooser may be unavailable; manual path entry remains
available. Temporary chats do not offer folder management.

The selected folder supplies project context and the working location for the
current topic. The configured agent home continues to supply instance identity,
skills, and memory. Switching focus does not move runtime state or copy a
conversation into a new topic.

Open **Settings → Folders** to manage everything in one list, or use **Add
folder** to add any existing directory. Git is optional; a plain folder works
the same way. Each row shows:

- The folder's name, path, and a short purpose for the agent.
- Its **Sandbox access**: **Inherit/default**, **Read-only**, or **Read and
  write**. Rows also show where that access comes from: this folder, a saved
  ancestor, or the default read-only policy.
- Whether the folder is included in the **Agent map**.

The list nests each saved folder beneath its nearest saved ancestor and keeps
unrelated locations as independent roots; it never scans or lists folders you
did not add. Map visibility is navigation metadata only. It does not grant
access, and a mapped folder with default read-only access stays read-only.
Removing a shortcut changes the map, not the parent grant; revoking an explicit
grant shows the access that remains.

Commands follow the folder's effective access. There is no separate command
checkbox: a read-only folder cannot be written to or built in, and a read/write
folder can run normal Bash, Git, Node, Python, and package-manager work. Sandbox
commands need Bubblewrap on the machine; without it the mode reports that
requirement instead of silently falling back to Full access.

Remembered folders can also carry knowledge associations and Git synchronization
settings, still under **Knowledge and Git sync** in the same form. Adding a
navigation entry does not create a checkout or change the current topic.
**Discover** scans only a readable folder you choose; review candidates before
remembering them.

If a normal local topic pauses because a requested folder is not accessible,
the **Folder access needed** card keeps the original task in that conversation.
You can select an already allowed project or review a folder path. A known
directory may be prefilled; an unknown target starts empty, and a blocked file
requires you to choose its containing folder explicitly. New access starts at
**Read only**. Choose **Always** and **Save access and use folder** to save the
folder and access for regular topics in this Kohaku instance. Choose **Once**
and **Allow once and use folder** to give only the original paused task the
selected folder capabilities. Once access is not saved, does not add a folder to
management, and does not change the instance's saved grants. The task may
request another folder later; each request needs its own review.

When the agent proposes a folder to remember, the same card shows the path,
purpose, current access, requested access, and whether it would join the Agent
map. Confirming saves the folder metadata and the chosen access as one action;
declining changes neither. If the metadata saves but the access does not, the
card reports that partial result and can retry the same request.

The card never retries the paused task automatically. After the folder has been
checked and the card says it is ready, choose **Continue task** to resume that
work in the same conversation. You can cancel the task or review another folder
instead. A new message or a changed working folder can make an old request
outdated, so refresh the task status before acting when asked. Remote and
temporary chats do not offer this local recovery flow. Once access ends when the
original task finishes or is cancelled; it does not carry over to a later task.
Kohaku also waits for commands started with that access to finish before it
confirms that access has ended. If it cannot verify that a command tree has
stopped, the access change remains pending rather than being treated as
complete.

Regular local topics start in **Sandbox**. Sandbox allows ordinary reads under
your operating-system account and runs normal commands, while writes are limited
to the user-selected **Working in** workspace, the agent home, extra saved
read/write folders from **Settings → Folders**, and private temporary or cache
storage. An explicit read-only folder overrides a writable parent or the active
workspace. This boundary applies from the first message, before any folder has
been saved. **Full
access** is a separate, chat-specific choice; it lets that topic read and change
files and run commands beyond those limits, subject to your operating-system
account permissions. Kohaku asks for confirmation before enabling it. You can
choose Full while composing a new topic: Kohaku creates that topic and enables
Full before the first message runs. Otherwise new topics start in Sandbox. Full
is available only when whole-process supervision is available and no explicit
command sandbox is configured; if it cannot be enabled, the topic remains in
Sandbox and the draft is not sent. Other topics remain in Sandbox.
Returning to Sandbox fences new work immediately;
Kohaku confirms the change only after previously started command trees are
verified stopped. If work is still running or cannot be verified, the topic
shows that Full access is ending and keeps the change pending. Restarting
Kohaku does not renew Full access.

Folder and Full-mode controls are available only from a trusted local WebUI
connection. Remote connections may still show the active folder's effective
status while hiding folder and Full controls, and file preview stays inside the
focused folder. Managed mode does not expose browser, device, or desktop actions
as confined tools. Older clients' **Full access** preference cannot bypass
server-managed folder access; legacy gateways keep their existing access
controls.

## Composer

The composer supports plain messages, image attachments, voice input when
transcription is configured, slash commands, and `@` mentions for installed Apps,
MCP presets, or persisted topics. Topics have short, pronounceable handles such as
`@luma`; titles are display text rather than addresses. Select a topic
from the menu, or drag it from the sidebar, to attach its structured reference.
Typing the same text without selecting it remains plain text.

The agent can inspect an attached topic with `read_session` and discover other
persisted topics with `list_sessions`. Attaching a topic gives the agent a
reference to read. It does not forward your message. The default foreground
tool set excludes `send_session_message`.
The model badge shows the current model or preset and links to model settings when
setup is incomplete.

For image generation, configure an image provider first and then use the WebUI
image mode from the composer. See [`image-generation.md`](./image-generation.md)
for provider setup and output behavior.

## Channels

Open **Settings → Channels** to connect chat apps without assembling JSON by hand. Search for a platform, open its setup panel, and follow the fields or QR flow shown for that channel. The guided setup can:

- install missing optional channel support when the WebUI is running locally;
- collect platform credentials while preserving previously saved values;
- handle supported QR-based login flows;
- validate the connection and show actionable setup errors;
- tell you when the gateway needs to restart.

The platform itself may still require you to create a bot, enable event permissions, copy a token, or configure a webhook. Use [`chat-apps.md`](./chat-apps.md) for those platform-side prerequisites and for manual JSON/reference options.

Test a new channel with a private DM. When a supported channel sends a pairing code, the WebUI surfaces the pending request so you can approve the sender. Keep access narrow; do not use a wildcard allowlist unless public access is intentional.

## Apps

Open Apps from the sidebar to review and manage installable capabilities. The
default **Ready** view shows only capabilities that can be used immediately:

- **Agent Plugins** are local packages that can bundle skills, MCP servers, or
  both. A package under `<workspace>/plugins/` is installed but remains inactive
  until you enable it in Apps.
- **CLI Apps** are local command-line adapters that Kohaku runs on your
  machine. Their installer manages the executable and exposes its adapter
  through the same plugin activation model. Installing an adapter does not
  modify the native desktop or web app it connects to.
- **MCP** lists Model Context Protocol servers. Presets provide known
  configurations, and the **Add MCP server** panel accepts stdio, HTTP, and SSE
  servers. Custom HTTP/SSE servers can use no authentication, OAuth, or request
  headers. After saving an OAuth server, choose **Connect** to open its sign-in
  page. Presets such as Xmind, Notion, and Linear already use OAuth. HTTPS and
  localhost WebUIs return automatically; a remote plain-HTTP WebUI shows one
  field for pasting the complete localhost callback URL.

Apps intentionally does not list Kohaku runtime support packages such as
`api` or `bedrock`. Those packages enable providers, servers, or channels; they
are not tools that can be attached to a turn with `@`. Manage them from
**System**, **Models**, or **Web**. PDF and common Office document readers are
included in Kohaku and activate automatically when a file is attached. The
equivalent CLI for optional integrations remains `kohaku plugins`. See
[`cli-reference.md`](./cli-reference.md#optional-features).
That command manages Kohaku runtime extras, not Agent Plugin packages.

Some MCP presets connect to hosted keyless endpoints. For example, the Firecrawl
preset uses Firecrawl's hosted MCP endpoint for search, scrape, crawl, and
extraction tools without requiring an API key. This does not replace Kohaku's
built-in web search provider; mention the Firecrawl MCP preset with `@` when a
turn needs Firecrawl's richer web data tools.

The Parallel Search preset connects to the free, anonymous Parallel Search MCP
endpoint and exposes `web_search` and `web_fetch` without requiring an API key.
It is an optional integration and does not replace Kohaku's built-in web search
provider; mention `@parallel-search` when a turn should use it.

After a CLI App or MCP server is available, mention it from the composer with
`@` to attach that tool to the next message. Plugin-provided skills participate
in normal skill discovery and can be invoked with `$skill-name`.

## Skills

Open **Skills → Installed** to review built-in and workspace-provided skills.
You can search and filter them, inspect their instructions and setup
requirements, enable or disable them, and delete workspace skills you no longer
want.

Open **Skills → Discover** to browse or search skills from skills.sh and
SkillHub. A marketplace skill is copied into the active agent workspace after
you confirm the installation. skills.sh installation requires Node.js with
`npx`; SkillHub installation does not.

Marketplace skills are third-party instructions and may include executable
scripts. Review the source and instructions before installing one, and enable
only skills you trust with the same files, tools, and credentials available to
your agent.

## Automations

Automations are agent turns that run later. The current gateway supports
explicitly enabled fresh-turn scheduling with qualified Telegram receipt
delivery, plus opt-in local triggers bound to chat sessions. Session-bound
scheduled execution and WebSocket scheduled delivery are unavailable.

For the full automation model, creation flow, trigger CLI usage, and delivery
semantics, see [`automations.md`](./automations.md).

There are two user-facing automation types:

- Scheduled automations, created by the agent's cron tool, run at a time,
  interval, or cron expression when `gateway.cron.enabled` is true.
- Local triggers, created with `/trigger <name>`, run when you call a local
  command such as `kohaku trigger trg_8K4P2Q9X "Review PR #4502"` and the
  gateway has `localTriggers: true`.

Use the [Processes inspector](#managed-background-processes) to follow a
managed shell started in a topic. Set `gateway.processContinuations` to `true`
in `config.json` to allow a process to resume its session on exit when the
agent requests it with `notify_on_exit`.

Periodic Heartbeat and Dream are inactive in the standard gateway.
Use `/dream` for manual memory consolidation.

Use the Automations view to:

- Filter by all, active, paused, needs-attention, or system jobs.
- Search by task name, message, trigger command, linked topic, schedule, or status.
- Sort by next run, last run, updated time, or name.
- Run supported scheduled automations now; unavailable actions show a reason.
- Pause or resume, rename, or delete user-created automations.
- Copy the CLI command for local triggers.
- Inspect protected system automations without changing them.

Search accepts plain text and field filters such as `name:backup`,
`chat:WeChat`, `schedule:09:30`, `cron:"0 23 * * *"`, `trigger`, and
`status:paused`.

An automation without a linked topic cannot be enabled or run from the WebUI,
because Kohaku would not know where to deliver the scheduled turn. Recreate it
from the target topic or channel so the automation has complete context.

Local triggers do not have a WebUI "Run now" action because each run needs a
message. Use the copied `kohaku trigger ...` command and replace `"message"`
with the content that should be delivered.

## Settings

Settings is the control surface for browser-local and gateway-backed
runtime configuration. Use it to review or adjust model presets, providers,
image generation, voice transcription, web tools, chat channels, Apps,
Automations, Skills, runtime identity, and advanced safety controls.

Some settings take effect immediately. Runtime settings that affect the gateway
or agent process may require a restart; the WebUI shows that requirement next to
the relevant control.

Browser-only display preferences, such as file edit display mode, take effect
immediately for the current browser and do not change gateway configuration.

## LAN Access

To open the WebUI from another device on the same network, bind the WebSocket
channel to all interfaces and set a token or token issue secret:

```json
{
  "channels": {
    "websocket": {
      "host": "0.0.0.0",
      "port": 8765,
      "tokenIssueSecret": "your-secret-here"
    }
  }
}
```

The gateway refuses to start with `host` set to `"0.0.0.0"` unless `token` or
`tokenIssueSecret` is configured. After the gateway starts, open
`http://<your-ip>:8765` from the other device and enter the secret in the login
form.

Plain HTTP is enough for basic WebUI access, but browsers expose microphone
capture only in secure contexts. Voice input works on same-machine localhost;
from another device, serve the WebUI over HTTPS with a certificate that device
trusts. Configure [`sslCertfile` and `sslKeyfile`](./websocket.md#tlsssl) on the
WebSocket channel and open `https://<your-host>:8765`, or terminate HTTPS at a
reverse proxy and use that proxy's HTTPS URL.

Remote WebUI clients with a valid token can view and use Apps and installed
skills. Actions that install missing Kohaku support packages or third-party
marketplace skills are blocked by default. To let trusted remote administrators
perform those installations through the WebUI, opt in explicitly:

```json
{
  "tools": {
    "webuiAllowRemotePackageInstall": true
  }
}
```

Use this only for a private deployment where every authenticated WebUI user is
trusted to change Kohaku's Python environment and install workspace skill
instructions or scripts. If you publish the WebUI through Nginx, Caddy,
Cloudflare Tunnel, or a similar service, treat it as remote access and leave
package and skill installs disabled unless that is intentional.

Optional feature installs use pip's configured package index, including
`PIP_INDEX_URL`. skills.sh marketplace installs use `npx` instead.

Leave remote package installs disabled when the WebUI is exposed beyond a
private, trusted network.

## Troubleshooting

If the page does not open, check these in order:

1. `kohaku agent -m "Hello!"` works in the same Python environment.
2. `~/.kohaku/config.json` does not explicitly set `channels.websocket.enabled` to `false`.
3. `kohaku gateway` is still running.
4. You are opening port `8765`, not the gateway health port.
5. LAN access uses `host: "0.0.0.0"` and a token or token issue secret.

If voice input asks for a secure connection, use HTTPS with a certificate the
device trusts. Browsers do not expose microphone capture to
`http://<your-ip>` origins.

For detailed diagnostics, see
[`troubleshooting.md#webui-problems`](./troubleshooting.md#webui-problems).
For frontend development, see [`../webui/README.md`](../webui/README.md).
