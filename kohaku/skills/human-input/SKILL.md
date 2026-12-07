---
name: human-input
description: Human-style foreground mouse/keyboard input for scheduled cron routines; general computer use is computer_use.
metadata: {"nanobot":{"emoji":"⌨️","requires":{"tools":["human_input"]}}}
---

# human-input

Type and click on the real, foreground desktop the way a person sitting at the
machine would, from Python — no AX tree, no daemon, no session. Every call is one
OS-level event (CGEvent on macOS, planned for Windows/Linux). Pair with `screenshot`
to see what you're doing. (This tool was called `desktop_use` before it was renamed.)

**Scope.** `human_input` exists for scheduled (cron) routines that must look like genuine
user activity (for example an app-rotation job). For everything else, operate apps with
the `computer_use` tool, which works on windows in the background without taking over
the user's cursor or keyboard.

## When to use

Use `human_input` in a cron routine that needs raw, pixel-precise foreground input
and nothing more than Accessibility + Screen Recording permissions.

## Enable

In your Kohaku config (`~/.nanobot/config.json`):

```json
{
  "tools": {
    "humanInput": { "enabled": true }
  }
}
```

The old `desktopUse` key is still read, but new configs should use `humanInput`.

Install the macOS backend extras once:

```bash
pip install '.[desktop]'
```

Then in **System Settings -> Privacy & Security**, grant your terminal (or
the Python binary) both **Accessibility** and **Screen Recording**.

## Action vocabulary

| Action | Required args | Notes |
|---|---|---|
| `info` | — | Returns native screen size + cursor pos. Call first. |
| `screenshot` | — | Captures screen, returns inline image + scaled size. |
| `cursor_position` | — | Returns current cursor in scaled coords. |
| `mouse_move` | `coordinate=[x,y]` | Move only, no click. |
| `left_click` / `right_click` / `middle_click` / `double_click` | `coordinate=[x,y]` (optional) | If coord omitted, clicks at current cursor. |
| `left_click_drag` | `start_coordinate=[x,y]`, `coordinate=[x,y]` | Press, drag, release. |
| `scroll` | `scroll_direction`, `scroll_amount` (1-100), `coordinate` (optional) | Wheel notches. |
| `type` | `text` | Unicode injection — works for any character. |
| `key` | `text="Cmd+Shift+S"` | Modifiers: `Cmd`, `Ctrl`, `Alt`/`Opt`, `Shift`, `Fn`. |
| `hold_key` | `text`, `duration` (sec, <=10) | |
| `wait` | `duration` (sec, <=30) | |

## Coordinate space

Coordinates are in the **scaled screenshot space** the tool returns, not
native screen pixels. The tool downscales to one of XGA / WXGA / FWXGA so
the model sees screenshots at a familiar size. The wrapper converts back
to native pixels before dispatching OS events.

If you ever need native coords (e.g. for window-management debugging), set
`scaling_enabled: false` in the config block.

## Typical loop

```
1. info                               -> learn screen size
2. screenshot                         -> see desktop
3. mouse_move coordinate=[420, 300]   -> hover button (visible cursor travel)
4. left_click                         -> click at current pos
5. screenshot                         -> verify result
6. type text="hello"                  -> type into focused field
7. key text="Cmd+S"                   -> save
```

## Failure modes

- *"CGWindowListCreateImage returned None"* — Screen Recording permission
  not granted to the binary that's running nanobot.
- *"unknown key: …"* — Unrecognized key name in a chord; use a single
  character or a name from the table in `human_input.py::_VK`.
- Clicks that "do nothing" — Accessibility permission not granted; events
  are posted but the OS drops them silently.
