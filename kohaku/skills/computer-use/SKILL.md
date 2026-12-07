---
name: computer-use
description: Operate desktop apps in the background with the computer_use tool. Covers window leases, @eN element refs, reading effect/escalation, and when foreground delivery is allowed.
metadata: {"nanobot":{"emoji":"🖥️","requires":{"tools":["computer_use"]}}}
---

# Computer Use

`computer_use` drives app windows **in the background**: the user's cursor, focus and
Space stay where they are whenever the OS allows it. It works on one window at a time,
uses element refs, and reports results honestly.

`computer_use` is the standard tool for operating apps. `human_input` is a different tool,
for scheduled (cron) routines that need real foreground mouse/keyboard input. Don't use it
for general computer use, and don't mix the two.

## The loop

1. `list_windows` (optional `app` filter) → pick a `window_id`. Or `open_app` → `window_ids`.
2. `acquire` the window. Only one session can hold a window at a time.
3. `observe` → screenshot + `elements` with refs like `@e12`.
4. `act` on a ref, e.g. `{"action":"act","window_id":…,"kind":"click","target":"@e12"}`.
5. Read `effect`, then `observe` again (or pass `observe_after: true`).
6. `release` the window when the task is done.

## Refs go stale

- Refs come from the **latest** snapshot of that window only.
- Any new `observe`, `act` with `observe_after`, or `wait_for` replaces them. Older refs
  return `stale_ref`, and the fix is to `observe` again.

## Prefer elements over pixels and raw keys

- Use `target: "@eN"` rather than `x`/`y`. Coordinates are in the pixels of the image you
  were shown, and you should only use them when no element fits.
- To enter text into a field, use `kind: "set_value"` on its ref, not `type` or `key`.
- Raw background keys (`type`, `key`, `hotkey`) go to the whole app. Apps with several
  windows may refuse them, so use `set_value` or `menu` (e.g. `path: ["File","Save"]`).

## Reading the result

`act` returns cua's verdict unchanged: `effect`, `route`, `code`, `escalation`, `summary`, `hint`.

| `effect` | What to do |
|---|---|
| `confirmed` | Done. Continue. |
| `unverifiable` | Not a failure and not a success. `observe` and check before anything else. |
| `suspected_noop` / `partial` | `observe`; try a different element or route. |
| `refused` | Nothing was sent. Read `code` and `escalation`. |

- **Never repeat an action blindly.** It could click or submit twice.
- `escalation.target == "pixel"`: try `x`/`y` from the latest image.
- **Foreground** (`delivery: "foreground"`) takes over the user's screen briefly. Use it
  only after a real signal, i.e. `escalation.target == "foreground"` or code
  `background_unavailable`. If it returns `foreground_unavailable` or `foreground_busy`,
  stop and tell the user (or retry `foreground_busy` later).

## Errors

| Code | Meaning / action |
|---|---|
| `window_busy` | Another session holds it (`held_by`). Pick another window or wait. |
| `not_leased` | `acquire` first. |
| `user_active` | The user is working in that window. Wait, then retry. |
| `stale_ref` | `observe` again. |
| `stopped` | The user pressed Stop. End the task and say so. Don't restart on your own. |
| `protected_target` | Kohaku itself or an OS password/permission dialog. Stop and tell the user. |
| `permission_required` | An OS permission is missing. The message names the app and the fix; pass it to the user. |
| `unavailable` | Extra not installed or worker failed. Tell the user (`pip install 'kohaku[computer-use]'`). |
| `window_id_not_found` | The window closed. Its lease is gone. `list_windows` again. |

## Permissions and missing screenshots

- `status` returns `accessibility`, `screen_recording`, `permission_owner` (the app the OS
  credits) and `hints`. Call it when `observe` comes back without an image or a call returns
  `permission_required`.
- No screenshot but elements present: the `note` says why. Keep working with element refs and
  tell the user the fix from the note once. Don't loop on `observe` waiting for the image.
- Granting a permission only takes effect after the user fully quits and reopens Kohaku.

## Platform notes

- **macOS:** grant Accessibility and Screen Recording to **Kohaku** once, then relaunch it.
- **Fedora KDE (Wayland):** one-time setup with the cua-driver binary from the wheel:
  `cua-driver kwin-capture on`. Native Wayland apps work through element actions. Raw
  input to them returns `background_unavailable`; use element refs instead. XWayland apps
  also accept pixel input.
