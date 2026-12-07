# computer_use acceptance checklist

Run before merging changes to `kohaku/computer_use/`, the tool, or the Live View panel, and
after bumping the `cua-driver` pin. Record results (date, OS version, cua version) in the PR.

## Automated (real desktop)

macOS, run from a shell whose process chain is Kohaku.app (for example the Kohaku chat
`exec` tool), with the `computer-use` extra importable:

```
KOHAKU_CU_LIVE=1 python -m pytest tests/computer_use/live -v -rs
```

Expected: all pass. `test_s1_permissions_attributed_to_kohaku` skips outside Kohaku.app's
process chain; `test_protected_target_refused` skips when no Kohaku window is listed.

## Manual, macOS

- [ ] `computer_use` `status` reports `accessibility: true`, `screen_recording: true` and
      `permission_owner: org.kohaku.desktop`.
- [ ] TextEdit, Finder, Safari, Chrome and one Electron app driven in the background while
      the user types in another app; cursor and focus never move.
- [ ] Two chat sessions in two different apps at once; a session asking for a held window
      gets `window_busy`.
- [ ] Live View panel in the desktop app shows both sessions' tiles; Stop ends a session
      within 1 s; Stop all ends every session.
- [ ] Bringing a held window to the front pauses that lease (`user_active`) and it resumes
      about 2 s after leaving it.
- [ ] With Screen Recording removed, `observe` still returns elements and its `note` names
      Kohaku and the System Settings fix.
- [ ] The `human_input` cron job still runs unchanged with `computer_use` enabled.

## Manual, Fedora KDE Plasma 6 (Wayland)

- [ ] `cua-driver kwin-capture on` done once (binary from the installed wheel).
- [ ] Dolphin and Kate (Qt) and one GTK app driven through element actions.
- [ ] An XWayland app accepts pixel clicks.
- [ ] Raw input to a native Wayland app returns `background_unavailable` cleanly.
- [ ] Live View and Stop as on macOS.
## macOS permission troubleshooting

If macOS keeps asking for Screen Recording after you granted it:

1. Check the log for a stale grant:
   `log show --last 10m --predicate 'process == "tccd"' | grep "Failed to match existing code requirement"`.
   A hit for `org.kohaku.desktop` means the stored grant was recorded against a different build
   (typically an ad-hoc-signed copy), so toggling the switch cannot fix it.
2. List every copy of the app that LaunchServices knows under the bundle id, and check each one with
   `codesign -dr - <app>`. Only copies whose designated requirement names the Apple Development
   certificate are fine; an ad-hoc copy (`designated => cdhash H"..."`) must go. Unregister it with
   `lsregister -u <path>` (this removes the registration, not the files).
3. Clear the bad row: `tccutil reset ScreenCapture org.kohaku.desktop`.
4. Quit Kohaku, reopen `~/Applications/Kohaku.app`, let the app ask itself (call `computer_use`
   `status`), then allow it in System Settings and relaunch once more.
