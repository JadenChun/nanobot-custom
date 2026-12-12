// The setup-page IPC surface, shared by the main process and the setup preload.

export const SETUP_COMMANDS = [
  "desktop_state",
  "choose_path",
  "select_backend",
  "retry_backend",
  "open_chat",
  "change_selection",
  "quit_desktop",
] as const;

export type SetupCommand = (typeof SETUP_COMMANDS)[number];

/** Main-to-renderer channel carrying controller snapshots. */
export const STATE_CHANNEL = "desktop-state";

/**
 * Electron rewraps errors thrown by `ipcMain.handle` into an `Error` with a prefixed
 * message, so replies carry the string code explicitly.
 */
export type CommandReply = { ok: true; value: unknown } | { ok: false; error: string };

export function isSetupCommand(command: unknown): command is SetupCommand {
  return (SETUP_COMMANDS as readonly unknown[]).includes(command);
}
