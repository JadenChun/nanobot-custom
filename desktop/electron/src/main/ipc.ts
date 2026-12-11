// IPC handlers for the setup page. This sender check replaces the Tauri `setup-only`
// capability: no other page may call these.
import { SETUP_COMMANDS, STATE_CHANNEL, type CommandReply, type SetupCommand } from "../shared/commands";
import type { DesktopController, Snapshot } from "./controller-api";
import { isSetupUrl } from "./setup-scheme";

export type PathDialogOptions = {
  title: string;
  message: string;
  properties: Array<"openFile" | "openDirectory">;
  filters?: Array<{ name: string; extensions: string[] }>;
};

export type IpcDependencies = {
  controller: DesktopController;
  showOpenDialog: (
    options: PathDialogOptions,
  ) => Promise<{ canceled: boolean; filePaths: string[] }>;
};

type SenderEvent = { senderFrame?: { url: string } | null };

export type IpcMainLike = {
  handle: (
    channel: string,
    listener: (event: SenderEvent, args?: unknown) => Promise<CommandReply>,
  ) => void;
};

export type StateTarget = {
  isDestroyed: () => boolean;
  getURL: () => string;
  send: (channel: string, snapshot: Snapshot) => void;
};

function pathDialogOptions(kind: unknown): PathDialogOptions {
  const options = (title: string, property: "openFile" | "openDirectory") => ({
    title,
    // macOS does not draw the title of an open panel, but it does draw the message.
    message: title,
    properties: [property],
  });
  switch (kind) {
    case "config":
      return {
        ...options("Select Kohaku config", "openFile"),
        filters: [{ name: "JSON configuration", extensions: ["json"] }],
      };
    case "python":
      return options("Select Python interpreter", "openFile");
    case "workspace":
      return options("Select workspace", "openDirectory");
    default:
      throw "selection_invalid";
  }
}

function asRecord(args: unknown): Record<string, unknown> {
  return typeof args === "object" && args !== null ? (args as Record<string, unknown>) : {};
}

/** Command implementations. Failures are thrown as plain string codes, like Tauri's. */
export function createCommandHandlers({
  controller,
  showOpenDialog,
}: IpcDependencies): Record<SetupCommand, (event: SenderEvent, args?: unknown) => Promise<unknown>> {
  const commands: Record<SetupCommand, (args: Record<string, unknown>) => Promise<unknown>> = {
    desktop_state: async () => controller.snapshot(),
    choose_path: async ({ kind }) => {
      const result = await showOpenDialog(pathDialogOptions(kind));
      return result.canceled ? null : (result.filePaths[0] ?? null);
    },
    select_backend: async ({ configPath, interpreterPath, workspace }) => {
      if (
        typeof configPath !== "string" ||
        typeof interpreterPath !== "string" ||
        (workspace != null && typeof workspace !== "string")
      ) {
        throw "selection_invalid";
      }
      return controller.select({
        config_path: configPath,
        interpreter_path: interpreterPath,
        workspace: workspace ?? null,
      });
    },
    retry_backend: () => controller.retry(),
    open_chat: () => controller.openChat(),
    change_selection: () => controller.changeSelection(),
    quit_desktop: () => controller.quit(),
  };

  return Object.fromEntries(
    SETUP_COMMANDS.map((command) => [
      command,
      async (event: SenderEvent, args?: unknown) => {
        if (!isSetupUrl(event.senderFrame?.url)) throw "desktop_unavailable";
        return commands[command](asRecord(args));
      },
    ]),
  ) as Record<SetupCommand, (event: SenderEvent, args?: unknown) => Promise<unknown>>;
}

export function registerIpc(ipcMain: IpcMainLike, dependencies: IpcDependencies): void {
  const handlers = createCommandHandlers(dependencies);
  for (const command of SETUP_COMMANDS) {
    ipcMain.handle(command, async (event, args) => {
      try {
        return { ok: true, value: await handlers[command](event, args) };
      } catch (error) {
        return { ok: false, error: typeof error === "string" ? error : "desktop_unavailable" };
      }
    });
  }
}

/** Sends controller snapshots to the window, but only while it shows the setup page. */
export function pushState(controller: DesktopController, target: StateTarget): () => void {
  return controller.subscribe((snapshot) => {
    if (!target.isDestroyed() && isSetupUrl(target.getURL())) {
      target.send(STATE_CHANNEL, snapshot);
    }
  });
}
