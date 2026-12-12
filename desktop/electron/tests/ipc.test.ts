import { describe, expect, it, vi } from "vitest";
import type { DesktopController, Snapshot } from "../src/main/controller-api";
import {
  createCommandHandlers,
  pushState,
  registerIpc,
  type IpcDependencies,
} from "../src/main/ipc";
import { SETUP_COMMANDS, type CommandReply } from "../src/shared/commands";

const setup = { senderFrame: { url: "kohaku-setup://app/index.html" } };
const gateway = { senderFrame: { url: "http://127.0.0.1:8765/#/" } };

const idle: Snapshot = {
  state: "setup",
  code: "setup_required",
  selected_config: null,
  selected_interpreter: null,
  selected_workspace: null,
  setup_defaults: null,
  effective_workspace: null,
  tray_available: false,
  selection_locked: false,
  admission_pending: false,
  admission_unknown: false,
  stop_unconfirmed: false,
  retry_allowed: false,
};

function dependencies() {
  const current = async (): Promise<Snapshot> => ({ ...idle });
  const controller = {
    snapshot: vi.fn((): Snapshot => ({ ...idle })),
    select: vi.fn(current),
    retry: vi.fn(current),
    openChat: vi.fn(current),
    changeSelection: vi.fn(current),
    quit: vi.fn(current),
    subscribe: vi.fn((_listener: (snapshot: Snapshot) => void) => () => {}),
  } satisfies DesktopController;
  const showOpenDialog = vi.fn<IpcDependencies["showOpenDialog"]>(async () => ({
    canceled: false,
    filePaths: ["/picked"],
  }));
  return { controller, showOpenDialog };
}

const args = {
  kind: "config",
  configPath: "/c.json",
  interpreterPath: "/bin/python",
  workspace: null,
};

describe("ipc sender check", () => {
  it("rejects every command from a non-setup sender without side effects", async () => {
    const deps = dependencies();
    const handlers = createCommandHandlers(deps);
    for (const command of SETUP_COMMANDS) {
      for (const event of [gateway, { senderFrame: null }, {}]) {
        await expect(handlers[command](event, args), command).rejects.toBe("desktop_unavailable");
      }
    }
    for (const mock of [...Object.values(deps.controller), deps.showOpenDialog]) {
      expect(mock).not.toHaveBeenCalled();
    }
  });

  it("allows every command from the setup page", async () => {
    const handlers = createCommandHandlers(dependencies());
    for (const command of SETUP_COMMANDS) {
      await expect(handlers[command](setup, args), command).resolves.toBeDefined();
    }
  });

  it("registers every command and replies with string codes", async () => {
    const deps = dependencies();
    const listeners = new Map<
      string,
      (event: typeof setup, args?: unknown) => Promise<CommandReply>
    >();
    registerIpc({ handle: (channel, listener) => void listeners.set(channel, listener) }, deps);
    expect([...listeners.keys()]).toEqual([...SETUP_COMMANDS]);

    for (const listener of listeners.values()) {
      expect(await listener(gateway, args)).toEqual({ ok: false, error: "desktop_unavailable" });
    }

    deps.controller.retry.mockRejectedValueOnce("adapter_timeout");
    expect(await listeners.get("retry_backend")!(setup)).toEqual({
      ok: false,
      error: "adapter_timeout",
    });
    deps.controller.retry.mockRejectedValueOnce(new Error("/private/detail"));
    expect(await listeners.get("retry_backend")!(setup)).toEqual({
      ok: false,
      error: "desktop_unavailable",
    });
  });
});

describe("commands", () => {
  it("passes the selection to the controller in snake_case", async () => {
    const deps = dependencies();
    const { select_backend } = createCommandHandlers(deps);
    await select_backend(setup, { ...args, workspace: "/w" });
    expect(deps.controller.select).toHaveBeenCalledWith({
      config_path: "/c.json",
      interpreter_path: "/bin/python",
      workspace: "/w",
    });
    await expect(select_backend(setup, { configPath: "/c.json" })).rejects.toBe(
      "selection_invalid",
    );
  });

  it("opens the matching path picker", async () => {
    const deps = dependencies();
    const { choose_path } = createCommandHandlers(deps);
    for (const [kind, title, property] of [
      ["config", "Select Kohaku config", "openFile"],
      ["python", "Select Python interpreter", "openFile"],
      ["workspace", "Select workspace", "openDirectory"],
    ]) {
      expect(await choose_path(setup, { kind })).toBe("/picked");
      const options = deps.showOpenDialog.mock.lastCall![0];
      expect(options.title).toBe(title);
      expect(options.properties).toEqual([property]);
      expect(options.filters).toEqual(
        kind === "config" ? [{ name: "JSON configuration", extensions: ["json"] }] : undefined,
      );
    }
    deps.showOpenDialog.mockResolvedValueOnce({ canceled: true, filePaths: [] });
    expect(await choose_path(setup, { kind: "config" })).toBeNull();
    for (const bad of [{ kind: "other" }, {}, undefined]) {
      await expect(choose_path(setup, bad)).rejects.toBe("selection_invalid");
    }
  });

  it("quits through the controller", async () => {
    const deps = dependencies();
    await createCommandHandlers(deps).quit_desktop(setup);
    expect(deps.controller.quit).toHaveBeenCalledOnce();
  });
});

describe("state push", () => {
  it("sends snapshots to the setup page only", () => {
    let emit: (snapshot: Snapshot) => void = () => {};
    const { controller } = dependencies();
    controller.subscribe.mockImplementation((listener) => {
      emit = listener;
      return () => {};
    });
    let url = "kohaku-setup://app/index.html";
    const target = { isDestroyed: () => false, getURL: () => url, send: vi.fn() };
    pushState(controller, target);

    const snapshot = controller.snapshot();
    emit(snapshot);
    expect(target.send).toHaveBeenCalledWith("desktop-state", snapshot);

    url = "http://127.0.0.1:8765/";
    emit(snapshot);
    expect(target.send).toHaveBeenCalledOnce();
  });
});
