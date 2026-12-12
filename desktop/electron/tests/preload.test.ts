import { describe, expect, it, vi } from "vitest";
import { SETUP_PAGE_URL } from "../src/main/setup-scheme";
import { preloadBridge, SETUP_ORIGIN } from "../src/preload/bridge-origin";
import { createSetupBridge } from "../src/preload/setup-bridge";
import { isSetupCommand, SETUP_COMMANDS } from "../src/shared/commands";

describe("setup preload bridge", () => {
  it("whitelists exactly the setup commands", () => {
    expect([...SETUP_COMMANDS]).toEqual([
      "desktop_state",
      "choose_path",
      "select_backend",
      "retry_backend",
      "open_chat",
      "change_selection",
      "quit_desktop",
    ]);
    for (const command of SETUP_COMMANDS) expect(isSetupCommand(command)).toBe(true);
    for (const command of ["desktop-state", "toString", "__proto__", "", undefined]) {
      expect(isSetupCommand(command)).toBe(false);
    }
  });

  it("forwards allowed commands and unwraps replies", async () => {
    const invoke = vi.fn(async (): Promise<unknown> => ({ ok: true, value: 7 }));
    const bridge = createSetupBridge({ invoke, on: vi.fn() });
    await expect(bridge.invoke("choose_path", { kind: "config" })).resolves.toBe(7);
    expect(invoke).toHaveBeenCalledWith("choose_path", { kind: "config" });

    invoke.mockResolvedValueOnce({ ok: false, error: "selection_invalid" });
    await expect(bridge.invoke("choose_path")).rejects.toBe("selection_invalid");
  });

  it("never sends other channels", async () => {
    const invoke = vi.fn();
    const bridge = createSetupBridge({ invoke, on: vi.fn() });
    await expect(bridge.invoke("shell_exec")).rejects.toBe("desktop_unavailable");
    expect(invoke).not.toHaveBeenCalled();
  });

  it("passes pushed snapshots without the IPC event", () => {
    const on = vi.fn();
    const callback = vi.fn();
    createSetupBridge({ invoke: vi.fn(), on }).onState(callback);
    const [channel, listener] = on.mock.calls[0]!;
    expect(channel).toBe("desktop-state");
    listener({ sender: "event" }, { state: "setup" });
    expect(callback).toHaveBeenCalledExactlyOnceWith({ state: "setup" });
  });
});

describe("preload bridge selection", () => {
  it("gives the setup bridge to the setup origin only", () => {
    expect(SETUP_PAGE_URL.startsWith(`${SETUP_ORIGIN}/`)).toBe(true);
    expect(preloadBridge(SETUP_ORIGIN)).toBe("setup");
    for (const origin of [
      "kohaku-setup://evil",
      "kohaku-setup://app.evil",
      "kohaku-setup://app:1",
      "kohaku-setup://app/",
      "tauri://localhost",
    ]) {
      expect(preloadBridge(origin), origin).toBeNull();
    }
  });

  it("gives the desktop marker to http(s) loopback pages only", () => {
    for (const origin of [
      "http://127.0.0.1:8765",
      "https://127.0.0.1",
      "http://127.8.9.10:1",
      "http://localhost:8765",
      "http://[::1]:8765",
    ]) {
      expect(preloadBridge(origin), origin).toBe("desktop");
    }
    for (const origin of [
      "https://example.invalid",
      "http://127.0.0.1.example.invalid",
      "http://localhost.example.invalid",
      "http://192.168.1.2:8765",
      "ws://127.0.0.1",
      "file://",
      "null",
      "",
    ]) {
      expect(preloadBridge(origin), origin).toBeNull();
    }
  });
});
