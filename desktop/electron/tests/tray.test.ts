import type { Menu, MenuItemConstructorOptions, Tray } from "electron";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  createTray,
  type ExecFile,
  startAppTray,
  startTrayHostMonitor,
  TRAY_GUID,
  type TrayDeps,
  trayFactory,
  trayHostAvailable,
} from "../src/main/tray";

// The wiring passes the real Electron objects; this fails to compile if they stop fitting.
const _fits = (
  RealTray: typeof Tray,
  RealMenu: typeof Menu,
): Pick<TrayDeps, "createTray" | "buildMenu"> => ({
  createTray: trayFactory("darwin", RealTray),
  buildMenu: (template) => RealMenu.buildFromTemplate(template),
});

class FakeTray {
  toolTip = "";
  template: MenuItemConstructorOptions[] = [];
  menus = 0;
  destroyed = false;
  setToolTip(text: string) {
    this.toolTip = text;
  }
  setContextMenu(menu: Menu | null) {
    this.template = menu as unknown as MenuItemConstructorOptions[];
    this.menus += 1;
  }
  destroy() {
    this.destroyed = true;
  }
}

function harness(platform: NodeJS.Platform, createFails = () => false) {
  const trays: FakeTray[] = [];
  const calls: string[] = [];
  const app = createTray({
    platform,
    icon: "icon.png",
    createTray: () => {
      if (createFails()) throw new Error("no tray");
      const tray = new FakeTray();
      trays.push(tray);
      return tray;
    },
    buildMenu: (template) => template as unknown as Menu,
    onOpen: () => calls.push("open"),
    onRetry: () => calls.push("retry"),
    onQuit: () => calls.push("quit"),
  });
  const live = () => trays.filter((tray) => !tray.destroyed);
  return { app, trays, calls, live };
}

const summary = (tray: FakeTray) =>
  tray.template.map((item) =>
    item.type === "separator" ? "---" : [item.id, item.label, item.enabled],
  );

describe("tray", () => {
  it("has the items of install_tray", () => {
    const { trays } = harness("linux");
    expect(trays).toHaveLength(1);
    expect(trays[0]!.toolTip).toBe("Kohaku gateway");
    expect(summary(trays[0]!)).toEqual([
      ["status", "Setup required", false],
      ["open", "Open Chat", true],
      ["retry", "Retry", true],
      "---",
      ["quit", "Quit Kohaku", true],
    ]);
  });

  it("routes each menu item to its callback", () => {
    const { trays, calls } = harness("linux");
    for (const item of trays[0]!.template) (item.click as (() => void) | undefined)?.();
    expect(calls).toEqual(["open", "retry", "quit"]);
  });

  it("replaces the menu when the label changes, whatever the visibility, on Linux", () => {
    const { app, trays } = harness("linux");
    app.setStatus("Starting", false);
    app.setStatus("Starting", false);
    app.setStatus("Running", true);
    app.setStatus("Stopped", false);
    expect(trays).toHaveLength(1);
    expect(trays[0]!.destroyed).toBe(false);
    expect(trays[0]!.menus).toBe(4);
    expect(trays[0]!.template[0]!.label).toBe("Stopped");
  });

  it("shows the macOS status icon only while it is meant to be visible", () => {
    const { app, trays, live } = harness("darwin");
    expect(trays).toHaveLength(0);
    app.setStatus("Starting", false);
    expect(trays).toHaveLength(0);
    app.setStatus("Running", true);
    app.setStatus("Running", true);
    expect(live()).toHaveLength(1);
    expect(live()[0]!.template[0]!.label).toBe("Running");
    expect(live()[0]!.menus).toBe(1);
    app.setStatus("Stopping", false);
    expect(live()).toHaveLength(0);
    app.setStatus("Running", true);
    expect(trays).toHaveLength(2);
    expect(live()).toHaveLength(1);
  });

  it("reports a Linux tray that cannot be created", () => {
    expect(() => harness("linux", () => true)).toThrow("no tray");
  });

  it("ignores a macOS tray that cannot be created and tries again", () => {
    let fails = true;
    const { app, live } = harness("darwin", () => fails);
    expect(() => app.setStatus("Running", true)).not.toThrow();
    fails = false;
    app.setStatus("Running", true);
    expect(live()).toHaveLength(1);
  });

  it("stays gone once destroyed", () => {
    for (const platform of ["linux", "darwin"] as const) {
      const { app, live } = harness(platform);
      app.setStatus("Running", true);
      app.destroy();
      app.setStatus("Stopped", true);
      expect(live()).toHaveLength(0);
    }
  });
});

describe("tray host detection", () => {
  const answering = (error: Error | null, stdout: string): ExecFile =>
    (_file, _args, _options, callback) => callback(error, stdout);

  it("asks the StatusNotifierWatcher through gdbus with a one second limit", async () => {
    const exec = vi.fn(answering(null, "(<true>,)\n"));
    await expect(trayHostAvailable(exec)).resolves.toBe(true);
    const [file, args, options] = exec.mock.calls[0]!;
    expect(file).toBe("gdbus");
    expect(args.join(" ")).toBe(
      "call --session --dest org.kde.StatusNotifierWatcher " +
        "--object-path /StatusNotifierWatcher " +
        "--method org.freedesktop.DBus.Properties.Get " +
        "org.kde.StatusNotifierWatcher IsStatusNotifierHostRegistered",
    );
    expect(options.timeout).toBe(1000);
  });

  it("treats every other outcome as no tray host", async () => {
    const missing = Object.assign(new Error("spawn gdbus ENOENT"), { code: "ENOENT" });
    const outcomes: ExecFile[] = [
      answering(null, "(<false>,)\n"),
      answering(null, ""),
      answering(null, "(<'true'>,)\n"),
      answering(missing, ""),
      answering(new Error("timed out"), "(<true>,)\n"),
      () => {
        throw new Error("spawn failed");
      },
    ];
    for (const exec of outcomes) await expect(trayHostAvailable(exec)).resolves.toBe(false);
  });
});

describe("tray host monitor", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  function monitor(answers: (boolean | Error)[]) {
    vi.useFakeTimers();
    let available = false;
    const changes: boolean[] = [];
    let checks = 0;
    const stop = startTrayHostMonitor({
      current: () => available,
      onChange: (value) => {
        available = value;
        changes.push(value);
      },
      check: async () => {
        const answer = answers[Math.min(checks++, answers.length - 1)]!;
        if (answer instanceof Error) throw answer;
        return answer;
      },
    });
    return {
      stop,
      changes,
      checks: () => checks,
      set: (value: boolean) => (available = value),
    };
  }

  it("polls every 500 ms and reports only changes", async () => {
    const { stop, changes, checks } = monitor([false, true, true, false]);
    await vi.advanceTimersByTimeAsync(499);
    expect(checks()).toBe(0);
    await vi.advanceTimersByTimeAsync(1);
    expect(checks()).toBe(1);
    expect(changes).toEqual([]);
    await vi.advanceTimersByTimeAsync(2000);
    expect(changes).toEqual([true, false]);
    stop();
  });

  // A disappearing tray host only changes the recorded availability: the monitor is given no
  // window to reveal.
  it("records a disappearing host, and compares against what is recorded now", async () => {
    const { stop, changes, set } = monitor([new Error("gone")]);
    set(true);
    await vi.advanceTimersByTimeAsync(1000);
    expect(changes).toEqual([false]);
    stop();
  });

  it("does not overlap polls and reports nothing once stopped", async () => {
    vi.useFakeTimers();
    let finish: (value: boolean) => void = () => {};
    const check = vi.fn(() => new Promise<boolean>((resolve) => (finish = resolve)));
    const onChange = vi.fn();
    const stop = startTrayHostMonitor({ current: () => false, onChange, check });
    await vi.advanceTimersByTimeAsync(5000);
    expect(check).toHaveBeenCalledTimes(1);
    stop();
    finish(true);
    await vi.advanceTimersByTimeAsync(5000);
    expect(onChange).not.toHaveBeenCalled();
    expect(check).toHaveBeenCalledTimes(1);
  });
});

describe("tray id", () => {
  function recorder() {
    const created: unknown[][] = [];
    class RecordingTray extends FakeTray {
      constructor(...args: unknown[]) {
        super();
        created.push(args);
      }
    }
    return { created, RecordingTray };
  }

  it("gives every macOS status item the same fixed id", () => {
    const { created, RecordingTray } = recorder();
    const app = createTray({
      platform: "darwin",
      icon: "icon.png",
      createTray: trayFactory("darwin", RecordingTray),
      buildMenu: (template) => template as unknown as Menu,
      onOpen: () => {},
      onRetry: () => {},
      onQuit: () => {},
    });
    for (const visible of [true, false, true]) app.setStatus("Running", visible);
    expect(TRAY_GUID).toBe("54cd288e-31d4-4613-96e7-daa83f47e808");
    expect(created).toEqual([
      ["icon.png", TRAY_GUID],
      ["icon.png", TRAY_GUID],
    ]);
  });

  it("passes no id elsewhere", () => {
    const { created, RecordingTray } = recorder();
    trayFactory("linux", RecordingTray)("icon.png");
    expect(created).toStrictEqual([["icon.png"]]);
  });
});

describe("app tray wiring", () => {
  afterEach(() => vi.useRealTimers());

  function wire(platform: NodeJS.Platform, { fails = false, host = true } = {}) {
    const trays: FakeTray[] = [];
    const state = { host, available: false };
    const controller = {
      retry: vi.fn(async () => {}),
      quit: vi.fn(async () => {}),
      get trayAvailable() {
        return state.available;
      },
      setTrayAvailable: vi.fn((value: boolean) => void (state.available = value)),
    };
    const onOpen = vi.fn();
    const check = vi.fn(async () => state.host);
    const app = startAppTray({
      platform,
      icon: "icon.png",
      createTray: () => {
        if (fails) throw new Error("no tray");
        const tray = new FakeTray();
        trays.push(tray);
        return tray;
      },
      buildMenu: (template) => template as unknown as Menu,
      onOpen,
      controller,
      check,
    });
    const click = (id: string) => {
      const item = trays.at(-1)!.template.find((entry) => entry.id === id)!;
      (item.click as () => void)();
    };
    return { app, trays, state, controller, onOpen, check, click };
  }

  it("puts Open, Retry and Quit behind the menu", async () => {
    const { controller, onOpen, click } = wire("linux");
    controller.retry.mockRejectedValueOnce("operation_busy");
    click("open");
    click("retry");
    click("quit");
    expect(onOpen).toHaveBeenCalledOnce();
    expect(controller.retry).toHaveBeenCalledOnce();
    expect(controller.quit).toHaveBeenCalledOnce();
  });

  it("is available at once on macOS, with no host to watch", () => {
    const { controller, check, app } = wire("darwin");
    expect(controller.setTrayAvailable).toHaveBeenCalledExactlyOnceWith(true);
    expect(check).not.toHaveBeenCalled();
    app!.destroy();
  });

  it("reports no tray when it cannot be created", () => {
    const { app, controller, check } = wire("linux", { fails: true });
    expect(app).toBeNull();
    expect(controller.setTrayAvailable).toHaveBeenCalledExactlyOnceWith(false);
    expect(check).not.toHaveBeenCalled();
  });

  it("follows the Linux tray host until destroyed", async () => {
    vi.useFakeTimers();
    const { app, state, controller, check, trays } = wire("linux");
    await vi.advanceTimersByTimeAsync(0);
    expect(controller.trayAvailable).toBe(true);
    state.host = false;
    await vi.advanceTimersByTimeAsync(500);
    expect(controller.trayAvailable).toBe(false);
    state.host = true;
    await vi.advanceTimersByTimeAsync(500);
    expect(controller.trayAvailable).toBe(true);

    app!.destroy();
    expect(trays[0]!.destroyed).toBe(true);
    const checks = check.mock.calls.length;
    await vi.advanceTimersByTimeAsync(5_000);
    expect(check).toHaveBeenCalledTimes(checks);
  });

  it("starts no monitor if destroyed before the first answer", async () => {
    vi.useFakeTimers();
    const { app, controller, check } = wire("linux");
    app!.destroy();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(check).toHaveBeenCalledOnce();
    expect(controller.setTrayAvailable).not.toHaveBeenCalled();
  });
});
