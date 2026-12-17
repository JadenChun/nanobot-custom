import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GatewayOrigin } from "../src/main/navigation";
import type { Roots } from "../src/main/preferences";
import {
  installThemeBridge,
  readThemeChoice,
  readWindowBackgrounds,
  windowBackground,
  writeThemeChoice,
} from "../src/main/theme";
import { isThemeChoice, THEME_CHANNEL, type ThemeChoice } from "../src/shared/theme";

let home: string;
let roots: Roots;
let themeFile: string;

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "theme-"));
  // Never the process environment: that would be the user's real choice.
  roots = {
    env: { HOME: home, XDG_CONFIG_HOME: join(home, "config") },
    platform: "darwin",
    bundleDirectories: [],
  };
  themeFile = join(home, "config", "kohaku-desktop", "theme");
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

describe("theme choice", () => {
  it("accepts exactly light, dark and system", () => {
    for (const value of ["light", "dark", "system"]) expect(isThemeChoice(value)).toBe(true);
    for (const value of ["Dark", "auto", "", " dark", null, undefined, 1, {}]) {
      expect(isThemeChoice(value), String(value)).toBe(false);
    }
  });

  it("follows the system until a choice is saved", () => {
    expect(readThemeChoice(roots)).toBe("system");
    writeThemeChoice(roots, "dark");
    expect(readFileSync(themeFile, "utf8")).toBe("dark");
    expect(statSync(themeFile).mode & 0o777).toBe(0o600);
    expect(readThemeChoice(roots)).toBe("dark");
    writeThemeChoice(roots, "light");
    expect(readThemeChoice(roots)).toBe("light");
  });

  it("ignores a damaged file", () => {
    mkdirSync(join(home, "config", "kohaku-desktop"), { recursive: true, mode: 0o700 });
    for (const content of ["", "Dark", "dark\n", "systemsystem", "light dark"]) {
      writeFileSync(themeFile, content, { mode: 0o600 });
      expect(readThemeChoice(roots), JSON.stringify(content)).toBe("system");
    }
  });
});

describe("window background", () => {
  it("reads both colours from theme.json", () => {
    const path = join(home, "theme.json");
    writeFileSync(path, JSON.stringify({ background: { light: "#ffffff", dark: "#141414" } }));
    const backgrounds = readWindowBackgrounds(path);
    expect(backgrounds).toEqual({ light: "#ffffff", dark: "#141414" });
    expect(windowBackground(backgrounds, true)).toBe("#141414");
    expect(windowBackground(backgrounds, false)).toBe("#ffffff");
  });

  it("falls back to Electron's default for a missing or malformed file", () => {
    const path = join(home, "theme.json");
    expect(readWindowBackgrounds(path)).toBeNull();
    for (const content of [
      "{",
      "{}",
      JSON.stringify({ background: { light: "#fff", dark: "#141414" } }),
      JSON.stringify({ background: { light: "white", dark: "#141414" } }),
      JSON.stringify({ background: { light: "#ffffff" } }),
    ]) {
      writeFileSync(path, content);
      expect(readWindowBackgrounds(path), content).toBeNull();
    }
    expect(windowBackground(null, true)).toBeUndefined();
  });
});

describe("theme bridge", () => {
  const GATEWAY = "http://127.0.0.1:18790";

  function harness() {
    let listener: ((event: unknown, value: unknown) => void) | undefined;
    const ipcMain = {
      on: vi.fn((channel: string, callback: (event: never, value: unknown) => void) => {
        expect(channel).toBe(THEME_CHANNEL);
        listener = callback as (event: unknown, value: unknown) => void;
      }),
    };
    const nativeTheme = { themeSource: "system" as ThemeChoice };
    const gateway = new GatewayOrigin();
    gateway.allow(new URL(GATEWAY));
    const save = vi.fn();
    installThemeBridge({ ipcMain, nativeTheme, gateway, save });
    const send = (value: unknown, url = `${GATEWAY}/#/chat`, parent: unknown = null) =>
      listener!({ senderFrame: { url, parent } }, value);
    return { nativeTheme, gateway, save, send };
  }

  it("applies and saves a choice from the gateway's top frame", () => {
    const { nativeTheme, save, send } = harness();
    send("dark");
    expect(nativeTheme.themeSource).toBe("dark");
    expect(save).toHaveBeenCalledExactlyOnceWith("dark");
    send("dark");
    expect(save).toHaveBeenCalledOnce();
    send("light");
    expect(nativeTheme.themeSource).toBe("light");
    expect(save).toHaveBeenLastCalledWith("light");
  });

  it("ignores other values, subframes, other origins and a cleared gateway", () => {
    const { nativeTheme, gateway, save, send } = harness();
    send("auto");
    send({ toString: () => "dark" });
    send("dark", `${GATEWAY}/`, { url: GATEWAY });
    send("dark", "http://127.0.0.1:9999/");
    send("dark", "https://example.invalid/");
    send("dark", "kohaku-setup://app/index.html");
    send("dark", "not a url");
    gateway.clear();
    send("dark");
    expect(nativeTheme.themeSource).toBe("system");
    expect(save).not.toHaveBeenCalled();
  });

  it("ignores an event without a sender frame", () => {
    let listener: ((event: unknown, value: unknown) => void) | undefined;
    const nativeTheme = { themeSource: "system" as ThemeChoice };
    const gateway = new GatewayOrigin();
    gateway.allow(new URL(GATEWAY));
    const save = vi.fn();
    installThemeBridge({
      ipcMain: { on: (_channel, callback) => (listener = callback as typeof listener) },
      nativeTheme,
      gateway,
      save,
    });
    listener!({ senderFrame: null }, "dark");
    listener!({}, "dark");
    expect(nativeTheme.themeSource).toBe("system");
    expect(save).not.toHaveBeenCalled();
  });
});
