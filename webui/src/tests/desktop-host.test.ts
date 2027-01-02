import { afterEach, describe, expect, it, vi } from "vitest";

import { isDesktopShell, isLocalDesktopShell } from "@/lib/desktop-host";

describe("isDesktopShell", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("detects the Electron marker", () => {
    vi.stubGlobal("kohakuDesktop", { shell: "electron", platform: "darwin" });
    expect(isDesktopShell()).toBe(true);
    expect(isLocalDesktopShell()).toBe(true);
  });

  it("uses desktop chrome without local gateway permissions when paired", () => {
    vi.stubGlobal("kohakuDesktop", {
      shell: "electron", platform: "darwin", remoteGateway: true, windowControlsOverlay: true,
    });
    expect(isDesktopShell()).toBe(true);
    expect(isLocalDesktopShell()).toBe(false);
  });

  it("is false in a plain browser", () => {
    expect(isDesktopShell()).toBe(false);
  });

  it("is false without a window", () => {
    vi.stubGlobal("window", undefined);
    expect(isDesktopShell()).toBe(false);
  });
});
