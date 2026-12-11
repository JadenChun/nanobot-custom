import { afterEach, describe, expect, it, vi } from "vitest";

import { isDesktopShell } from "@/lib/desktop-host";

describe("isDesktopShell", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("detects the Electron marker", () => {
    vi.stubGlobal("kohakuDesktop", { shell: "electron", platform: "darwin" });
    expect(isDesktopShell()).toBe(true);
  });

  it("is false in a plain browser", () => {
    expect(isDesktopShell()).toBe(false);
  });

  it("is false without a window", () => {
    vi.stubGlobal("window", undefined);
    expect(isDesktopShell()).toBe(false);
  });
});
