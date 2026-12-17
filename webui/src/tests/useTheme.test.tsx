import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useTheme } from "@/hooks/useTheme";

describe("useTheme", () => {
  beforeEach(() => {
    localStorage.removeItem("nanobot-webui.theme");
    document.documentElement.classList.remove("dark");

    const themeColor = document.createElement("meta");
    themeColor.name = "theme-color";
    themeColor.content = "#ffffff";
    themeColor.dataset.themeColorLight = "#ffffff";
    themeColor.dataset.themeColorDark = "#141414";
    document.head.append(themeColor);
  });

  afterEach(() => {
    document.querySelector('meta[name="theme-color"]')?.remove();
    document.documentElement.classList.remove("dark");
    localStorage.removeItem("nanobot-webui.theme");
  });

  it("keeps browser chrome in sync with the selected app theme", () => {
    localStorage.setItem("nanobot-webui.theme", "dark");
    const { result } = renderHook(useTheme);
    const themeColor = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');

    expect(document.documentElement).toHaveClass("dark");
    expect(themeColor?.content).toBe("#141414");

    act(() => result.current.setTheme("light"));

    expect(document.documentElement).not.toHaveClass("dark");
    expect(themeColor?.content).toBe("#ffffff");
    expect(localStorage.getItem("nanobot-webui.theme")).toBe("light");
  });
  it("hands a chosen theme to the desktop app, never the initial one", () => {
    const setTheme = vi.fn();
    window.kohakuDesktop = { shell: "electron", platform: "darwin", setTheme };
    try {
      const { result } = renderHook(useTheme);
      expect(setTheme).not.toHaveBeenCalled();

      act(() => result.current.setTheme("dark"));
      expect(setTheme).toHaveBeenLastCalledWith("dark");

      act(() => result.current.toggle());
      expect(setTheme).toHaveBeenLastCalledWith("light");
      expect(document.documentElement).not.toHaveClass("dark");
    } finally {
      delete window.kohakuDesktop;
    }
  });

  it("keeps working without the desktop app's theme bridge", () => {
    window.kohakuDesktop = { shell: "electron", platform: "darwin" };
    try {
      const { result } = renderHook(useTheme);
      act(() => result.current.toggle());
      expect(localStorage.getItem("nanobot-webui.theme")).not.toBeNull();
    } finally {
      delete window.kohakuDesktop;
    }
  });
});
