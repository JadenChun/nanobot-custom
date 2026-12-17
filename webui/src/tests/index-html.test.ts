import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { readThemeTokens, tokenHex } from "@/theme/token-colors";
import { inlineBootStyles } from "../../vite.config";

describe("index.html", () => {
  it("keeps browser zoom available", () => {
    const html = readFileSync(resolve(process.cwd(), "index.html"), "utf8");
    const viewport = html.match(/<meta\s+name="viewport"\s+content="([^"]+)"/i)?.[1];

    expect(viewport).toContain("width=device-width");
    expect(viewport).not.toContain("user-scalable=no");
    expect(viewport).not.toMatch(/maximum-scale\s*=\s*1(?:\.0)?(?:,|$)/);
  });

  it("lets iOS keep standalone content inside the safe area", () => {
    const html = readFileSync(resolve(process.cwd(), "index.html"), "utf8");
    const viewport = html.match(/<meta\s+name="viewport"\s+content="([^"]+)"/i)?.[1];

    expect(viewport).toContain("viewport-fit=auto");
    expect(viewport).not.toContain("viewport-fit=cover");
  });

  it("provides light and dark PWA chrome colors from the shared tokens", () => {
    const html = readFileSync(resolve(process.cwd(), "index.html"), "utf8");
    const manifest = JSON.parse(
      readFileSync(resolve(process.cwd(), "public/manifest.json"), "utf8"),
    ) as {
      background_color?: string;
      theme_color?: string;
      color_scheme_dark?: { background_color?: string; theme_color?: string };
    };
    const tokens = readThemeTokens(
      readFileSync(resolve(process.cwd(), "src/theme/tokens.css"), "utf8"),
    );
    const light = tokenHex(tokens, "light", "--background");
    const dark = tokenHex(tokens, "dark", "--background");
    const document = new DOMParser().parseFromString(html, "text/html");
    const themeColor = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');

    expect([light, dark]).toEqual(["#ffffff", "#141414"]);
    expect(themeColor?.content).toBe(light);
    expect(themeColor?.dataset.themeColorLight).toBe(light);
    expect(themeColor?.dataset.themeColorDark).toBe(dark);
    expect(manifest.background_color).toBe(light);
    expect(manifest.theme_color).toBe(light);
    expect(manifest.color_scheme_dark?.background_color).toBe(dark);
    expect(manifest.color_scheme_dark?.theme_color).toBe(dark);
  });

  it("paints the shared tokens and loading screen before any script runs", () => {
    const html = readFileSync(resolve(process.cwd(), "index.html"), "utf8");
    const built = inlineBootStyles(html, process.cwd());
    const tokens = readFileSync(resolve(process.cwd(), "src/theme/tokens.css"), "utf8");
    const splash = readFileSync(resolve(process.cwd(), "src/theme/boot-splash.css"), "utf8");

    expect(built).not.toContain("kohaku:boot-styles -->");
    expect(built).toContain(tokens);
    expect(built).toContain(splash);
    // Only the tokens give the page its colours.
    expect(html).not.toMatch(/background:\s*#/);
    expect(() => inlineBootStyles("<html></html>", process.cwd())).toThrow(/kohaku:boot-styles/);

    const document = new DOMParser().parseFromString(html, "text/html");
    const root = document.getElementById("root");
    expect(root?.querySelector(".boot-splash .boot-splash-icon")).not.toBeNull();
    expect(root?.querySelector(".boot-splash .boot-spinner")).not.toBeNull();
    expect(root?.querySelector("[data-boot-copy]")?.textContent).toBe("Loading Kohaku…");
  });
});
