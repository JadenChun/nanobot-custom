import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { hslToHex, readThemeTokens, tokenHex, tokenValue } from "@/theme/token-colors";

const tokensCss = () => readFileSync(resolve(process.cwd(), "src/theme/tokens.css"), "utf8");

describe("theme tokens", () => {
  it("converts the tokens' HSL form to hex", () => {
    expect(hslToHex("0 0% 100%")).toBe("#ffffff");
    expect(hslToHex("0 0% 8%")).toBe("#141414");
    expect(hslToHex("0 0% 0%")).toBe("#000000");
    expect(hslToHex("0 100% 50%")).toBe("#ff0000");
    expect(hslToHex("120 100% 25%")).toBe("#008000");
    expect(hslToHex("240 100% 50%")).toBe("#0000ff");
    expect(() => hslToHex("#141414")).toThrow();
  });

  it("follows var() references and falls back from dark to light", () => {
    const tokens = readThemeTokens(`
      :root { --a: 0 0% 100%; --b: var(--a); --only-light: 0 0% 50%; }
      .dark { --a: 0 0% 8%; --b: var(--a); /* --c: 1 1% 1%; */ }
    `);
    expect(tokenValue(tokens, "light", "--b")).toBe("0 0% 100%");
    expect(tokenValue(tokens, "dark", "--b")).toBe("0 0% 8%");
    expect(tokenValue(tokens, "dark", "--only-light")).toBe("0 0% 50%");
    expect(() => tokenValue(tokens, "dark", "--c")).toThrow(/--c/);
    expect(() => readThemeTokens(":root { --a: 1 1% 1%; }")).toThrow(/dark/);
  });

  it("gives every surface of both themes a real colour", () => {
    const tokens = readThemeTokens(tokensCss());
    for (const theme of ["light", "dark"] as const) {
      for (const name of ["--background", "--foreground", "--card", "--muted-foreground", "--border", "--primary"]) {
        expect(tokenHex(tokens, theme, name)).toMatch(/^#[0-9a-f]{6}$/);
      }
    }
    expect(tokenHex(tokens, "dark", "--background")).toBe("#141414");
  });

  it("keeps red text and red buttons readable in both themes", () => {
    const tokens = readThemeTokens(tokensCss());
    // WCAG 2 contrast ratio between two #rrggbb colours.
    const luminance = (hex: string) => {
      const [r, g, b] = [1, 3, 5].map((at) => {
        const channel = parseInt(hex.slice(at, at + 2), 16) / 255;
        return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
    };
    const contrast = (a: string, b: string) => {
      const [high, low] = [luminance(a), luminance(b)].sort((x, y) => y - x);
      return (high! + 0.05) / (low! + 0.05);
    };
    const surfaces = ["--background", "--card", "--popover", "--muted", "--secondary", "--accent"];
    for (const theme of ["light", "dark"] as const) {
      const red = tokenHex(tokens, theme, "--destructive");
      for (const surface of surfaces) {
        const ratio = contrast(red, tokenHex(tokens, theme, surface));
        expect(ratio, `${theme} red text on ${surface}`).toBeGreaterThanOrEqual(4.5);
      }
      const label = contrast(red, tokenHex(tokens, theme, "--destructive-foreground"));
      expect(label, `${theme} red button label`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("is the only colour source of the desktop startup page", () => {
    const desktop = resolve(process.cwd(), "../desktop/ui/src");
    const style = readFileSync(resolve(desktop, "style.css"), "utf8");
    const html = readFileSync(resolve(desktop, "index.html"), "utf8");
    const build = readFileSync(resolve(desktop, "../build.ts"), "utf8");

    // Its own stylesheet uses token variables only (a shadow's black aside).
    expect(style).not.toMatch(/#[0-9a-f]{3,8}\b/i);
    expect(style).not.toMatch(/hsl\(\s*\d/);
    expect(style).not.toMatch(/--(background|foreground|card|border)\s*:/);
    // It loads the WebUI's tokens and loading screen, which its build copies in.
    expect(html).toContain('href="./tokens.css"');
    expect(html).toContain('href="./boot-splash.css"');
    expect(html).toMatch(/class="boot-splash"/);
    expect(build).toContain("src/theme/tokens.css");
    expect(build).toContain("src/theme/boot-splash.css");
  });
});
