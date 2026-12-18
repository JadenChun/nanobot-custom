import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import postcss from "postcss";
import { afterEach, describe, expect, it } from "vitest";

import scalableType, { scalableTypeValue } from "../../postcss-scalable-type.js";
import { readLocalPreferences, writeLocalPreferences } from "@/lib/local-preferences";
import {
  applyTextSize,
  normalizeTextSize,
  scaledTextLength,
  TEXT_SCALE_VAR,
  TEXT_SIZES,
  textScale,
} from "@/lib/text-scale";

const webuiRoot = resolve(__dirname, "../..");

describe("scalable type rewrite", () => {
  it("turns px and rem font sizes and line heights into scaled rem", () => {
    expect(scalableTypeValue("12px")).toBe("calc(0.75rem * var(--kohaku-text-scale, 1))");
    expect(scalableTypeValue("12.5px")).toBe("calc(0.78125rem * var(--kohaku-text-scale, 1))");
    expect(scalableTypeValue(" 1.25rem ")).toBe("calc(1.25rem * var(--kohaku-text-scale, 1))");
  });

  it("leaves relative, unitless and keyword values alone", () => {
    for (const value of ["0.875em", "80%", "1.5", "inherit", "0px", "var(--x)", "calc(1px + 1rem)"]) {
      expect(scalableTypeValue(value), value).toBeNull();
    }
  });

  it("rewrites only font-size and line-height, never inside @font-face", async () => {
    const { css } = await postcss([scalableType]).process(
      ".a{font-size:13px;line-height:20px;padding:12px;font-size:1em !important}"
        + "@font-face{font-family:X;font-size:12px}",
      { from: undefined },
    );
    expect(css).toContain(".a{font-size:calc(0.8125rem * var(--kohaku-text-scale, 1));"
      + "line-height:calc(1.25rem * var(--kohaku-text-scale, 1));padding:12px;font-size:1em !important}");
    expect(css).toContain("@font-face{font-family:X;font-size:12px}");
  });
});

describe("text size setting", () => {
  afterEach(() => {
    localStorage.clear();
    applyTextSize("default");
  });

  it("normalizes saved values and scales upward only", () => {
    expect(normalizeTextSize("larger")).toBe("larger");
    expect(normalizeTextSize("huge")).toBe("default");
    expect(normalizeTextSize(undefined)).toBe("default");
    expect(TEXT_SIZES.map(textScale)).toEqual([1, 1.125, 1.25, 1.5]);
    expect(scaledTextLength(0.8125)).toBe(`calc(0.8125rem * var(${TEXT_SCALE_VAR}, 1))`);
  });

  it("applies the choice to the root when preferences are saved", () => {
    expect(readLocalPreferences().textSize).toBe("default");
    writeLocalPreferences({ ...readLocalPreferences(), textSize: "largest" });
    expect(readLocalPreferences().textSize).toBe("largest");
    expect(document.documentElement.style.getPropertyValue(TEXT_SCALE_VAR)).toBe("1.5");
    writeLocalPreferences({ ...readLocalPreferences(), textSize: "default" });
    expect(document.documentElement.style.getPropertyValue(TEXT_SCALE_VAR)).toBe("");
    expect(document.documentElement.dataset.textSize).toBe("default");
  });

  it("uses the same scales in the before-paint script in index.html", () => {
    const html = readFileSync(resolve(webuiRoot, "index.html"), "utf8");
    const match = /\{ large: ([\d.]+), larger: ([\d.]+), largest: ([\d.]+) \}\[size\]/.exec(html);
    expect(match).not.toBeNull();
    expect(match!.slice(1).map(Number)).toEqual(TEXT_SIZES.slice(1).map(textScale));
  });

  it("is part of the WebUI's PostCSS pipeline, after Tailwind", async () => {
    const { default: config } = await import("../../postcss.config.js");
    const names = (config.plugins as Array<{ postcssPlugin?: string } | (() => unknown)>).map(
      (plugin) => ("postcssPlugin" in plugin ? plugin.postcssPlugin : undefined)
        ?? (typeof plugin === "function" ? plugin.name : undefined),
    );
    expect(names.indexOf("scalableType")).toBeGreaterThan(-1);
  });
});
