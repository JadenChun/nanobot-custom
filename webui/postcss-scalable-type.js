/**
 * Makes every fixed font size and line height follow the user's text size.
 *
 * Components use pixel sizes such as `text-[13px]`, which ignore the browser's and the
 * operating system's text size. This step rewrites each `font-size` and `line-height` given in
 * `px` or `rem` as `calc(<rem> * var(--kohaku-text-scale, 1))`:
 *
 * - `rem` follows the root font size, which is the browser or system text size;
 * - `--kohaku-text-scale` is the Text size setting (see src/lib/text-scale.ts).
 *
 * At the standard 16px root and scale 1 every value is unchanged. Spacing, icons and borders
 * keep their sizes, so a larger setting enlarges text without zooming the whole layout.
 * Relative values (`em`, `%`, unitless line heights, keywords) already follow their parent.
 */

export const TEXT_SCALE_VAR = "--kohaku-text-scale";

const PROPERTIES = new Set(["font-size", "line-height"]);
const LENGTH = /^(-?\d*\.?\d+)(px|rem)$/;
const ROOT_PX = 16;

/** The rewritten value, or null when the value is left as it is. */
export function scalableTypeValue(value) {
  const match = LENGTH.exec(value.trim());
  if (!match) return null;
  const amount = Number(match[1]);
  if (amount === 0) return null;
  const rem = match[2] === "px" ? amount / ROOT_PX : amount;
  return `calc(${Number(rem.toFixed(6))}rem * var(${TEXT_SCALE_VAR}, 1))`;
}

/** @type {import('postcss').PluginCreator<void>} */
export default function scalableType() {
  return {
    postcssPlugin: "kohaku-scalable-type",
    Declaration(decl) {
      if (!PROPERTIES.has(decl.prop)) return;
      // A font face describes a font file; it is not a size to scale.
      if (decl.parent?.type === "atrule" && decl.parent.name === "font-face") return;
      const next = scalableTypeValue(decl.value);
      if (next !== null) decl.value = next;
    },
  };
}
scalableType.postcss = true;
