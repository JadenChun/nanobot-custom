/**
 * The Text size setting. It sets `--kohaku-text-scale` on the root element, which every font
 * size and line height in the app's CSS is multiplied by (postcss-scalable-type.js). On top of
 * it, sizes follow the browser's or system's text size through `rem`.
 *
 * index.html applies the saved choice before the first paint, so the page never re-flows.
 */

export type TextSize = "default" | "large" | "larger" | "largest";

export const TEXT_SIZES: readonly TextSize[] = ["default", "large", "larger", "largest"];
export const TEXT_SCALE_VAR = "--kohaku-text-scale";

const SCALES: Record<TextSize, number> = {
  default: 1,
  large: 1.125,
  larger: 1.25,
  largest: 1.5,
};

export function normalizeTextSize(value: unknown): TextSize {
  return typeof value === "string" && (TEXT_SIZES as readonly string[]).includes(value)
    ? (value as TextSize)
    : "default";
}

export function textScale(size: TextSize): number {
  return SCALES[size];
}

/** A font size or line height for inline styles, which the stylesheet rewrite does not reach. */
export function scaledTextLength(rem: number): string {
  return `calc(${rem}rem * var(${TEXT_SCALE_VAR}, 1))`;
}

export function applyTextSize(size: TextSize, root: HTMLElement = document.documentElement): void {
  if (size === "default") root.style.removeProperty(TEXT_SCALE_VAR);
  else root.style.setProperty(TEXT_SCALE_VAR, String(textScale(size)));
  root.dataset.textSize = size;
}
