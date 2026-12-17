// Reads colours out of tokens.css for places that need a literal colour: the desktop window's
// background, the theme-color meta tag and the web app manifest. No DOM: also run by Bun in
// desktop/ui/build.ts and by Node in vite.config.ts.

export type ThemeName = "light" | "dark";
export type ThemeTokens = Record<ThemeName, ReadonlyMap<string, string>>;

const BLOCKS: Record<ThemeName, RegExp> = {
  light: /(?:^|\n)\s*:root\s*\{([^}]*)\}/,
  dark: /(?:^|\n)\s*\.dark\s*\{([^}]*)\}/,
};

function declarations(body: string): Map<string, string> {
  const result = new Map<string, string>();
  const withoutComments = body.replace(/\/\*[\s\S]*?\*\//g, "");
  for (const match of withoutComments.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
    result.set(match[1], match[2].trim());
  }
  return result;
}

/** The custom properties of the `:root` (light) and `.dark` blocks of tokens.css. */
export function readThemeTokens(css: string): ThemeTokens {
  const read = (theme: ThemeName) => {
    const body = css.match(BLOCKS[theme])?.[1];
    if (body === undefined) throw new Error(`tokens.css has no ${theme} block`);
    return declarations(body);
  };
  return { light: read("light"), dark: read("dark") };
}

/** A token's value, following `var(--other)` references. Dark falls back to light. */
export function tokenValue(tokens: ThemeTokens, theme: ThemeName, name: string): string {
  const seen = new Set<string>();
  let current = name;
  for (;;) {
    if (seen.has(current)) throw new Error(`tokens.css: ${name} refers to itself`);
    seen.add(current);
    const value = tokens[theme].get(current) ?? tokens.light.get(current);
    if (value === undefined) throw new Error(`tokens.css has no ${current} for ${theme}`);
    const reference = value.match(/^var\((--[\w-]+)\)$/);
    if (reference === null) return value;
    current = reference[1];
  }
}

/** `0 0% 8%` (the tokens' HSL form) as `#141414`. */
export function hslToHex(value: string): string {
  const match = value.match(/^(-?[\d.]+)(?:deg)?\s+([\d.]+)%\s+([\d.]+)%$/);
  if (match === null) throw new Error(`not an HSL token: ${value}`);
  const hue = (((Number(match[1]) % 360) + 360) % 360) / 360;
  const saturation = Number(match[2]) / 100;
  const lightness = Number(match[3]) / 100;
  const q =
    lightness < 0.5 ? lightness * (1 + saturation) : lightness + saturation - lightness * saturation;
  const p = 2 * lightness - q;
  const channel = (offset: number) => {
    let t = hue + offset;
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    const v =
      t < 1 / 6 ? p + (q - p) * 6 * t : t < 1 / 2 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p;
    return Math.round(v * 255)
      .toString(16)
      .padStart(2, "0");
  };
  return `#${channel(1 / 3)}${channel(0)}${channel(-1 / 3)}`;
}

/** A colour token as hex, for one theme. */
export function tokenHex(tokens: ThemeTokens, theme: ThemeName, name: string): string {
  return hslToHex(tokenValue(tokens, theme, name));
}
