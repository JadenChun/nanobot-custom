// The theme. The desktop app owns the choice: it is saved in a private file and applied through
// `nativeTheme.themeSource`, which sets `prefers-color-scheme` for every page (startup, loading
// and chat), the title bar and the window background. The WebUI reports the user's choice over
// THEME_CHANNEL; nothing else may change it.

import { readFileSync } from "node:fs";
import { isThemeChoice, THEME_CHANNEL, THEME_CHOICES, type ThemeChoice } from "../shared/theme";
import { readChoiceFile, writeChoiceFile } from "./choice-file";
import { isGatewayPage, type GatewayOrigin } from "./navigation";
import type { Roots } from "./preferences";

const THEME_FILE = "theme";
const LONGEST_CHOICE = Math.max(...THEME_CHOICES.map((choice) => choice.length));

/** The saved choice; "system" when there is none or it cannot be read. */
export function readThemeChoice(roots: Roots): ThemeChoice {
  const saved = readChoiceFile(roots, THEME_FILE, LONGEST_CHOICE);
  return isThemeChoice(saved) ? saved : "system";
}

export function writeThemeChoice(roots: Roots, choice: ThemeChoice): void {
  writeChoiceFile(roots, THEME_FILE, choice);
}

/** Window backgrounds, from the WebUI's tokens (theme.json, written by desktop/ui/build.ts). */
export type WindowBackgrounds = { light: string; dark: string };

const HEX_COLOR = /^#[0-9a-f]{6}$/i;

/** Null when the file is missing or malformed: Electron's default background is used. */
export function readWindowBackgrounds(path: string): WindowBackgrounds | null {
  try {
    const parsed = JSON.parse(readFileSync(path, "utf8")) as { background?: unknown };
    const background = parsed.background as Partial<Record<string, unknown>> | undefined;
    const light = background?.light;
    const dark = background?.dark;
    if (typeof light !== "string" || typeof dark !== "string") return null;
    if (!HEX_COLOR.test(light) || !HEX_COLOR.test(dark)) return null;
    return { light, dark };
  } catch {
    return null;
  }
}

export function windowBackground(
  backgrounds: WindowBackgrounds | null,
  dark: boolean,
): string | undefined {
  return backgrounds === null ? undefined : dark ? backgrounds.dark : backgrounds.light;
}

type ThemeSender = { senderFrame?: { url: string; parent: unknown } | null };

export type ThemeBridgeDeps = {
  ipcMain: { on(channel: string, listener: (event: ThemeSender, value: unknown) => void): unknown };
  nativeTheme: { themeSource: ThemeChoice };
  gateway: Pick<GatewayOrigin, "current">;
  save: (choice: ThemeChoice) => void;
};

/**
 * Accepts a theme from the top frame of the current gateway's page only, and only one of the
 * three values. Anything else is ignored.
 */
export function installThemeBridge({ ipcMain, nativeTheme, gateway, save }: ThemeBridgeDeps): void {
  ipcMain.on(THEME_CHANNEL, (event, value) => {
    if (!isThemeChoice(value)) return;
    const frame = event.senderFrame;
    if (!frame || frame.parent !== null) return;
    const url = URL.parse(frame.url);
    if (url === null || !isGatewayPage(url, gateway.current)) return;
    if (nativeTheme.themeSource === value) return;
    nativeTheme.themeSource = value;
    save(value);
  });
}
