// The theme choice, shared by the chat preload and the main process.

/** The one message a gateway page may send: the theme the user chose in the WebUI. */
export const THEME_CHANNEL = "desktop-theme";

/** `nativeTheme.themeSource` values. "system" follows the OS appearance. */
export const THEME_CHOICES = ["light", "dark", "system"] as const;
export type ThemeChoice = (typeof THEME_CHOICES)[number];

export function isThemeChoice(value: unknown): value is ThemeChoice {
  return typeof value === "string" && (THEME_CHOICES as readonly string[]).includes(value);
}
