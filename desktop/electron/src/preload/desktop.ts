import { ipcRenderer } from "electron";
import { usesWindowControlsOverlay } from "../shared/window-controls";
import { isThemeChoice, THEME_CHANNEL } from "../shared/theme";

/** Window capabilities available to every desktop chat, regardless of transport. */
export const desktopBridge = Object.freeze({
  shell: "electron",
  platform: process.platform,
  windowControlsOverlay: usesWindowControlsOverlay(process.platform),
  setTheme: (theme: unknown) => {
    if (isThemeChoice(theme)) ipcRenderer.send(THEME_CHANNEL, theme);
  },
});
