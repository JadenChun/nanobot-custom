// Registered on the window's session. On a gateway page it exposes constants and one message:
// the theme the user chose, which main accepts only from the current gateway's top frame.
import { contextBridge, ipcRenderer } from "electron";
import { isThemeChoice, THEME_CHANNEL } from "../shared/theme";
import { preloadBridge } from "./bridge-origin";

if (preloadBridge(location.origin) === "desktop") {
  contextBridge.exposeInMainWorld(
    "kohakuDesktop",
    Object.freeze({
      shell: "electron",
      platform: process.platform,
      windowControlsOverlay: process.platform === "linux" || process.platform === "darwin",
      setTheme: (theme: unknown) => {
        if (isThemeChoice(theme)) ipcRenderer.send(THEME_CHANNEL, theme);
      },
    }),
  );
}
