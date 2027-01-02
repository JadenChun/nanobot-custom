// Registered on the window's session. On a gateway page it exposes constants, the theme the user
// chose, and the in-app browser's placement calls. Main accepts every message only from the
// current gateway's top frame and validates it again; this file only forwards.
import { contextBridge, ipcRenderer } from "electron";
import {
  BROWSER_AVAILABLE_CHANNEL,
  BROWSER_OPEN_CHANNEL,
  BROWSER_CONTROL_CHANNEL,
  BROWSER_EVENT_CHANNEL,
  BROWSER_NAVIGATE_CHANNEL,
  BROWSER_PLACE_CHANNEL,
  type BrowserEvent,
} from "../shared/browser";
import { isThemeChoice, THEME_CHANNEL } from "../shared/theme";
import { preloadBridge } from "./bridge-origin";

type Fields = Record<string, unknown>;

/** Copies the named fields, so nothing but plain data crosses to main. */
function pick(value: unknown, names: readonly string[]): Fields {
  const source = (typeof value === "object" && value !== null ? value : {}) as Fields;
  const out: Fields = {};
  for (const name of names) if (source[name] !== undefined) out[name] = source[name];
  return out;
}

if (preloadBridge(location.origin) === "desktop") {
  contextBridge.exposeInMainWorld("kohakuGateway", {
    name: "This computer",
    choose: () => ipcRenderer.send("choose-gateway"),
  });
  contextBridge.exposeInMainWorld(
    "kohakuDesktop",
    Object.freeze({
      shell: "electron",
      platform: process.platform,
      windowControlsOverlay: process.platform === "linux" || process.platform === "darwin",
      setTheme: (theme: unknown) => {
        if (isThemeChoice(theme)) ipcRenderer.send(THEME_CHANNEL, theme);
      },
      browser: Object.freeze({
        available: (): Promise<boolean> =>
          ipcRenderer.invoke(BROWSER_AVAILABLE_CHANNEL).then((value) => value === true),
        place: (message: unknown) => {
          const fields = pick(message, ["session_key", "rect", "visible", "still"]);
          fields.rect = pick(fields.rect, ["x", "y", "width", "height"]);
          ipcRenderer.send(BROWSER_PLACE_CHANNEL, fields);
        },
        open: (message: unknown): Promise<string | null> =>
          ipcRenderer.invoke(BROWSER_OPEN_CHANNEL, pick(message, ["session_key", "action", "url"])),
        navigate: (message: unknown) =>
          ipcRenderer.send(BROWSER_NAVIGATE_CHANNEL, pick(message, ["session_key", "action", "url"])),
        takeControl: (message: unknown) =>
          ipcRenderer.send(BROWSER_CONTROL_CHANNEL, pick(message, ["session_key", "held"])),
        onEvent: (callback: (event: BrowserEvent) => void): (() => void) => {
          const listener = (_event: unknown, payload: BrowserEvent): void => callback(payload);
          ipcRenderer.on(BROWSER_EVENT_CHANNEL, listener);
          return () => void ipcRenderer.removeListener(BROWSER_EVENT_CHANNEL, listener);
        },
      }),
    }),
  );
}
