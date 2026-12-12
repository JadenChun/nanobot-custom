// Registered on the window's session. On a gateway page it exposes constants only, never IPC.
import { contextBridge } from "electron";
import { preloadBridge } from "./bridge-origin";

if (preloadBridge(location.origin) === "desktop") {
  contextBridge.exposeInMainWorld(
    "kohakuDesktop",
    Object.freeze({
      shell: "electron",
      platform: process.platform,
      windowControlsOverlay: process.platform === "linux" || process.platform === "darwin",
    }),
  );
}
