// The window's preload. It runs on every page the window shows, so it checks where it is.
import { contextBridge, ipcRenderer } from "electron";
import { preloadBridge } from "./bridge-origin";
import { createSetupBridge } from "./setup-bridge";

if (preloadBridge(location.origin) === "setup") {
  contextBridge.exposeInMainWorld("kohakuSetup", createSetupBridge(ipcRenderer));
  contextBridge.exposeInMainWorld("kohakuGateway", {
    name: "This computer",
    choose: () => ipcRenderer.send("choose-gateway"),
  });
}
