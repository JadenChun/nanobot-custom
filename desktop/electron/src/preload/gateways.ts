import { contextBridge, ipcRenderer } from "electron";

if (process.isMainFrame && location.origin === "kohaku-gateway://picker") {
  contextBridge.exposeInMainWorld("gateways", {
    invoke: (action: string, ...args: string[]) => ipcRenderer.invoke("gateway-picker", action, ...args),
    onDisconnect: (callback: () => void) => { ipcRenderer.on("gateway-disconnected", () => callback()); },
    listen: (callback: (message: string, login: boolean, busy: boolean) => void) => {
      ipcRenderer.on("gateway-progress", (_, message, login, busy) => callback(message, login, busy));
    },
  });
}
