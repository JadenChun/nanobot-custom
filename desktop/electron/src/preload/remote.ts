import { contextBridge, ipcRenderer } from "electron";
import { desktopBridge } from "./desktop";

if (process.isMainFrame && location.protocol === "kohaku-remote:" && location.pathname === "/index.html") {
  contextBridge.exposeInMainWorld("kohakuDesktop", { ...desktopBridge, remoteGateway: true });
  const call = (op: string, id = 0, data?: unknown) => ipcRenderer.invoke("gateway-client", op, id, data);
  let name = location.hostname.split(".")[0]!;
  const listeners = new Set<(name: string) => void>();
  ipcRenderer.on("gateway-name", (_, value: string) => {
    name = value;
    for (const listener of listeners) listener(name);
  });
  contextBridge.exposeInMainWorld("kohakuGateway", {
    name,
    onName: (listener: (name: string) => void) => {
      listeners.add(listener);
      listener(name);
      return () => { listeners.delete(listener); };
    },
    choose: () => ipcRenderer.send("choose-gateway"),
  });
  contextBridge.exposeInMainWorld("nanobotMobileTransport", {
    onEvent: async (callback: (event: unknown) => void) => {
      const receive = (_: unknown, event: unknown) => callback(event);
      ipcRenderer.on("gateway-event", receive);
      return () => { ipcRenderer.removeListener("gateway-event", receive); };
    },
    http: (request: unknown) => call("http", 0, request),
    cancel: (id: number) => call("cancel", id),
    refresh: () => call("refresh"),
    wsOpen: () => call("open"),
    wsSend: (id: number, data: Uint8Array) => call("send", id, data),
    wsClose: (id: number) => call("close", id),
    wsPing: (id: number) => call("ping", id),
    wsRefreshAuth: (id: number) => call("auth", id),
  });
  ipcRenderer.on("gateway-resume", () => window.dispatchEvent(new Event("kohaku-native-resume")));
}
