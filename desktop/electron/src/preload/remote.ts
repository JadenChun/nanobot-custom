import { contextBridge, ipcRenderer } from "electron";

if (process.isMainFrame && location.protocol === "kohaku-remote:") {
  const call = (op: string, id = 0, data?: unknown) => ipcRenderer.invoke("gateway-client", op, id, data);
  contextBridge.exposeInMainWorld("kohakuGateway", {
    name: location.host,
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
