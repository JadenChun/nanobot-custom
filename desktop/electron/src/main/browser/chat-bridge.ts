// The chat page's way to the in-app browser. The WebUI's Browser tab owns an empty placeholder;
// it tells main where that placeholder is, and main moves the session's native view there. The
// theme bridge (../theme.ts) is the precedent: only the current gateway's top frame may speak,
// and every message is validated again here whatever the preload did.

import {
  BROWSER_AVAILABLE_CHANNEL,
  BROWSER_OPEN_CHANNEL,
  BROWSER_CONTROL_CHANNEL,
  BROWSER_NAVIGATE_CHANNEL,
  BROWSER_PLACE_CHANNEL,
  parseControl,
  parseNavigate,
  parsePlace,
  type BrowserEvent,
} from "../../shared/browser";
import { isGatewayPage, type GatewayOrigin } from "../navigation";
import type { BrowserHost, Rect } from "./host";
import type { ViewEvent, ViewState } from "./types";

type Sender = { senderFrame?: { url: string; parent: unknown } | null };

export type ChatBridgeDeps = {
  ipcMain: {
    on(channel: string, listener: (event: Sender, value: unknown) => void): unknown;
    handle(channel: string, listener: (event: Sender, value?: unknown) => unknown): unknown;
  };
  gateway: Pick<GatewayOrigin, "current">;
  host: Pick<
    BrowserHost,
    | "openUserPage"
    | "viewIdFor"
    | "showInMain"
    | "parkView"
    | "navigate"
    | "setUserControl"
    | "getView"
    | "capture"
    | "subscribe"
    | "onScreen"
  >;
  /** True once the gateway knows where the browser host is. */
  available: () => boolean;
  /** The chat page's zoom factor: CSS pixels times this are window pixels. */
  zoomFactor: () => number;
  /** Delivers an event to the chat page. */
  send: (event: BrowserEvent) => void;
  /** How long the page must be still before its picture is refreshed. */
  stillDelayMs?: number;
};

/** Larger pictures are dropped rather than sent over IPC. */
export const MAX_STILL_LENGTH = 2_000_000;
const DEFAULT_STILL_DELAY_MS = 500;
const MIN_ZOOM = 0.25;
const MAX_ZOOM = 5;

function fromGatewayTopFrame(event: Sender, gateway: Pick<GatewayOrigin, "current">): boolean {
  const frame = event.senderFrame;
  if (!frame || frame.parent !== null) return false;
  const url = URL.parse(frame.url);
  return url !== null && isGatewayPage(url, gateway.current);
}

function stateEvent(view: ViewState, still?: string | null): BrowserEvent {
  return {
    session_key: view.session_key,
    view_id: view.view_id,
    url: view.url,
    title: view.title,
    loading: view.loading,
    can_go_back: view.can_go_back,
    can_go_forward: view.can_go_forward,
    user_control: view.user_control,
    crashed: view.crashed,
    ...(still !== undefined ? { still } : {}),
  };
}

export function installBrowserChatBridge(deps: ChatBridgeDeps): { dispose(): void } {
  const { ipcMain, gateway, host } = deps;
  const delay = deps.stillDelayMs ?? DEFAULT_STILL_DELAY_MS;
  // The latest picture of each on-screen view, kept so hiding never waits for a capture.
  const stills = new Map<string, string>();
  const timers = new Map<string, ReturnType<typeof setTimeout>>();
  // Views whose picture the panel is showing right now.
  const stillShown = new Set<string>();

  const scheduleStill = (viewId: string): void => {
    const pending = timers.get(viewId);
    if (pending !== undefined) clearTimeout(pending);
    timers.set(
      viewId,
      setTimeout(() => {
        timers.delete(viewId);
        void host.capture(viewId).then((picture) => {
          if (picture === null) return;
          if (picture.length > MAX_STILL_LENGTH) stills.delete(viewId);
          else stills.set(viewId, picture);
        });
      }, delay),
    );
  };

  const unsubscribe = host.subscribe((event: ViewEvent) => {
    if (event.type === "view_closed") {
      stills.delete(event.view_id);
      stillShown.delete(event.view_id);
      const timer = timers.get(event.view_id);
      if (timer !== undefined) clearTimeout(timer);
      timers.delete(event.view_id);
      deps.send({ closed: true, session_key: event.session_key, view_id: event.view_id });
      return;
    }
    if (event.type === "download_blocked") return;
    const view = event.view;
    if (!view.loading && host.onScreen(view.view_id)) scheduleStill(view.view_id);
    deps.send(stateEvent(view, stillShown.has(view.view_id) ? (stills.get(view.view_id) ?? null) : undefined));
  });

  ipcMain.handle(BROWSER_AVAILABLE_CHANNEL, (event) =>
    fromGatewayTopFrame(event, gateway) && deps.available(),
  );

  ipcMain.handle(BROWSER_OPEN_CHANNEL, (event, value) => {
    if (!fromGatewayTopFrame(event, gateway) || !deps.available()) return null;
    const message = parseNavigate(value);
    if (message?.action !== "go" || !message.url) return null;
    return host.openUserPage(message.session_key, message.url).catch(() => null);
  });

  ipcMain.on(BROWSER_PLACE_CHANNEL, (event, value) => {
    if (!fromGatewayTopFrame(event, gateway)) return;
    const message = parsePlace(value);
    if (message === null) return;
    const viewId = host.viewIdFor(message.session_key);
    if (viewId === undefined) return;
    const view = host.getView(viewId);
    if (view === undefined) return;

    if (message.visible) {
      const zoom = Math.min(Math.max(deps.zoomFactor(), MIN_ZOOM), MAX_ZOOM);
      const rect: Rect = {
        x: message.rect.x * zoom,
        y: message.rect.y * zoom,
        width: message.rect.width * zoom,
        height: message.rect.height * zoom,
      };
      if (!host.showInMain(viewId, rect)) host.parkView(viewId);
      if (stillShown.delete(viewId)) deps.send(stateEvent(view, null));
      else if (host.onScreen(viewId) && !view.loading && !stills.has(viewId)) scheduleStill(viewId);
      return;
    }

    host.parkView(viewId);
    if (!message.still) {
      if (stillShown.delete(viewId)) deps.send(stateEvent(view, null));
      return;
    }
    stillShown.add(viewId);
    deps.send(stateEvent(view, stills.get(viewId) ?? null));
  });

  ipcMain.on(BROWSER_NAVIGATE_CHANNEL, (event, value) => {
    if (!fromGatewayTopFrame(event, gateway)) return;
    const message = parseNavigate(value);
    if (message === null) return;
    const viewId = host.viewIdFor(message.session_key);
    if (viewId === undefined) return;
    host.navigate(viewId, message.action, message.url);
  });

  ipcMain.on(BROWSER_CONTROL_CHANNEL, (event, value) => {
    if (!fromGatewayTopFrame(event, gateway)) return;
    const message = parseControl(value);
    if (message === null) return;
    const viewId = host.viewIdFor(message.session_key);
    if (viewId === undefined) return;
    void host.setUserControl(viewId, message.held);
  });

  return {
    dispose: () => {
      unsubscribe();
      for (const timer of timers.values()) clearTimeout(timer);
      timers.clear();
    },
  };
}
