import { useEffect, useState } from "react";

import { usePageVisibility } from "@/hooks/usePageVisibility";
import { desktopBrowserApi, isLocalDesktopShell } from "@/lib/desktop-host";
import type { BrowserViewLifecycleState, BrowserViewState } from "@/lib/types";
import { useOptionalClient } from "@/providers/ClientProvider";

export interface BrowserViews {
  /** The gateway has a Kohaku Desktop browser host. */
  gatewayAvailable: boolean;
  views: readonly BrowserViewState[];
}

const NONE: BrowserViews = { gatewayAvailable: false, views: [] };

/**
 * The in-app browser's pages as the gateway reports them.
 *
 * Subscribed on Desktop when the browser bridge is present, and on non-Desktop/Mobile clients
 * (stream-only mode). Desktop shells without the browser bridge do not subscribe.
 */
export function useBrowserViews(): BrowserViews {
  const client = useOptionalClient()?.client ?? null;
  const [state, setState] = useState<BrowserViews>(NONE);
  const supported = client !== null
    && typeof client.onBrowserViews === "function"
    && typeof client.subscribeBrowserViews === "function"
    && (!isLocalDesktopShell() || desktopBrowserApi() !== null);

  useEffect(() => {
    if (!supported || client === null) {
      setState(NONE);
      return undefined;
    }
    const off = client.onBrowserViews((event) => {
      // `null`: the socket reopened. Keep the last pages until the snapshot that follows the
      // re-subscribe, so a brief reconnect does not unmount an open Browser tab.
      if (event === null) return;
      setState({ gatewayAvailable: event.available, views: event.views });
    });
    const unsubscribe = client.subscribeBrowserViews();
    return () => {
      off();
      unsubscribe();
    };
  }, [client, supported]);

  return state;
}

/**
 * Whether this desktop app can show the native view: it has the bridge and the gateway knows
 * where the browser host is. Asked again when the gateway's answer changes.
 */
export function useDesktopBrowserAvailable(gatewayAvailable: boolean): boolean {
  const [available, setAvailable] = useState(false);
  useEffect(() => {
    const api = desktopBrowserApi();
    if (api === null || !gatewayAvailable) {
      setAvailable(false);
      return undefined;
    }
    let current = true;
    api.available().then(
      (value) => current && setAvailable(value),
      () => current && setAvailable(false),
    );
    return () => {
      current = false;
    };
  }, [gatewayAvailable]);
  return available;
}

export function browserViewStatus(view: BrowserViewState): BrowserViewLifecycleState {
  if (view.state) return view.state;
  if (view.crashed) return "crashed";
  if (view.user_control) return "paused";
  if (view.loading) return "working";
  return "idle";
}

interface FrameState {
  sessionKey: string;
  viewId: string;
  frame: string;
  ts: number;
}

/**
 * Session-scoped JPEG stream for one in-app browser view.
 * Subscribes only while `active` and the page is visible, and drops frames for any other session
 * or view. Returns a `data:image/jpeg;base64,...` URL or null.
 */
export function useBrowserViewFrame(
  sessionKey: string | null,
  viewId: string | null,
  active: boolean,
): string | null {
  const client = useOptionalClient()?.client ?? null;
  const visible = usePageVisibility();
  const [state, setState] = useState<FrameState | null>(null);
  const canSubscribe = client !== null
    && typeof client.subscribeBrowserViewFrames === "function"
    && typeof client.onBrowserViewFrame === "function";

  useEffect(() => {
    setState(null);
    if (!canSubscribe || !client || !sessionKey || !viewId || !active || !visible) {
      return undefined;
    }
    const off = client.onBrowserViewFrame((event) => {
      if (event === null) {
        setState(null);
        return;
      }
      if (event.session !== sessionKey || event.view_id !== viewId) return;
      setState((prev) => {
        if (prev && prev.sessionKey === sessionKey && prev.viewId === viewId && event.ts < prev.ts) {
          return prev;
        }
        return { sessionKey, viewId, frame: event.jpeg_b64, ts: event.ts };
      });
    });
    const unsubscribe = client.subscribeBrowserViewFrames(sessionKey);
    return () => {
      off();
      unsubscribe();
    };
  }, [active, canSubscribe, client, sessionKey, viewId, visible]);

  if (!active || !sessionKey || !viewId || !state) return null;
  if (state.sessionKey !== sessionKey || state.viewId !== viewId) return null;
  return `data:image/jpeg;base64,${state.frame}`;
}
