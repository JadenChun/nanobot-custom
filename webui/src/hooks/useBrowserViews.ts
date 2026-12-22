import { useEffect, useState } from "react";

import { desktopBrowserApi } from "@/lib/desktop-host";
import type { BrowserViewState } from "@/lib/types";
import { useOptionalClient } from "@/providers/ClientProvider";

export interface BrowserViews {
  /** The gateway has a Kohaku Desktop browser host. */
  gatewayAvailable: boolean;
  views: readonly BrowserViewState[];
}

const NONE: BrowserViews = { gatewayAvailable: false, views: [] };

/**
 * The in-app browser's pages as the gateway reports them. Costs nothing unless this window is
 * the desktop app, because only it can show a native view.
 */
export function useBrowserViews(): BrowserViews {
  const client = useOptionalClient()?.client ?? null;
  const [state, setState] = useState<BrowserViews>(NONE);
  const supported = client !== null && desktopBrowserApi() !== null;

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
