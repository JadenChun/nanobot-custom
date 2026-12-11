// Which bridge a page gets. One window moves between the setup page and gateway pages, so each
// preload checks the origin of the document it runs in. Free of imports that a sandboxed
// preload could not load.

/** Matches SETUP_PAGE_URL in ../main/setup-scheme.ts. */
export const SETUP_ORIGIN = "kohaku-setup://app";

export type Bridge = "setup" | "desktop" | null;

/** `origin` is `location.origin`. */
export function preloadBridge(origin: string): Bridge {
  if (origin === SETUP_ORIGIN) return "setup";
  const url = URL.parse(origin);
  if (url === null || (url.protocol !== "http:" && url.protocol !== "https:")) return null;
  const { hostname } = url;
  const loopback =
    hostname === "localhost" || hostname === "[::1]" || /^127(\.\d{1,3}){3}$/.test(hostname);
  return loopback ? "desktop" : null;
}
