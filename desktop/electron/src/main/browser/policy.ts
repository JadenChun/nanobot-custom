// What the agent's browser may load. The chat window's policy (../navigation.ts) lets only the
// gateway in; this one is nearly the opposite: any website, but nothing of Kohaku's own.
//
// Navigation events are not enough. CDP `Page.navigate` to `file:` loads without firing
// `will-navigate`, and `fetch`, iframes and WebSockets are not navigations at all. So the rules
// run in three places: the network layer of the browser session (every request), the CDP filter
// (before a navigation is sent, for a clear error) and the navigation events (page-initiated).

import { isIP } from "node:net";
import { SETUP_SCHEME } from "../setup-scheme";

/** Schemes a request may use. Anything else (`file`, `chrome`, `devtools`, setup...) is refused. */
const REQUEST_SCHEMES: ReadonlySet<string> = new Set([
  "http:",
  "https:",
  "ws:",
  "wss:",
  "data:",
  "blob:",
  "about:",
]);

const DEFAULT_PORTS: Readonly<Record<string, number>> = {
  "http:": 80,
  "ws:": 80,
  "https:": 443,
  "wss:": 443,
};

/** The groups of an IPv6 address as eight 16-bit numbers, or null when it is not one. */
function ipv6Groups(address: string): number[] | null {
  if (isIP(address) !== 6) return null;
  let text = address;
  // A trailing dotted quad is two groups.
  const quad = /^(.*:)(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(text);
  if (quad) {
    const [, head, a, b, c, d] = quad;
    const high = (Number(a) << 8) | Number(b);
    const low = (Number(c) << 8) | Number(d);
    text = `${head}${high.toString(16)}:${low.toString(16)}`;
  }
  const [left = "", right, extra] = text.split("::");
  if (extra !== undefined) return null;
  const front = left === "" ? [] : left.split(":");
  const back = right === undefined || right === "" ? [] : right.split(":");
  const missing = 8 - front.length - back.length;
  if (right === undefined ? missing !== 0 : missing < 1) return null;
  const groups = [...front, ...Array<string>(right === undefined ? 0 : missing).fill("0"), ...back];
  return groups.map((group) => Number.parseInt(group, 16));
}

function ipv4Loopback(address: string): boolean {
  // `127.0.0.0/8` is loopback; `0.0.0.0/8` reaches the local machine on Linux and macOS.
  const first = Number(address.split(".")[0]);
  return first === 127 || first === 0;
}

/**
 * Whether a host name reaches this machine. The URL parser has already turned numeric forms
 * (`2130706433`, `0x7f.1`, `127.1`) into dotted decimal, so only canonical forms arrive here.
 */
export function isLoopbackHost(hostname: string): boolean {
  let host = hostname.toLowerCase();
  if (host.startsWith("[") && host.endsWith("]")) host = host.slice(1, -1);
  if (host.endsWith(".")) host = host.slice(0, -1);
  // Chromium resolves every `*.localhost` name to loopback without asking DNS.
  if (host === "localhost" || host.endsWith(".localhost")) return true;
  if (isIP(host) === 4) return ipv4Loopback(host);
  const groups = ipv6Groups(host);
  if (groups === null) return false;
  const [g0, g1, g2, g3, g4, g5, g6, g7] = groups as [number, number, number, number, number, number, number, number];
  const leadingZero = g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0;
  if (leadingZero && g5 === 0 && g6 === 0 && (g7 === 1 || g7 === 0)) return true; // ::1 and ::
  // IPv4-mapped (::ffff:a.b.c.d) and the deprecated IPv4-compatible form (::a.b.c.d).
  if (leadingZero && (g5 === 0xffff || g5 === 0)) {
    return ipv4Loopback(`${g6 >> 8}.${g6 & 255}.${g7 >> 8}.${g7 & 255}`);
  }
  return false;
}

export type BrowserPolicyConfig = {
  /** Ports of Kohaku's own services (the gateway, this app's bridge) on any loopback alias. */
  protectedLoopbackPorts: () => Iterable<number>;
  /** Exact `host:port` pairs for services that listen on a non-loopback address. */
  protectedHostPorts?: () => Iterable<string>;
};

export class BrowserUrlPolicy {
  readonly #config: BrowserPolicyConfig;

  constructor(config: BrowserPolicyConfig) {
    this.#config = config;
  }

  /** The network-layer rule: applies to every request the browser session makes. */
  requestAllowed(raw: string): boolean {
    const url = URL.parse(raw);
    if (url === null) return false;
    if (url.protocol === `${SETUP_SCHEME}:` || !REQUEST_SCHEMES.has(url.protocol)) return false;
    if (url.username !== "" || url.password !== "") return false;
    if (url.hostname === "") return true; // data:, blob:, about:
    return !this.#isProtected(url);
  }

  /**
   * The host name to look up before an otherwise allowed request goes out: a public name can
   * point at this machine (`localtest.me`). Null unless the port is one of Kohaku's own, so
   * ordinary requests cost no extra lookup.
   */
  nameToResolve(raw: string): string | null {
    const url = URL.parse(raw);
    if (url === null || url.hostname === "") return null;
    const host = url.hostname.replace(/^\[|\]$/g, "");
    if (isIP(host) !== 0) return null;
    const port = url.port !== "" ? Number(url.port) : DEFAULT_PORTS[url.protocol];
    for (const protectedPort of this.#config.protectedLoopbackPorts()) {
      if (protectedPort === port) return host;
    }
    return null;
  }

  /** The same request once its name is known to mean `address`. */
  requestAllowedAt(raw: string, address: string): boolean {
    const url = URL.parse(raw);
    if (url === null) return false;
    url.hostname = isIP(address) === 6 ? `[${address}]` : address;
    return this.requestAllowed(url.href);
  }

  /** What a top-level navigation may open: a website or the blank page. */
  navigationAllowed(raw: string): boolean {
    const url = URL.parse(raw);
    if (url === null || !this.requestAllowed(raw)) return false;
    if (url.protocol === "about:") return url.href === "about:blank";
    return url.protocol === "http:" || url.protocol === "https:";
  }

  #isProtected(url: URL): boolean {
    const port = url.port !== "" ? Number(url.port) : DEFAULT_PORTS[url.protocol];
    if (port === undefined) return false;
    if (isLoopbackHost(url.hostname)) {
      for (const protectedPort of this.#config.protectedLoopbackPorts()) {
        if (protectedPort === port) return true;
      }
    }
    const host = url.hostname.toLowerCase().replace(/\.$/, "");
    for (const entry of this.#config.protectedHostPorts?.() ?? []) {
      if (entry.toLowerCase() === `${host}:${port}`) return true;
    }
    return false;
  }
}

// ---- Electron wiring. Structural types keep these testable without Electron.

type RequestDetails = { url: string; resourceType?: string };
type RequestCallback = (response: { cancel: boolean }) => void;

type ResolvedHost = { endpoints: { address: string }[] };

type DownloadItem = { cancel(): void; getURL(): string };

export type BrowserSessionLike = {
  webRequest: {
    onBeforeRequest(listener: (details: RequestDetails, callback: RequestCallback) => void): void;
  };
  resolveHost(host: string): Promise<ResolvedHost>;
  setPermissionRequestHandler(
    handler: ((contents: unknown, permission: string, callback: (granted: boolean) => void) => void) | null,
  ): void;
  setPermissionCheckHandler(handler: ((contents: unknown, permission: string) => boolean) | null): void;
  on(
    event: "will-download",
    listener: (event: unknown, item: DownloadItem, contents: unknown) => void,
  ): unknown;
};

/** Permissions the browser session grants. Everything else is denied in v1. */
export const GRANTED_PERMISSIONS: ReadonlySet<string> = new Set(["clipboard-sanitized-write", "fullscreen"]);

export type SessionPolicyHooks = {
  /** A page tried to download a file. The download is cancelled. `contents` started it. */
  onDownloadBlocked?: (url: string, contents: unknown) => void;
};

export function installBrowserSessionPolicy(
  browserSession: BrowserSessionLike,
  policy: BrowserUrlPolicy,
  { onDownloadBlocked }: SessionPolicyHooks = {},
): void {
  browserSession.webRequest.onBeforeRequest((details, callback) => {
    const { url } = details;
    if (!policy.requestAllowed(url)) return callback({ cancel: true });
    const name = policy.nameToResolve(url);
    if (name === null) return callback({ cancel: false });
    // A name that cannot be looked up is refused: this is one of Kohaku's own ports.
    browserSession.resolveHost(name).then(
      ({ endpoints }) => {
        const allowed = endpoints.every(({ address }) => policy.requestAllowedAt(url, address));
        callback({ cancel: endpoints.length === 0 || !allowed });
      },
      () => callback({ cancel: true }),
    );
  });
  browserSession.setPermissionRequestHandler((_contents, permission, callback) => {
    callback(GRANTED_PERMISSIONS.has(permission));
  });
  browserSession.setPermissionCheckHandler((_contents, permission) =>
    GRANTED_PERMISSIONS.has(permission),
  );
  browserSession.on("will-download", (_event, item, contents) => {
    const url = item.getURL();
    item.cancel();
    onDownloadBlocked?.(url, contents);
  });
}

type NavigationDetails = { url: string; isMainFrame: boolean; preventDefault: () => void };
type NavigationListener = (details: NavigationDetails) => void;

export type BrowserContentsLike = {
  on(event: "will-navigate" | "will-frame-navigate" | "will-redirect", listener: NavigationListener): unknown;
  setWindowOpenHandler(handler: (details: { url: string }) => { action: "deny" }): void;
  loadURL(url: string): Promise<unknown>;
};

/**
 * Page-initiated navigations. A popup is never created: when the address passes the rules the
 * same view loads it, which keeps v1 to one tab per session.
 */
export function installBrowserContentsPolicy(
  contents: BrowserContentsLike,
  policy: BrowserUrlPolicy,
): void {
  const route: NavigationListener = (details) => {
    const allowed = details.isMainFrame
      ? policy.navigationAllowed(details.url)
      : policy.requestAllowed(details.url);
    if (!allowed) details.preventDefault();
  };
  contents.on("will-navigate", route);
  contents.on("will-frame-navigate", route);
  contents.on("will-redirect", route);
  contents.setWindowOpenHandler(({ url }) => {
    if (policy.navigationAllowed(url)) void contents.loadURL(url).catch(() => {});
    return { action: "deny" };
  });
}
