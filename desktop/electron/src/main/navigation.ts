// Navigation and link policy.
//
// One policy covers macOS and Linux: only the exact setup page and the current gateway stay in
// the app, a chat credential never reaches the system browser, and no popup is ever created.
//
// Electron's navigation events do not say whether the user caused them. External links should
// open only for a user gesture, so the system browser opens only shortly after
// real input in the window, and at most once a second. Subframes cannot open it: a navigation
// names the frame that started it, but the window-open handler is told no frame. So nothing
// opens while the page has any subframe, or while no frame has focus. The WebUI has none.
import { SETUP_PAGE_URL, SETUP_SCHEME } from "./setup-scheme";

export type LinkAction = "in-app" | "external" | "denied";

export function hasCredentials(url: URL): boolean {
  return url.username !== "" || url.password !== "";
}

export function isSafeExternal(url: URL): boolean {
  return (
    (url.protocol === "http:" || url.protocol === "https:") &&
    url.hostname !== "" &&
    !hasCredentials(url)
  );
}

export const REMOTE_SCHEME = "kohaku-remote";

function sameOrigin(target: URL, other: URL): boolean {
  // `origin` is the string "null" for every opaque origin, so those must never compare equal.
  // The setup and remote schemes are opaque to the URL parser but are real origins in Chromium.
  if (other.protocol === `${SETUP_SCHEME}:` || other.protocol === `${REMOTE_SCHEME}:`) {
    return target.protocol === other.protocol && target.host === other.host;
  }
  return other.origin !== "null" && target.origin === other.origin;
}

export function navigationAllowed(target: URL, selected: URL, setup: URL | null = null): boolean {
  return (
    !hasCredentials(target) &&
    (sameOrigin(target, selected) || (setup !== null && sameOrigin(target, setup)))
  );
}

/** The exact setup page, or any page of the current gateway. */
export function macosNavigationAllowed(target: URL, setup: URL, selected: URL | null): boolean {
  return target.href === setup.href || (selected !== null && navigationAllowed(target, selected));
}

export function classifyLink(target: URL, setup: URL, selected: URL | null): LinkAction {
  if (macosNavigationAllowed(target, setup, selected)) return "in-app";
  // The chat URL's credential must stay inside the app, even if the gateway selection changed
  // while that load was pending.
  if (isSafeExternal(target) && !target.hash.includes("bootstrapSecret=")) return "external";
  return "denied";
}

export function isGatewayPage(target: URL, selected: URL | null): boolean {
  return selected !== null && navigationAllowed(target, selected);
}

/** The gateway whose pages may load in the app. Empty until a gateway is ready. */
export class GatewayOrigin {
  #selected: URL | null = null;

  get current(): URL | null {
    return this.#selected;
  }

  allow(origin: URL): void {
    this.#selected = new URL(origin);
  }

  clear(): void {
    this.#selected = null;
  }
}

/** How long after a click or key press a link may open: Chromium's user activation span. */
export const USER_ACTIVATION_WINDOW = 5_000;
export const EXTERNAL_OPEN_INTERVAL = 1_000;

// Mouse movement, scrolling and releases of keys are not activations.
const ACTIVATING_INPUT = new Set([
  "mouseDown",
  "mouseUp",
  "keyDown",
  "rawKeyDown",
  "gestureTap",
  "touchEnd",
]);

export type NavigationPolicy = {
  gateway: GatewayOrigin;
  openExternal: (url: string) => Promise<unknown>;
  /** Milliseconds on a monotonic clock. */
  now?: () => number;
};

type InputListener = (event: unknown, input: { type: string }) => void;

/** The part of `WebFrameMain` that tells the top frame, which has no parent, from others. */
type FrameLike = { parent: unknown } | null | undefined;

const isSubframe = (frame: FrameLike): boolean => frame != null && frame.parent !== null;

type NavigationDetails = {
  url: string;
  isMainFrame: boolean;
  /** The frame that started the navigation, which for a main-frame one may be a subframe. */
  initiator?: FrameLike;
  preventDefault: () => void;
};

type NavigationListener = (details: NavigationDetails) => void;

export type NavigationContents = {
  on(event: "will-navigate", listener: NavigationListener): unknown;
  on(event: "will-frame-navigate", listener: NavigationListener): unknown;
  on(event: "will-redirect", listener: NavigationListener): unknown;
  on(event: "before-input-event", listener: InputListener): unknown;
  on(event: "input-event", listener: InputListener): unknown;
  setWindowOpenHandler(handler: (details: { url: string }) => { action: "deny" }): void;
  readonly focusedFrame: FrameLike;
  readonly mainFrame: { readonly frames: readonly unknown[] };
};

export function installNavigationPolicy(
  contents: NavigationContents,
  { gateway, openExternal, now = () => performance.now() }: NavigationPolicy,
): void {
  let lastInput = -Infinity;
  let lastOpen = -Infinity;
  const input: InputListener = (_event, { type }) => {
    if (ACTIVATING_INPUT.has(type)) lastInput = now();
  };
  contents.on("before-input-event", input);
  contents.on("input-event", input);

  const setup = new URL(SETUP_PAGE_URL);
  const classify = (url: string): LinkAction => {
    const target = URL.parse(url);
    return target === null ? "denied" : classifyLink(target, setup, gateway.current);
  };
  const open = (url: string): void => {
    // A subframe could be the real source, whichever frame is named or focused.
    if (contents.focusedFrame == null || contents.mainFrame.frames.length > 0) return;
    const time = now();
    if (time - lastInput > USER_ACTIVATION_WINDOW || time - lastOpen < EXTERNAL_OPEN_INTERVAL) {
      return;
    }
    lastOpen = time;
    // A browser that fails to open leaves nothing to recover.
    void openExternal(new URL(url).href).catch(() => {});
  };
  const route = (details: NavigationDetails): void => {
    const action = classify(details.url);
    if (action === "in-app") return;
    details.preventDefault();
    if (action === "external" && details.isMainFrame && !isSubframe(details.initiator)) {
      open(details.url);
    }
  };

  contents.on("will-navigate", route);
  // Main-frame navigations also raise `will-navigate`; handling them here too would open the
  // system browser twice.
  contents.on("will-frame-navigate", (details) => {
    if (!details.isMainFrame) route(details);
  });
  contents.on("will-redirect", route);
  contents.setWindowOpenHandler(({ url }) => {
    if (classify(url) === "external" && !isSubframe(contents.focusedFrame)) open(url);
    return { action: "deny" };
  });
}
