import { describe, expect, it, vi } from "vitest";
import {
  classifyLink,
  EXTERNAL_OPEN_INTERVAL,
  GatewayOrigin,
  installNavigationPolicy,
  isGatewayPage,
  macosNavigationAllowed,
  navigationAllowed,
  type NavigationContents,
  USER_ACTIVATION_WINDOW,
} from "../src/main/navigation";
import { SETUP_PAGE_URL } from "../src/main/setup-scheme";

const url = (value: string): URL => new URL(value);
const setup = url(SETUP_PAGE_URL);

describe("navigation policy", () => {
  it("macos_policy_allows_only_setup_and_the_current_gateway", () => {
    const old = url("http://127.0.0.1:18880/");
    const current = url("http://127.0.0.1:18881/");

    expect(macosNavigationAllowed(setup, setup, null)).toBe(true);
    expect(macosNavigationAllowed(current, setup, null)).toBe(false);
    expect(macosNavigationAllowed(current, setup, current)).toBe(true);
    expect(macosNavigationAllowed(old, setup, current)).toBe(false);
    expect(macosNavigationAllowed(new URL("other.html", setup), setup, current)).toBe(false);
  });

  it("link_classification_separates_in_app_external_and_denied", () => {
    const gateway = url("http://127.0.0.1:18881/");
    const classify = (target: string, selected: URL | null) =>
      classifyLink(url(target), setup, selected);

    for (const target of [
      SETUP_PAGE_URL,
      "http://127.0.0.1:18881/",
      "http://127.0.0.1:18881/chat?x=1#/?bootstrapSecret=s",
    ]) {
      expect(classify(target, gateway), target).toBe("in-app");
    }
    for (const target of [
      "https://github.com/example/repo/pull/1",
      "http://example.invalid/path?q=1#section",
      "HTTPS://EXAMPLE.INVALID/",
      // Another port is another origin, including on loopback.
      "http://127.0.0.1:3000/",
    ]) {
      expect(classify(target, gateway), target).toBe("external");
      expect(classify(target, null), target).toBe("external");
    }
    for (const target of [
      "file:///etc/passwd",
      "javascript:alert(1)",
      "data:text/html,hello",
      "about:blank",
      "blob:https://example.invalid/id",
      "mailto:someone@example.invalid",
      "vscode://file/tmp/a",
      "kohaku-setup://app/other.html",
      "kohaku-setup://app/",
      "ftp://example.invalid/",
      "ws://example.invalid/",
      "https://user@example.invalid/",
      "http://user@127.0.0.1:18881/",
    ]) {
      expect(classify(target, gateway), target).toBe("denied");
    }
    // A chat URL that no longer matches the selection must not carry its credential into the
    // system browser.
    const chat = "http://127.0.0.1:18881/#/?bootstrapSecret=s";
    expect(classify(chat, null)).toBe("denied");
    expect(classify(chat, url("http://127.0.0.1:18882/"))).toBe("denied");
  });

  it("navigation_allows_matching_kohaku_remote_origin_only", () => {
    const selected = url("kohaku-remote://desktop.example.ts.net/");
    const same = url("kohaku-remote://desktop.example.ts.net/index.html");
    const otherHost = url("kohaku-remote://other.example.ts.net/index.html");
    const external = url("https://example.invalid/");

    expect(classifyLink(same, setup, selected)).toBe("in-app");
    expect(classifyLink(otherHost, setup, selected)).toBe("denied");
    expect(classifyLink(external, setup, selected)).toBe("external");
    expect(classifyLink(same, setup, null)).toBe("denied");
    expect(isGatewayPage(same, selected)).toBe(true);
    expect(isGatewayPage(otherHost, selected)).toBe(false);
  });

  it("navigation_rejects_credentials_even_for_selected_origin", () => {
    const selected = url("http://127.0.0.1:8765/");
    const credentialed = url("http://127.0.0.1:8765/chat");
    credentialed.username = "user";
    credentialed.password = "x";
    expect(navigationAllowed(credentialed, selected)).toBe(false);
    expect(navigationAllowed(url("http://127.0.0.1:8765/chat"), selected)).toBe(true);
  });

  it("navigation_allows_the_setup_origin_only", () => {
    const selected = url("http://127.0.0.1:8765/");
    expect(navigationAllowed(url("kohaku-setup://app/other.html"), selected, setup)).toBe(true);
    expect(navigationAllowed(url("kohaku-setup://evil/index.html"), selected, setup)).toBe(false);
    expect(navigationAllowed(url("https://example.invalid/"), selected, setup)).toBe(false);
  });

  it("navigation_does_not_allow_foreign_or_non_http_origins", () => {
    const selected = url("http://127.0.0.1:8765/");
    for (const target of ["https://example.invalid/", "file:///tmp/a", "javascript:alert(1)"]) {
      expect(navigationAllowed(url(target), selected), target).toBe(false);
    }
  });

  it("never treats two opaque origins as the same", () => {
    // Both have the `origin` string "null".
    expect(navigationAllowed(url("data:text/html,a"), url("file:///tmp/a"))).toBe(false);
    expect(navigationAllowed(url("file:///tmp/a"), url("file:///tmp/a"))).toBe(false);
  });

  it("follows the gateway holder", () => {
    const gateway = new GatewayOrigin();
    const page = url("http://127.0.0.1:8765/chat");
    expect(isGatewayPage(page, gateway.current)).toBe(false);
    gateway.allow(url("http://127.0.0.1:8765/"));
    expect(isGatewayPage(page, gateway.current)).toBe(true);
    expect(isGatewayPage(setup, gateway.current)).toBe(false);
    gateway.clear();
    expect(isGatewayPage(page, gateway.current)).toBe(false);
  });
});

type Event = "will-navigate" | "will-frame-navigate" | "will-redirect";
type Frame = { parent: object | null };
type Details = {
  url: string;
  isMainFrame: boolean;
  initiator?: Frame | null;
  preventDefault: () => void;
};

const topFrame: Frame = { parent: null };
const subframe: Frame = { parent: topFrame };

type InputEventName = "before-input-event" | "input-event";

function install() {
  const listeners = new Map<string, (...args: never[]) => void>();
  let openHandler: ((details: { url: string }) => { action: "deny" }) | undefined;
  const focus: { frame: Frame | null } = { frame: topFrame };
  const mainFrame: { frames: Frame[] } = { frames: [] };
  const contents = {
    mainFrame,
    get focusedFrame() {
      return focus.frame;
    },
    on(event: string, listener: (...args: never[]) => void) {
      listeners.set(event, listener);
    },
    setWindowOpenHandler(handler: (details: { url: string }) => { action: "deny" }) {
      openHandler = handler;
    },
  } as NavigationContents;
  const gateway = new GatewayOrigin();
  gateway.allow(url("http://127.0.0.1:8765/"));
  const openExternal = vi.fn(async (_url: string) => {});
  let time = 100_000;
  installNavigationPolicy(contents, { gateway, openExternal, now: () => time });

  const input = (type: string, event: InputEventName = "input-event") => {
    const listener = listeners.get(event) as (event: unknown, input: { type: string }) => void;
    listener({}, { type });
  };

  return {
    gateway,
    openExternal,
    input,
    focus,
    mainFrame,
    /** A click, long enough after any earlier open for the rate limit to have passed. */
    click() {
      time += EXTERNAL_OPEN_INTERVAL;
      input("mouseDown");
    },
    advance(milliseconds: number) {
      time += milliseconds;
    },
    emit(event: Event, target: string, isMainFrame = true, initiator?: Frame | null) {
      const preventDefault = vi.fn();
      const listener = listeners.get(event) as (details: Details) => void;
      listener({ url: target, isMainFrame, initiator, preventDefault });
      return preventDefault;
    },
    openWindow: (target: string) => openHandler!({ url: target }),
  };
}

describe("installed navigation policy", () => {
  const events: Event[] = ["will-navigate", "will-redirect"];

  it("lets in-app navigations through", () => {
    const { emit, openExternal } = install();
    for (const event of [...events, "will-frame-navigate" as const]) {
      for (const target of [SETUP_PAGE_URL, "http://127.0.0.1:8765/chat"]) {
        expect(emit(event, target)).not.toHaveBeenCalled();
        expect(emit(event, target, false)).not.toHaveBeenCalled();
      }
    }
    expect(openExternal).not.toHaveBeenCalled();
  });

  it("sends safe off-site main-frame navigations to the system browser", () => {
    for (const event of events) {
      const { emit, openExternal, click } = install();
      click();
      expect(emit(event, "https://example.invalid/a")).toHaveBeenCalledOnce();
      expect(openExternal).toHaveBeenCalledExactlyOnceWith("https://example.invalid/a");
    }
  });

  it("opens the browser once when both main-frame events fire", () => {
    const { emit, openExternal, click } = install();
    click();
    emit("will-frame-navigate", "https://example.invalid/");
    emit("will-navigate", "https://example.invalid/");
    expect(openExternal).toHaveBeenCalledOnce();
  });

  it("blocks subframes without opening the browser", () => {
    const { emit, openExternal, click } = install();
    click();
    for (const event of ["will-frame-navigate", "will-redirect"] as const) {
      expect(emit(event, "https://example.invalid/", false)).toHaveBeenCalledOnce();
    }
    expect(openExternal).not.toHaveBeenCalled();
  });

  it("blocks unsafe and unparseable targets", () => {
    const { emit, openExternal, openWindow, click } = install();
    click();
    for (const target of ["file:///etc/passwd", "javascript:alert(1)", "not a url", ""]) {
      expect(emit("will-navigate", target), target).toHaveBeenCalledOnce();
      expect(openWindow(target), target).toEqual({ action: "deny" });
    }
    expect(openExternal).not.toHaveBeenCalled();
  });

  it("never creates a window", () => {
    const { openExternal, openWindow, click } = install();
    click();
    expect(openWindow("http://127.0.0.1:8765/chat")).toEqual({ action: "deny" });
    expect(openExternal).not.toHaveBeenCalled();
    expect(openWindow("https://example.invalid/")).toEqual({ action: "deny" });
    expect(openExternal).toHaveBeenCalledExactlyOnceWith("https://example.invalid/");
  });

  it("reads the gateway selection at navigation time", () => {
    const { gateway, emit, openExternal, click } = install();
    click();
    gateway.clear();
    expect(emit("will-navigate", "http://127.0.0.1:8765/#/?bootstrapSecret=s")).toHaveBeenCalled();
    expect(openExternal).not.toHaveBeenCalled();
  });

  it("tolerates a browser that fails to open", async () => {
    const { openExternal, openWindow, click } = install();
    click();
    openExternal.mockRejectedValueOnce(new Error("no browser"));
    expect(openWindow("https://example.invalid/")).toEqual({ action: "deny" });
    await Promise.resolve();
  });

  it("does not open the browser for a redirect to a chat credential URL", () => {
    const { gateway, emit, openExternal, openWindow, click } = install();
    // The selection moved on while this load was pending.
    gateway.clear();
    click();
    const chat = "http://127.0.0.1:8765/#/?bootstrapSecret=s";
    expect(emit("will-redirect", chat)).toHaveBeenCalledOnce();
    expect(openWindow(chat)).toEqual({ action: "deny" });
    expect(openExternal).not.toHaveBeenCalled();
  });

  it("opens links only shortly after real input", () => {
    const { emit, openExternal, openWindow, input, advance } = install();
    // A script with no input at all.
    expect(emit("will-navigate", "https://example.invalid/")).toHaveBeenCalledOnce();
    openWindow("https://example.invalid/");
    for (const type of ["mouseMove", "mouseWheel", "keyUp", "char"]) input(type);
    openWindow("https://example.invalid/");
    expect(openExternal).not.toHaveBeenCalled();

    input("mouseDown");
    advance(USER_ACTIVATION_WINDOW);
    openWindow("https://example.invalid/at-the-limit");
    expect(openExternal).toHaveBeenCalledExactlyOnceWith("https://example.invalid/at-the-limit");

    input("mouseDown");
    advance(USER_ACTIVATION_WINDOW + 1);
    openWindow("https://example.invalid/too-late");
    expect(openExternal).toHaveBeenCalledOnce();
  });

  it("counts keyboard input from either event", () => {
    for (const [type, event] of [
      ["keyDown", "before-input-event"],
      ["rawKeyDown", "input-event"],
      ["gestureTap", "input-event"],
    ] as const) {
      const { openExternal, openWindow, input } = install();
      input(type, event);
      openWindow("https://example.invalid/");
      expect(openExternal, type).toHaveBeenCalledOnce();
    }
  });

  it("does not open the browser for a window.open from a subframe", () => {
    const { openExternal, openWindow, click, focus } = install();
    click();
    focus.frame = subframe;
    expect(openWindow("https://example.invalid/sub")).toEqual({ action: "deny" });
    expect(openExternal).not.toHaveBeenCalled();
    // The denied attempt does not use up the rate limit.
    focus.frame = topFrame;
    openWindow("https://example.invalid/top");
    expect(openExternal).toHaveBeenCalledExactlyOnceWith("https://example.invalid/top");
  });

  it("opens nothing while no frame has focus", () => {
    const { emit, openExternal, openWindow, click, focus } = install();
    click();
    focus.frame = null;
    expect(openWindow("https://example.invalid/")).toEqual({ action: "deny" });
    expect(emit("will-navigate", "https://example.invalid/")).toHaveBeenCalledOnce();
    expect(openExternal).not.toHaveBeenCalled();
  });

  it("opens nothing while the page has a subframe, whichever frame has focus", () => {
    const { emit, openExternal, openWindow, click, mainFrame } = install();
    mainFrame.frames = [subframe];
    click();
    // An unfocused subframe's script, or `parent.open()`, looks like the main frame.
    expect(openWindow("https://example.invalid/")).toEqual({ action: "deny" });
    for (const event of ["will-navigate", "will-redirect"] as const) {
      expect(emit(event, "https://example.invalid/", true, topFrame)).toHaveBeenCalledOnce();
    }
    expect(openExternal).not.toHaveBeenCalled();
    // Denied attempts do not use up the rate limit.
    mainFrame.frames = [];
    openWindow("https://example.invalid/after");
    expect(openExternal).toHaveBeenCalledExactlyOnceWith("https://example.invalid/after");
  });

  it("does not open the browser for a main-frame navigation started by a subframe", () => {
    for (const event of ["will-navigate", "will-redirect"] as const) {
      const { emit, openExternal, click } = install();
      click();
      expect(emit(event, "https://example.invalid/", true, subframe)).toHaveBeenCalledOnce();
      expect(openExternal).not.toHaveBeenCalled();
      emit(event, "https://example.invalid/", true, topFrame);
      expect(openExternal).toHaveBeenCalledOnce();
    }
  });

  it("opens at most one link a second", () => {
    const { openExternal, openWindow, input, advance } = install();
    input("mouseDown");
    openWindow("https://example.invalid/1");
    advance(EXTERNAL_OPEN_INTERVAL - 1);
    openWindow("https://example.invalid/2");
    expect(openExternal).toHaveBeenCalledOnce();
    advance(1);
    openWindow("https://example.invalid/3");
    expect(openExternal).toHaveBeenLastCalledWith("https://example.invalid/3");
    expect(openExternal).toHaveBeenCalledTimes(2);
  });
});
