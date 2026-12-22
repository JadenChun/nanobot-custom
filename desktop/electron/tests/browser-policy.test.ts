import { describe, expect, it, vi } from "vitest";
import {
  BrowserUrlPolicy,
  type BrowserContentsLike,
  type BrowserSessionLike,
  GRANTED_PERMISSIONS,
  installBrowserContentsPolicy,
  installBrowserSessionPolicy,
  isLoopbackHost,
} from "../src/main/browser/policy";
import { SETUP_PAGE_URL } from "../src/main/setup-scheme";

const GATEWAY = 18881;
const BRIDGE = 45123;

const policy = (extra: string[] = []) =>
  new BrowserUrlPolicy({
    protectedLoopbackPorts: () => [GATEWAY, BRIDGE],
    protectedHostPorts: () => extra,
  });

describe("loopback host detection", () => {
  it.each([
    "localhost",
    "LOCALHOST",
    "localhost.",
    "app.localhost",
    "127.0.0.1",
    "127.1.2.3",
    "0.0.0.0",
    "[::1]",
    "[::]",
    "[::ffff:127.0.0.1]",
    "[::ffff:7f00:1]",
    "[::7f00:1]",
    "[0:0:0:0:0:0:0:1]",
  ])("treats_%s_as_loopback", (host) => {
    expect(isLoopbackHost(host), host).toBe(true);
  });

  it.each(["example.com", "8.8.8.8", "128.0.0.1", "[2001:db8::1]", "[::ffff:8.8.8.8]", "notlocalhost", "localhost.example.com"])(
    "does_not_treat_%s_as_loopback",
    (host) => {
      expect(isLoopbackHost(host), host).toBe(false);
    },
  );

  it("sees_through_numeric_spellings_the_url_parser_normalizes", () => {
    for (const spelling of ["2130706433", "0x7f.1", "127.1", "0177.0.0.1", "0x7f000001"]) {
      const host = new URL(`http://${spelling}:${GATEWAY}/`).hostname;
      expect(isLoopbackHost(host), spelling).toBe(true);
      expect(policy().requestAllowed(`http://${spelling}:${GATEWAY}/`), spelling).toBe(false);
    }
  });
});

describe("browser url policy: requests", () => {
  it("allows_websites_and_other_local_ports", () => {
    for (const url of [
      "https://example.com/",
      "http://example.com:8080/x",
      "wss://example.com/socket",
      "http://127.0.0.1:3000/",
      "http://localhost:5173/app",
      "data:text/plain,hello",
      "blob:https://example.com/uuid",
      "about:blank",
    ]) {
      expect(policy().requestAllowed(url), url).toBe(true);
    }
  });

  it("refuses_local_files_and_internal_schemes", () => {
    for (const url of [
      "file:///etc/passwd",
      "file://localhost/etc/passwd",
      "chrome://settings",
      "devtools://devtools/bundled/inspector.html",
      "chrome-extension://abc/index.html",
      "view-source:https://example.com",
      "ftp://example.com/",
      SETUP_PAGE_URL,
      "not a url",
    ]) {
      expect(policy().requestAllowed(url), url).toBe(false);
    }
  });

  it("refuses_every_loopback_alias_of_a_protected_port", () => {
    for (const host of [
      "localhost",
      "LocalHost",
      "127.0.0.1",
      "127.9.9.9",
      "[::1]",
      "0.0.0.0",
      "[::ffff:127.0.0.1]",
      "[::ffff:7f00:1]",
      "gateway.localhost",
      "localhost.",
    ]) {
      for (const port of [GATEWAY, BRIDGE]) {
        for (const scheme of ["http", "ws"]) {
          const url = `${scheme}://${host}:${port}/x`;
          expect(policy().requestAllowed(url), url).toBe(false);
        }
      }
    }
  });

  it("matches_the_default_port_when_the_url_leaves_it_out", () => {
    const web = new BrowserUrlPolicy({ protectedLoopbackPorts: () => [80, 443] });
    expect(web.requestAllowed("http://localhost/")).toBe(false);
    expect(web.requestAllowed("https://localhost/")).toBe(false);
    expect(web.requestAllowed("ws://127.0.0.1/")).toBe(false);
    expect(web.requestAllowed("wss://127.0.0.1/")).toBe(false);
    expect(web.requestAllowed("http://localhost:8080/")).toBe(true);
  });

  it("refuses_credentials_in_the_url", () => {
    expect(policy().requestAllowed("https://user:pw@example.com/")).toBe(false);
    expect(policy().requestAllowed("https://user@example.com/")).toBe(false);
  });

  it("refuses_listed_non_loopback_services_by_host_and_port", () => {
    const strict = policy(["gateway.tailnet.ts.net:18881"]);
    expect(strict.requestAllowed("https://gateway.tailnet.ts.net:18881/")).toBe(false);
    expect(strict.requestAllowed("https://gateway.tailnet.ts.net:443/")).toBe(true);
  });

  it("follows_a_changed_gateway_port", () => {
    let ports = [GATEWAY];
    const live = new BrowserUrlPolicy({ protectedLoopbackPorts: () => ports });
    expect(live.requestAllowed("http://127.0.0.1:19000/")).toBe(true);
    ports = [19000];
    expect(live.requestAllowed("http://127.0.0.1:19000/")).toBe(false);
  });

  it("does_not_treat_a_protected_port_on_a_public_host_as_protected", () => {
    expect(policy().requestAllowed(`https://example.com:${GATEWAY}/`)).toBe(true);
  });
});

describe("browser url policy: navigation", () => {
  it("opens_only_websites_and_the_blank_page", () => {
    expect(policy().navigationAllowed("https://example.com/")).toBe(true);
    expect(policy().navigationAllowed("http://127.0.0.1:3000/")).toBe(true);
    expect(policy().navigationAllowed("about:blank")).toBe(true);
    for (const url of [
      "about:srcdoc",
      "data:text/html,<script>1</script>",
      "javascript:alert(1)",
      "view-source:https://example.com",
      "blob:https://example.com/uuid",
      "ws://example.com/",
      "file:///etc/passwd",
      `http://localhost:${GATEWAY}/`,
    ]) {
      expect(policy().navigationAllowed(url), url).toBe(false);
    }
  });
});

describe("browser session policy", () => {
  function fakeSession(names: Record<string, string[]> = {}) {
    const handlers: {
      request?: (details: { url: string }, callback: (response: { cancel: boolean }) => void) => void;
      permissionRequest?: (contents: unknown, permission: string, callback: (granted: boolean) => void) => void;
      permissionCheck?: (contents: unknown, permission: string) => boolean;
      download?: (event: unknown, item: { cancel(): void; getURL(): string }, contents: unknown) => void;
    } = {};
    const session: BrowserSessionLike = {
      webRequest: { onBeforeRequest: (listener) => void (handlers.request = listener) },
      resolveHost: async (host) => {
        const addresses = names[host];
        if (addresses === undefined) throw new Error("not resolved");
        return { endpoints: addresses.map((address) => ({ address })) };
      },
      setPermissionRequestHandler: (handler) => void (handlers.permissionRequest = handler ?? undefined),
      setPermissionCheckHandler: (handler) => void (handlers.permissionCheck = handler ?? undefined),
      on: (_event, listener) => void (handlers.download = listener),
    };
    return { session, handlers };
  }

  it("cancels_requests_the_policy_refuses", () => {
    const { session, handlers } = fakeSession();
    installBrowserSessionPolicy(session, policy());
    const verdict = (url: string) => {
      const callback = vi.fn();
      handlers.request?.({ url }, callback);
      return callback.mock.calls[0]?.[0];
    };
    expect(verdict("https://example.com/")).toEqual({ cancel: false });
    expect(verdict("file:///etc/passwd")).toEqual({ cancel: true });
    expect(verdict(`http://localhost:${GATEWAY}/x`)).toEqual({ cancel: true });
  });

  it("looks_up_names_before_a_request_to_a_protected_port", async () => {
    const { session, handlers } = fakeSession({
      "public.test": ["93.184.216.34"],
      "loop.test": ["127.0.0.1"],
      "loop6.test": ["::1"],
      "mixed.test": ["93.184.216.34", "127.0.0.1"],
      "remote.test": ["100.64.0.7"],
      "empty.test": [],
    });
    installBrowserSessionPolicy(session, policy([`100.64.0.7:${GATEWAY}`]));
    const cancelled = (url: string) =>
      new Promise<boolean>((resolve) => handlers.request?.({ url }, ({ cancel }) => resolve(cancel)));
    expect(await cancelled(`http://public.test:${GATEWAY}/`)).toBe(false);
    for (const host of ["loop.test", "loop6.test", "mixed.test", "remote.test", "empty.test", "unknown.test"]) {
      expect(await cancelled(`http://${host}:${GATEWAY}/`), host).toBe(true);
    }
    expect(await cancelled(`ws://loop.test:${BRIDGE}/events`)).toBe(true);
    // Other ports stay open and are not looked up: this name would not resolve.
    expect(await cancelled("http://unknown.test:3000/")).toBe(false);
  });

  it("grants_only_clipboard_write_and_fullscreen", () => {
    const { session, handlers } = fakeSession();
    installBrowserSessionPolicy(session, policy());
    expect([...GRANTED_PERMISSIONS].sort()).toEqual(["clipboard-sanitized-write", "fullscreen"]);
    for (const permission of ["clipboard-sanitized-write", "fullscreen", "geolocation", "media", "notifications", "midi", "clipboard-read"]) {
      const callback = vi.fn();
      handlers.permissionRequest?.(null, permission, callback);
      expect(callback, permission).toHaveBeenCalledWith(GRANTED_PERMISSIONS.has(permission));
      expect(handlers.permissionCheck?.(null, permission), permission).toBe(
        GRANTED_PERMISSIONS.has(permission),
      );
    }
  });

  it("cancels_downloads_and_reports_them", () => {
    const { session, handlers } = fakeSession();
    const onDownloadBlocked = vi.fn();
    installBrowserSessionPolicy(session, policy(), { onDownloadBlocked });
    const cancel = vi.fn();
    const contents = { id: 7 };
    handlers.download?.({}, { cancel, getURL: () => "https://example.com/a.zip" }, contents);
    expect(cancel).toHaveBeenCalledOnce();
    expect(onDownloadBlocked).toHaveBeenCalledWith("https://example.com/a.zip", contents);
  });
});

describe("browser contents policy", () => {
  function fakeContents() {
    const listeners = new Map<string, (details: { url: string; isMainFrame: boolean; preventDefault: () => void }) => void>();
    let open: ((details: { url: string }) => { action: "deny" }) | undefined;
    const loadURL = vi.fn(async () => undefined);
    const contents: BrowserContentsLike = {
      on: (event, listener) => void listeners.set(event, listener),
      setWindowOpenHandler: (handler) => void (open = handler),
      loadURL,
    };
    const navigate = (event: string, url: string, isMainFrame = true) => {
      const preventDefault = vi.fn();
      listeners.get(event)?.({ url, isMainFrame, preventDefault });
      return preventDefault;
    };
    return { contents, navigate, loadURL, open: (url: string) => open?.({ url }) };
  }

  it("blocks_main_frame_navigations_the_policy_refuses", () => {
    const { contents, navigate } = fakeContents();
    installBrowserContentsPolicy(contents, policy());
    for (const event of ["will-navigate", "will-frame-navigate", "will-redirect"]) {
      expect(navigate(event, "https://example.com/")).not.toHaveBeenCalled();
      expect(navigate(event, "file:///etc/passwd")).toHaveBeenCalledOnce();
      expect(navigate(event, "data:text/html,x")).toHaveBeenCalledOnce();
      expect(navigate(event, `http://127.0.0.1:${GATEWAY}/`)).toHaveBeenCalledOnce();
    }
  });

  it("lets_subframes_load_data_but_not_files_or_the_gateway", () => {
    const { contents, navigate } = fakeContents();
    installBrowserContentsPolicy(contents, policy());
    expect(navigate("will-frame-navigate", "data:text/html,x", false)).not.toHaveBeenCalled();
    expect(navigate("will-frame-navigate", "file:///etc/passwd", false)).toHaveBeenCalledOnce();
    expect(navigate("will-frame-navigate", `http://localhost:${GATEWAY}/`, false)).toHaveBeenCalledOnce();
  });

  it("never_opens_a_popup_and_loads_allowed_addresses_in_the_same_view", () => {
    const { contents, loadURL, open } = fakeContents();
    installBrowserContentsPolicy(contents, policy());
    expect(open("https://example.com/next")).toEqual({ action: "deny" });
    expect(loadURL).toHaveBeenCalledWith("https://example.com/next");
    loadURL.mockClear();
    expect(open("file:///etc/passwd")).toEqual({ action: "deny" });
    expect(open(`http://localhost:${BRIDGE}/`)).toEqual({ action: "deny" });
    expect(loadURL).not.toHaveBeenCalled();
  });
});
