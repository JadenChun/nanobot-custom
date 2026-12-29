// What the agent may say to a browser view, and what it may hear back.
//
// Electron's `webContents.debugger` can see every page in the app, so everything between the
// agent's socket and the debugger goes through one CdpFilter per connection. It allows individual
// methods, never whole domains, and it knows only the view's own target and the child sessions
// created under it. Pure on purpose: no Electron imports, so every rule is a table-driven test.

export const MAX_MESSAGE_BYTES = 4 * 1024 * 1024;

export const ERROR_METHOD_NOT_ALLOWED = -32601;
export const ERROR_INVALID_PARAMS = -32602;
export const ERROR_SESSION_NOT_FOUND = -32001;
export const ERROR_USER_CONTROL = -32000;
export const ERROR_COMMAND_FAILED = -32000;

const ALLOWED_METHODS: ReadonlySet<string> = new Set([
  "Accessibility.enable",
  "Accessibility.getFullAXTree",
  "Accessibility.getPartialAXTree",
  "Accessibility.queryAXTree",
  "DOM.enable",
  "DOM.getDocument",
  "DOM.describeNode",
  "DOM.resolveNode",
  "DOM.requestNode",
  "DOM.querySelector",
  "DOM.querySelectorAll",
  "DOM.getBoxModel",
  "DOM.getContentQuads",
  "DOM.getNodeForLocation",
  "DOM.focus",
  "DOM.scrollIntoViewIfNeeded",
  "DOM.pushNodesByBackendIdsToFrontend",
  "DOM.getAttributes",
  "Runtime.enable",
  "Runtime.evaluate",
  "Runtime.callFunctionOn",
  "Runtime.getProperties",
  "Runtime.releaseObject",
  "Runtime.releaseObjectGroup",
  "Runtime.runIfWaitingForDebugger",
  "Page.enable",
  "Page.createIsolatedWorld",
  "Page.getFrameTree",
  "Page.getLayoutMetrics",
  "Page.captureScreenshot",
  "Page.navigate",
  "Page.navigateToHistoryEntry",
  "Page.getNavigationHistory",
  "Page.reload",
  "Page.stopLoading",
  "Page.handleJavaScriptDialog",
  "Page.setLifecycleEventsEnabled",
  "Input.dispatchMouseEvent",
  "Input.dispatchKeyEvent",
  "Input.insertText",
  "Input.dispatchTouchEvent",
  "Network.enable",
  "Network.disable",
  "Network.getResponseBody",
  "Log.enable",
  "WebMCP.enable",
  "Browser.getVersion",
  "Target.getTargets",
  "Target.setDiscoverTargets",
  "Target.setAutoAttach",
  "Target.attachToTarget",
  "Target.detachFromTarget",
  "Target.getTargetInfo",
]);

/**
 * Named so a future edit that adds one to the allowed list fails a test with a clear reason.
 * Everything else that is not allowed is refused the same way.
 */
export const EXPLICITLY_REFUSED: readonly string[] = [
  "DOM.setFileInputFiles",
  "Page.setDownloadBehavior",
  "Browser.setDownloadBehavior",
  "Network.getCookies",
  "Network.getAllCookies",
  "Network.setCookie",
  "Network.setCookies",
  "Network.deleteCookies",
  "Network.clearBrowserCookies",
  "Network.clearBrowserCache",
  "Storage.getCookies",
  "Storage.clearDataForOrigin",
  "Fetch.enable",
  "Fetch.fulfillRequest",
  "IO.read",
  "Target.createTarget",
  "Target.closeTarget",
  "Target.activateTarget",
  "Target.createBrowserContext",
  "Target.exposeDevToolsProtocol",
];

/** Target types that auto-attach creates under a page. A foreign page is never one of these. */
const CHILD_TARGET_TYPES: ReadonlySet<string> = new Set([
  "iframe",
  "worker",
  "service_worker",
  "shared_worker",
]);

export type CdpRequest = {
  id: number;
  method: string;
  params: Record<string, unknown>;
  sessionId?: string;
};

export type CdpError = { code: number; message: string };

export type InboundDecision =
  /** Send `request` to the debugger. */
  | { action: "forward"; request: CdpRequest }
  /** Answer the agent with `response` (already serialized). Nothing reaches the debugger. */
  | { action: "reply"; response: string }
  /** Nothing to send back: the message had no usable id. */
  | { action: "drop" };

export type CdpFilterOptions = {
  /** The view's own page target, from `Target.getTargetInfo` on its debugger. */
  ownTargetId: string;
  /** The URL rules of the browser policy, applied before a navigation is sent. */
  urlAllowed: (url: string) => boolean;
  /** True while the user holds control. */
  isUserControlled: () => boolean;
};

type Json = Record<string, unknown>;

const isObject = (value: unknown): value is Json =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const isId = (value: unknown): value is number => Number.isSafeInteger(value);

function failure(id: number, error: CdpError, sessionId?: string): string {
  return JSON.stringify({ id, error, ...(sessionId === undefined ? {} : { sessionId }) });
}

export class CdpFilter {
  readonly #own: string;
  readonly #urlAllowed: (url: string) => boolean;
  readonly #userControlled: () => boolean;
  /** Flattened session id to the target it is attached to. */
  readonly #sessions = new Map<string, string>();
  readonly #children = new Set<string>();
  #autoAttach = false;

  constructor({ ownTargetId, urlAllowed, isUserControlled }: CdpFilterOptions) {
    this.#own = ownTargetId;
    this.#urlAllowed = urlAllowed;
    this.#userControlled = isUserControlled;
  }

  /** Session ids the agent may address, for the bridge to detach when it resets a connection. */
  get sessionIds(): string[] {
    return [...this.#sessions.keys()];
  }

  #knownTarget(id: unknown): boolean {
    return typeof id === "string" && (id === this.#own || this.#children.has(id));
  }

  #adopt(sessionId: string, targetId: string): void {
    this.#sessions.set(sessionId, targetId);
    if (targetId !== this.#own) this.#children.add(targetId);
  }

  inbound(raw: string): InboundDecision {
    if (Buffer.byteLength(raw, "utf8") > MAX_MESSAGE_BYTES) return { action: "drop" };
    let message: unknown;
    try {
      message = JSON.parse(raw);
    } catch {
      return { action: "drop" };
    }
    if (!isObject(message) || !isId(message.id)) return { action: "drop" };
    const { id } = message;
    const sessionId = typeof message.sessionId === "string" ? message.sessionId : undefined;
    const refuse = (code: number, text: string): InboundDecision => ({
      action: "reply",
      response: failure(id, { code, message: text }, sessionId),
    });

    if (typeof message.method !== "string") {
      return refuse(ERROR_INVALID_PARAMS, "method must be a string");
    }
    const method = message.method;
    if (message.params !== undefined && !isObject(message.params)) {
      return refuse(ERROR_INVALID_PARAMS, `params must be an object: ${method}`);
    }
    const params: Json = message.params ?? {};

    // Before anything else, reads included: a snapshot or evaluate would show what the user types.
    if (this.#userControlled()) return refuse(ERROR_USER_CONTROL, "user_has_control");
    if (message.sessionId !== undefined && sessionId === undefined) {
      return refuse(ERROR_INVALID_PARAMS, "sessionId must be a string");
    }
    if (sessionId !== undefined && !this.#sessions.has(sessionId)) {
      return refuse(ERROR_SESSION_NOT_FOUND, `Session with given id not found: ${method}`);
    }
    if (!ALLOWED_METHODS.has(method)) {
      return refuse(ERROR_METHOD_NOT_ALLOWED, `method not allowed: ${method}`);
    }

    const problem = this.#checkParams(method, params);
    if (problem !== null) return refuse(ERROR_INVALID_PARAMS, problem);
    if (method === "Target.setAutoAttach") this.#autoAttach = params.autoAttach === true;
    return { action: "forward", request: { id, method, params, sessionId } };
  }

  #checkParams(method: string, params: Json): string | null {
    switch (method) {
      case "Page.navigate": {
        const url = params.url;
        return typeof url === "string" && this.#urlAllowed(url)
          ? null
          : "navigation to this address is not allowed";
      }
      case "Page.createIsolatedWorld":
        if (typeof params.frameId !== "string" || params.frameId.length === 0) {
          return "frameId must be a non-empty string";
        }
        if (params.worldName !== undefined && typeof params.worldName !== "string") {
          return "worldName must be a string";
        }
        if (params.grantUniveralAccess !== undefined && params.grantUniveralAccess !== false) {
          return "grantUniveralAccess is not allowed";
        }
        if (params.grantUniversalAccess !== undefined && params.grantUniversalAccess !== false) {
          return "grantUniversalAccess is not allowed";
        }
        return null;
      case "Page.navigateToHistoryEntry":
        // The address is behind an entry id; the network layer still blocks what it names.
        return Number.isSafeInteger(params.entryId) ? null : "entryId must be an integer";
      case "Target.attachToTarget":
        if (params.flatten !== true) return "only flattened sessions are supported";
        return this.#knownTarget(params.targetId) ? null : "foreign target";
      case "Target.getTargetInfo":
        return params.targetId === undefined || this.#knownTarget(params.targetId)
          ? null
          : "foreign target";
      case "Target.setAutoAttach":
        return params.flatten === true || params.autoAttach === false
          ? null
          : "only flattened sessions are supported";
      case "Target.detachFromTarget":
        return typeof params.sessionId === "string" && this.#sessions.has(params.sessionId)
          ? null
          : "unknown session";
      default:
        return null;
    }
  }

  /** The answer to a forwarded request, or null to send nothing (user control, bad result). */
  response(request: CdpRequest, outcome: { result: unknown } | { error: CdpError }): string | null {
    if (this.#userControlled()) return null;
    const { id, sessionId } = request;
    const tail = sessionId === undefined ? {} : { sessionId };
    if ("error" in outcome) return JSON.stringify({ id, error: outcome.error, ...tail });

    let result = outcome.result ?? {};
    if (request.method === "Target.getTargets" && isObject(result)) {
      const infos = Array.isArray(result.targetInfos) ? result.targetInfos : [];
      result = {
        targetInfos: infos.filter((info) => isObject(info) && this.#knownTarget(info.targetId)),
      };
    } else if (request.method === "Target.getTargetInfo" && isObject(result)) {
      const info = result.targetInfo;
      if (!isObject(info) || !this.#knownTarget(info.targetId)) return null;
    } else if (request.method === "Target.attachToTarget" && isObject(result)) {
      const target = request.params.targetId;
      if (typeof result.sessionId === "string" && typeof target === "string") {
        this.#adopt(result.sessionId, target);
      }
    } else if (request.method === "Target.detachFromTarget") {
      const detached = request.params.sessionId;
      if (typeof detached === "string") this.#sessions.delete(detached);
    }
    return JSON.stringify({ id, result, ...tail });
  }

  /** A debugger event, serialized for the agent, or null when it must not reach it. */
  event(method: string, params: unknown, sessionId?: string): string | null {
    if (this.#userControlled()) return null;
    if (sessionId !== undefined && !this.#sessions.has(sessionId)) return null;
    const body = isObject(params) ? params : {};

    if (method.startsWith("Target.") && !this.#targetEventAllowed(method, body, sessionId)) {
      return null;
    }
    return JSON.stringify({ method, params: body, ...(sessionId === undefined ? {} : { sessionId }) });
  }

  #targetEventAllowed(method: string, params: Json, parent: string | undefined): boolean {
    const info = isObject(params.targetInfo) ? params.targetInfo : null;
    switch (method) {
      case "Target.attachedToTarget": {
        const session = params.sessionId;
        const targetId = info?.targetId;
        if (typeof session !== "string" || typeof targetId !== "string" || info === null) {
          return false;
        }
        // A child of a session the agent already owns.
        const underOwned = parent !== undefined;
        // Auto-attach the agent asked for attaches children of this page, never another page.
        const autoChild =
          this.#autoAttach && typeof info.type === "string" && CHILD_TARGET_TYPES.has(info.type);
        if (targetId !== this.#own && !underOwned && !autoChild) return false;
        this.#adopt(session, targetId);
        return true;
      }
      case "Target.detachedFromTarget": {
        const session = params.sessionId;
        if (typeof session !== "string" || !this.#sessions.has(session)) return false;
        this.#sessions.delete(session);
        return true;
      }
      case "Target.targetCreated":
      case "Target.targetInfoChanged":
        return info !== null && this.#knownTarget(info.targetId);
      case "Target.targetDestroyed":
      case "Target.targetCrashed":
        return this.#knownTarget(params.targetId);
      default:
        // `receivedMessageFromTarget` and anything new: only flattened sessions are served.
        return false;
    }
  }
}
