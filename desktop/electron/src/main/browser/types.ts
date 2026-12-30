// Shapes shared by the bridge, the connection logic and the host.

/** The part of `webContents.debugger` the bridge uses. */
export interface DebuggerLike {
  send(method: string, params: Record<string, unknown>, sessionId?: string): Promise<unknown>;
  /** Every debugger event of the view. Returns the unsubscribe function. */
  subscribe(listener: (method: string, params: unknown, sessionId?: string) => void): () => void;
}

/** What a page connection needs to know about one view. */
export interface PageTarget {
  ownTargetId: string;
  debugger: DebuggerLike;
  urlAllowed(url: string): boolean;
  isUserControlled(): boolean;
}

export type ViewState = {
  view_id: string;
  session_key: string;
  url: string;
  title: string;
  loading: boolean;
  can_go_back: boolean;
  can_go_forward: boolean;
  user_control: boolean;
  crashed: boolean;
  last_used_at: number;
};

export type ViewEvent =
  | { type: "view_opened" | "view_state" | "user_control" | "crashed"; view: ViewState }
  | { type: "view_closed"; view_id: string; session_key: string }
  | { type: "download_blocked"; view_id: string; url: string };

/** `host_closed`: the views were closed (gateway change, quit) while this one was being made. */
export class BrowserHostError extends Error {
  constructor(readonly code: "invalid_session_key" | "view_limit" | "attach_failed" | "host_closed") {
    super(code);
  }
}

/** Size and rate of the preview pictures a consumer asks for. */
export type FrameOptions = { maxEdge: number; fps: number };

/** What the bridge asks of the host. */
export interface BridgeBackend {
  /** Creates the session's view or returns the existing one. */
  openView(sessionKey: string): Promise<{ viewId: string; pageToken: string }>;
  closeView(viewId: string): boolean;
  setViewport(viewId: string, width: number, height: number): boolean;
  /** Takes the view for the user, or hands it back to the agent. False when there is no such view. */
  setUserControl(viewId: string, held: boolean): Promise<boolean>;
  getView(viewId: string): ViewState | undefined;
  listViews(): ViewState[];
  pageTokens(): { viewId: string; token: string }[];
  pageTarget(viewId: string): PageTarget | undefined;
  subscribe(listener: (event: ViewEvent) => void): () => void;
  /**
   * JPEG pictures of the view for the floating preview, as long as the returned function has not
   * been called. `onFrame` says whether it took the picture; one it dropped is offered again.
   * Undefined when the view does not exist or has crashed.
   */
  startFrames(
    viewId: string,
    options: FrameOptions,
    onFrame: (jpeg: Uint8Array) => boolean,
  ): (() => void) | undefined;
}

/** Keys are 1 to 256 characters with no control characters. */
export { validSessionKey } from "../../shared/browser";
