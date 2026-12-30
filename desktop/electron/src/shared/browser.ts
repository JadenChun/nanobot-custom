// The chat page's side of the in-app browser: channel names, message shapes and the one place
// that validates them. The chat preload only forwards; main checks everything again.

export const BROWSER_OPEN_CHANNEL = "kohaku-browser:open";
export const BROWSER_AVAILABLE_CHANNEL = "kohaku-browser:available";
export const BROWSER_PLACE_CHANNEL = "kohaku-browser:place";
export const BROWSER_NAVIGATE_CHANNEL = "kohaku-browser:navigate";
export const BROWSER_CONTROL_CHANNEL = "kohaku-browser:control";
export const BROWSER_EVENT_CHANNEL = "kohaku-browser:event";

export type BrowserRect = { x: number; y: number; width: number; height: number };

export type BrowserPlace = {
  session_key: string;
  /** CSS pixels of the chat page. */
  rect: BrowserRect;
  visible: boolean;
  /** When hiding: also send the last painted page so the panel can show it meanwhile. */
  still: boolean;
};

export const NAVIGATE_ACTIONS = ["back", "forward", "reload", "stop", "go"] as const;
export type NavigateAction = (typeof NAVIGATE_ACTIONS)[number];

export type BrowserNavigate = { session_key: string; action: NavigateAction; url?: string };
export type BrowserControl = { session_key: string; held: boolean };

export type BrowserEvent =
  | {
      closed?: false;
      session_key: string;
      view_id: string;
      url: string;
      title: string;
      loading: boolean;
      can_go_back: boolean;
      can_go_forward: boolean;
      user_control: boolean;
      crashed: boolean;
      /** A JPEG data URL while the native view is hidden for an overlay; null once it is back. */
      still?: string | null;
    }
  | { closed: true; session_key: string; view_id: string };

export const MAX_URL_LENGTH = 2048;
export const MAX_SESSION_KEY_LENGTH = 256;

export function validSessionKey(value: unknown): value is string {
  return typeof value === "string" && value.length >= 1 && value.length <= MAX_SESSION_KEY_LENGTH && !/[\u0000-\u001f\u007f]/.test(value);
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function exactKeys(value: Record<string, unknown>, allowed: readonly string[]): boolean {
  return Object.keys(value).every((key) => allowed.includes(key));
}

export function parsePlace(value: unknown): BrowserPlace | null {
  const message = record(value);
  if (message === null || !exactKeys(message, ["session_key", "rect", "visible", "still"])) return null;
  if (!validSessionKey(message.session_key) || typeof message.visible !== "boolean") return null;
  const still = message.still === undefined ? false : message.still;
  if (typeof still !== "boolean") return null;
  const rect = record(message.rect);
  if (rect === null || !exactKeys(rect, ["x", "y", "width", "height"])) return null;
  const { x, y, width, height } = rect;
  if (![x, y, width, height].every((n) => typeof n === "number" && Number.isFinite(n))) return null;
  return {
    session_key: message.session_key,
    rect: { x: x as number, y: y as number, width: width as number, height: height as number },
    visible: message.visible,
    still,
  };
}

export function parseNavigate(value: unknown): BrowserNavigate | null {
  const message = record(value);
  if (message === null || !exactKeys(message, ["session_key", "action", "url"])) return null;
  const { session_key: sessionKey, action, url } = message;
  if (!validSessionKey(sessionKey)) return null;
  if (typeof action !== "string" || !(NAVIGATE_ACTIONS as readonly string[]).includes(action)) return null;
  if (action === "go") {
    if (typeof url !== "string" || url.length === 0 || url.length > MAX_URL_LENGTH) return null;
    return { session_key: sessionKey, action: "go", url };
  }
  if (url !== undefined) return null;
  return { session_key: sessionKey, action: action as NavigateAction };
}

export function parseControl(value: unknown): BrowserControl | null {
  const message = record(value);
  if (message === null || !exactKeys(message, ["session_key", "held"])) return null;
  if (!validSessionKey(message.session_key) || typeof message.held !== "boolean") return null;
  return { session_key: message.session_key, held: message.held };
}
