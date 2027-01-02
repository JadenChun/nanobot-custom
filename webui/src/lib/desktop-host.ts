/** Detection of the Electron desktop shell hosting the WebUI. */

/** A page of the in-app browser, pushed by the desktop app. */
export interface DesktopBrowserEvent {
  closed?: boolean;
  session_key: string;
  view_id: string;
  url?: string;
  title?: string;
  loading?: boolean;
  can_go_back?: boolean;
  can_go_forward?: boolean;
  user_control?: boolean;
  crashed?: boolean;
  /** A picture of the page while the native view is hidden for an overlay; null once it is back. */
  still?: string | null;
}

/** The desktop app's side of the in-app browser. Absent in desktop apps without it. */
export interface DesktopBrowserApi {
  available(): Promise<boolean>;
  open?(message: { session_key: string; action: "go"; url: string }): Promise<string | null>;
  /** `rect` is in CSS pixels of this page. */
  place(message: {
    session_key: string;
    rect: { x: number; y: number; width: number; height: number };
    visible: boolean;
    still?: boolean;
  }): void;
  navigate(message: {
    session_key: string;
    action: "back" | "forward" | "reload" | "stop" | "go";
    url?: string;
  }): void;
  takeControl(message: { session_key: string; held: boolean }): void;
  onEvent(callback: (event: DesktopBrowserEvent) => void): () => void;
}

declare global {
  interface Window {
    /** Exposed by the Electron chat preload. */
    kohakuDesktop?: {
      shell: "electron";
      platform: string;
      windowControlsOverlay?: boolean;
      remoteGateway?: boolean;
      /**
       * Saves the theme in the desktop app, which applies it to every page it shows (startup,
       * loading and chat), the window background and the title bar, and keeps it across
       * restarts. Absent in desktop apps older than this bridge.
       */
      setTheme?: (theme: "light" | "dark" | "system") => void;
      browser?: DesktopBrowserApi;
    };
  }
}

export function isDesktopShell(): boolean {
  return typeof window !== "undefined" && window.kohakuDesktop !== undefined;
}

/** Only a local gateway can drive the Mac or Linux browser host and notifier. */
export function isLocalDesktopShell(): boolean {
  return isDesktopShell() && !window.kohakuDesktop?.remoteGateway;
}

/** Hands the user's theme choice to the desktop app. Does nothing elsewhere. */
export function saveDesktopTheme(theme: "light" | "dark"): void {
  try {
    window.kohakuDesktop?.setTheme?.(theme);
  } catch {
    // The desktop app keeps its previous choice.
  }
}

/** The in-app browser's bridge, when this desktop app has one. */
export function desktopBrowserApi(): DesktopBrowserApi | null {
  if (typeof window === "undefined") return null;
  return window.kohakuDesktop?.browser ?? null;
}
