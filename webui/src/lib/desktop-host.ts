/** Detection of the Electron desktop shell hosting the WebUI. */
declare global {
  interface Window {
    /** Exposed by the Electron chat preload. */
    kohakuDesktop?: {
      shell: "electron";
      platform: string;
      windowControlsOverlay?: boolean;
      /**
       * Saves the theme in the desktop app, which applies it to every page it shows (startup,
       * loading and chat), the window background and the title bar, and keeps it across
       * restarts. Absent in desktop apps older than this bridge.
       */
      setTheme?: (theme: "light" | "dark" | "system") => void;
    };
  }
}

export function isDesktopShell(): boolean {
  return typeof window !== "undefined" && window.kohakuDesktop !== undefined;
}

/** Hands the user's theme choice to the desktop app. Does nothing elsewhere. */
export function saveDesktopTheme(theme: "light" | "dark"): void {
  try {
    window.kohakuDesktop?.setTheme?.(theme);
  } catch {
    // The desktop app keeps its previous choice.
  }
}
