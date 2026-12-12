/** Detection of the Electron desktop shell hosting the WebUI. */
declare global {
  interface Window {
    /** Exposed by the Electron chat preload. */
    kohakuDesktop?: { shell: "electron"; platform: string; windowControlsOverlay?: boolean };
  }
}

export function isDesktopShell(): boolean {
  return typeof window !== "undefined" && window.kohakuDesktop !== undefined;
}
