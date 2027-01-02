/** Chromium and the renderer must agree about who draws the title bar. */
export function usesWindowControlsOverlay(platform: NodeJS.Platform): boolean {
  return platform === "linux" || platform === "darwin";
}
