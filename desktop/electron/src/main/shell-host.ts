// Everything the controller does to the window and the OS, so that it can be tested with a
// fake. The Electron implementation is electron-host.ts.

export interface ShellHost {
  /** Brings the window forward; shows the setup page instead if no gateway is running. */
  revealWindow(): void;
  /**
   * Reveals the window, on the setup page if no gateway is running. The controller uses it to
   * report a failed Quit on Linux.
   */
  showSetup(): void;
  /** Navigates the window back to the setup page and reveals it. */
  returnToSetup(): void;
  /**
   * Navigates to the chat URL without changing the window's presentation. Resolves once the
   * navigation has committed. The URL carries a credential: never log it or an error that
   * quotes it.
   */
  loadChat(url: string): Promise<void>;
  /** Whether the window currently shows a page of `origin` (a serialized origin). */
  isOnOrigin(origin: string): boolean;
  /** Runs `window.dispatchEvent` for the gateway-ready event in the chat page. */
  notifyGatewayReady(): void;
  /** `visible` is whether the status icon should be shown at all (macOS). */
  setTrayStatus(label: string, visible: boolean): void;
  exit(code: number): void;
}
