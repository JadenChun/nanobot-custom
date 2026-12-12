// What happens when a gateway page has finished loading, including the frame-rate readout.

import { isGatewayPage, type GatewayOrigin } from "./navigation";

/** Set to `1` to show a frame-rate readout on gateway pages (Linux, for comparisons). */
export const FPS_OVERLAY_ENV = "KOHAKU_DESKTOP_FPS_OVERLAY";

// Counts requestAnimationFrame callbacks and reports the rate and the longest frame gap of the
// last second. The loop keeps rendering active, so it is only installed on request.
export const FPS_OVERLAY_SCRIPT = `(() => {
  if (document.getElementById("kohaku-fps-overlay")) return;
  const el = document.createElement("div");
  el.id = "kohaku-fps-overlay";
  Object.assign(el.style, {
    position: "fixed", right: "8px", bottom: "8px", zIndex: "2147483647",
    padding: "2px 6px", borderRadius: "4px", background: "rgba(0,0,0,0.72)",
    color: "#7CFC00", font: "12px/1.4 monospace", pointerEvents: "none",
  });
  el.textContent = "-- fps";
  document.documentElement.appendChild(el);
  let frames = 0, start = performance.now(), prev = start, worst = 0;
  const tick = (now) => {
    frames += 1;
    worst = Math.max(worst, now - prev);
    prev = now;
    if (now - start >= 1000) {
      const fps = Math.round((frames * 1000) / (now - start));
      el.textContent = fps + " fps | worst " + worst.toFixed(1) + " ms";
      frames = 0; worst = 0; start = now;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})();`;

export type PageLoadContents = {
  on(event: "did-finish-load", listener: () => void): unknown;
  getURL(): string;
  executeJavaScript(code: string): Promise<unknown>;
};

export type PageLoadOptions = {
  gateway: Pick<GatewayOrigin, "current">;
  platform: NodeJS.Platform;
  env: Readonly<Record<string, string | undefined>>;
  /** `microphone.requestOnFirstChat`. */
  requestMicrophone: () => Promise<unknown>;
};

export function installPageLoadHooks(
  contents: PageLoadContents,
  { gateway, platform, env, requestMicrophone }: PageLoadOptions,
): void {
  let microphoneRequested = false;
  contents.on("did-finish-load", () => {
    const url = URL.parse(contents.getURL());
    if (url === null || !isGatewayPage(url, gateway.current)) return;
    // Once per process; requestOnFirstChat itself skips a settled choice.
    if ((platform === "darwin" || platform === "linux") && !microphoneRequested) {
      microphoneRequested = true;
      void requestMicrophone().catch(() => {});
    }
    if (platform === "linux" && env[FPS_OVERLAY_ENV] === "1") {
      void contents.executeJavaScript(FPS_OVERLAY_SCRIPT).catch(() => {});
    }
  });
}
