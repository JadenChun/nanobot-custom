import { describe, expect, it, vi } from "vitest";
import { GatewayOrigin } from "../src/main/navigation";
import { FPS_OVERLAY_ENV, FPS_OVERLAY_SCRIPT, installPageLoadHooks } from "../src/main/page-load";
import { SETUP_PAGE_URL } from "../src/main/setup-scheme";

const CHAT = "http://127.0.0.1:8765/";

function install(platform: NodeJS.Platform, env: Record<string, string> = {}) {
  const gateway = new GatewayOrigin();
  gateway.allow(new URL(CHAT));
  const listeners: Array<() => void> = [];
  let url = "";
  const executeJavaScript = vi.fn(async (_code: string) => {});
  const requestMicrophone = vi.fn(async () => {});
  installPageLoadHooks(
    {
      on: (_event, listener) => listeners.push(listener),
      getURL: () => url,
      executeJavaScript,
    },
    { gateway, platform, env, requestMicrophone },
  );
  const finishLoad = (page: string) => {
    url = page;
    for (const listener of listeners) listener();
  };
  return { gateway, finishLoad, requestMicrophone, executeJavaScript };
}

describe("page load hooks", () => {
  it.each(["darwin", "linux"] as const)("asks for the microphone once on %s", (platform) => {
    const { finishLoad, requestMicrophone, gateway } = install(platform);
    // Neither the setup page nor another origin counts as the first chat load.
    for (const page of [SETUP_PAGE_URL, "http://127.0.0.1:9999/", "about:blank", ""]) {
      finishLoad(page);
    }
    expect(requestMicrophone).not.toHaveBeenCalled();
    finishLoad(CHAT);
    finishLoad(CHAT);
    expect(requestMicrophone).toHaveBeenCalledOnce();
    gateway.clear();
    finishLoad(CHAT);
    expect(requestMicrophone).toHaveBeenCalledOnce();
  });

  it("shows the frame-rate readout only on request, on Linux gateway pages", () => {
    const on = { [FPS_OVERLAY_ENV]: "1" };
    for (const [platform, env, page, expected] of [
      ["linux", on, CHAT, 1],
      ["linux", on, SETUP_PAGE_URL, 0],
      ["linux", {}, CHAT, 0],
      ["linux", { [FPS_OVERLAY_ENV]: "true" }, CHAT, 0],
      ["darwin", on, CHAT, 0],
    ] as const) {
      const { finishLoad, executeJavaScript } = install(platform, env);
      finishLoad(page);
      expect(executeJavaScript.mock.calls, `${platform} ${page}`).toEqual(
        expected ? [[FPS_OVERLAY_SCRIPT]] : [],
      );
    }
  });
});
