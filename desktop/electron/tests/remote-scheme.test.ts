import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  buildRemoteCsp,
  GATEWAY_PICKER_CSP,
  GATEWAY_PICKER_HOST,
  GATEWAY_PICKER_URL,
  GATEWAY_SCHEME,
  serveSchemeFile,
} from "../src/main/remote-scheme";

let base: string;
let root: string;
const inlineScript = "window.__boot = 1;";

beforeAll(() => {
  base = mkdtempSync(join(tmpdir(), "kohaku-remote-scheme-"));
  root = join(base, "web");
  mkdirSync(root);
  writeFileSync(
    join(root, "index.html"),
    `<!doctype html><html><head><script>${inlineScript}</script><script src="/app.js"></script></head><body>ok</body></html>`,
  );
  writeFileSync(join(root, "app.js"), "console.log('hi');");
  writeFileSync(join(root, "style.css"), "body { color: red; }");
  writeFileSync(join(base, "secret.txt"), "secret");
  symlinkSync(join(base, "secret.txt"), join(root, "escape.txt"));
});

afterAll(() => rmSync(base, { recursive: true, force: true }));

describe("remote-scheme static file serving", () => {
  it("serves index.html for root and explicit paths with MIME types and CSP", async () => {
    const html = await serveSchemeFile({
      scheme: GATEWAY_SCHEME,
      host: GATEWAY_PICKER_HOST,
      root,
      requestUrl: `kohaku-gateway://${GATEWAY_PICKER_HOST}/`,
      method: "GET",
      csp: GATEWAY_PICKER_CSP,
    });
    expect(html.status).toBe(200);
    expect(html.headers.get("Content-Type")).toBe("text/html; charset=utf-8");
    expect(html.headers.get("Content-Security-Policy")).toBe(GATEWAY_PICKER_CSP);
    expect(await html.text()).toContain("ok");

    const js = await serveSchemeFile({
      scheme: GATEWAY_SCHEME,
      host: GATEWAY_PICKER_HOST,
      root,
      requestUrl: `kohaku-gateway://${GATEWAY_PICKER_HOST}/app.js`,
      method: "GET",
      csp: GATEWAY_PICKER_CSP,
    });
    expect(js.status).toBe(200);
    expect(js.headers.get("Content-Type")).toBe("text/javascript; charset=utf-8");

    const css = await serveSchemeFile({
      scheme: GATEWAY_SCHEME,
      host: GATEWAY_PICKER_HOST,
      root,
      requestUrl: `kohaku-gateway://${GATEWAY_PICKER_HOST}/style.css`,
      method: "GET",
      csp: GATEWAY_PICKER_CSP,
    });
    expect(css.status).toBe(200);
    expect(css.headers.get("Content-Type")).toBe("text/css; charset=utf-8");
  });

  it("rejects wrong scheme, host, method, credentials, and traversal with 403", async () => {
    for (const [url, method] of [
      [GATEWAY_PICKER_URL, "POST"],
      ["kohaku-remote://picker/index.html", "GET"],
      ["kohaku-gateway://other/index.html", "GET"],
      ["kohaku-gateway://user@picker/index.html", "GET"],
      ["kohaku-gateway://picker/..%2fsecret.txt", "GET"],
      ["kohaku-gateway://picker/..%5csecret.txt", "GET"],
    ] as const) {
      const res = await serveSchemeFile({
        scheme: GATEWAY_SCHEME,
        host: GATEWAY_PICKER_HOST,
        root,
        requestUrl: url,
        method,
        csp: GATEWAY_PICKER_CSP,
      });
      expect(res.status, `${method} ${url}`).toBe(403);
    }
  });

  it("returns 404 for missing files and symlinks escaping root", async () => {
    for (const url of [
      "kohaku-gateway://picker/missing.js",
      "kohaku-gateway://picker/escape.txt",
    ]) {
      const res = await serveSchemeFile({
        scheme: GATEWAY_SCHEME,
        host: GATEWAY_PICKER_HOST,
        root,
        requestUrl: url,
        method: "GET",
        csp: GATEWAY_PICKER_CSP,
      });
      expect(res.status, url).toBe(404);
      expect(res.headers.get("Content-Security-Policy")).toBe(GATEWAY_PICKER_CSP);
    }
  });

  it("computes SHA-256 CSP hashes for inline scripts only", () => {
    const expectedHash = createHash("sha256").update(inlineScript, "utf8").digest("base64");
    const csp = buildRemoteCsp(join(root, "index.html"));
    expect(csp).toContain(`script-src 'self' 'sha256-${expectedHash}'`);
    expect(csp).not.toContain("script-src 'self' 'unsafe-inline'");
  });
});
