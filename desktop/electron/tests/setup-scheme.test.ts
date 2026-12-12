import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  isSetupUrl,
  mimeType,
  resolveSetupPath,
  serveSetupFile,
  SETUP_CSP,
} from "../src/main/setup-scheme";

let base: string;
let root: string;

beforeAll(() => {
  base = mkdtempSync(join(tmpdir(), "kohaku-setup-"));
  root = join(base, "dist");
  mkdirSync(root);
  writeFileSync(join(root, "index.html"), "<!doctype html>");
  writeFileSync(join(base, "secret.txt"), "secret");
  symlinkSync(join(base, "secret.txt"), join(root, "link.txt"));
});

afterAll(() => rmSync(base, { recursive: true, force: true }));

describe("setup scheme paths", () => {
  it("resolves files inside the UI directory", () => {
    expect(resolveSetupPath(root, "kohaku-setup://app/index.html")).toBe(join(root, "index.html"));
    expect(resolveSetupPath(root, "kohaku-setup://app/a%20b.js?v=1#x")).toBe(join(root, "a b.js"));
  });

  it("never resolves outside the UI directory", () => {
    for (const path of [
      "../secret.txt",
      "%2e%2e/secret.txt",
      "..%2fsecret.txt",
      "%2e%2e%2f%2e%2e%2fetc%2fpasswd",
      "a/..%2f..%2fsecret.txt",
    ]) {
      const resolved = resolveSetupPath(root, `kohaku-setup://app/${path}`);
      expect(resolved === null || resolved.startsWith(`${root}/`), path).toBe(true);
    }
    expect(resolveSetupPath(root, "kohaku-setup://app/..%2fsecret.txt")).toBeNull();
    expect(resolveSetupPath(root, "kohaku-setup://app/..%5csecret.txt")).toBeNull();
  });

  // Electron's fs reads through app.asar, so a packaged root is an ordinary path here.
  it("maps and contains paths under a UI directory inside app.asar", () => {
    const packaged = "/opt/app/resources/app.asar/ui";
    expect(resolveSetupPath(packaged, "kohaku-setup://app/index.html")).toBe(
      `${packaged}/index.html`,
    );
    expect(resolveSetupPath(packaged, "kohaku-setup://app/..%2fpackage.json")).toBeNull();
  });

  it("rejects other origins and malformed URLs", () => {
    for (const url of [
      "kohaku-setup://other/index.html",
      "kohaku-setup://user@app/index.html",
      "kohaku-setup://app:1/index.html",
      "https://app/index.html",
      "kohaku-setup://app/%00",
      "kohaku-setup://app/%zz",
      "kohaku-setup://app/",
      "not a url",
    ]) {
      expect(resolveSetupPath(root, url), url).toBeNull();
    }
  });

  it("recognizes only the setup origin", () => {
    expect(isSetupUrl("kohaku-setup://app/index.html")).toBe(true);
    for (const url of [
      undefined,
      "",
      "kohaku-setup://app",
      "kohaku-setup://app.evil/index.html",
      "http://127.0.0.1:8765/",
    ]) {
      expect(isSetupUrl(url), String(url)).toBe(false);
    }
  });

  it("maps MIME types", () => {
    expect(mimeType("index.html")).toBe("text/html; charset=utf-8");
    expect(mimeType("main.js")).toBe("text/javascript; charset=utf-8");
    expect(mimeType("style.CSS")).toBe("text/css; charset=utf-8");
    expect(mimeType("icon.png")).toBe("image/png");
    expect(mimeType("unknown.bin")).toBe("application/octet-stream");
  });

  it("serves files with the CSP and 404s everything else", async () => {
    const page = await serveSetupFile(root, "kohaku-setup://app/index.html");
    expect(page.status).toBe(200);
    expect(page.headers.get("content-type")).toBe("text/html; charset=utf-8");
    expect(page.headers.get("content-security-policy")).toBe(SETUP_CSP);
    expect(await page.text()).toBe("<!doctype html>");

    for (const path of ["missing.js", "..%2fsecret.txt", "link.txt"]) {
      const response = await serveSetupFile(root, `kohaku-setup://app/${path}`);
      expect(response.status, path).toBe(404);
    }
  });
});
