// Custom-scheme static file serving for the gateway picker and remote WebUI.
// Uses fs.readFile/realpath so Electron reads cleanly inside app.asar even with
// grantFileProtocolExtraPrivileges disabled.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { readFile, realpath } from "node:fs/promises";
import { extname, isAbsolute, relative, resolve, sep } from "node:path";

export const GATEWAY_SCHEME = "kohaku-gateway";
export const GATEWAY_PICKER_HOST = "picker";
export const GATEWAY_PICKER_ORIGIN = `${GATEWAY_SCHEME}://${GATEWAY_PICKER_HOST}`;
export const GATEWAY_PICKER_URL = `${GATEWAY_PICKER_ORIGIN}/index.html`;

export const GATEWAY_PICKER_CSP = [
  "default-src 'none'",
  "script-src 'self'",
  "style-src 'self'",
  "img-src 'self'",
  "form-action 'none'",
  "base-uri 'none'",
  "frame-ancestors 'none'",
].join("; ");

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
  ".otf": "font/otf",
  ".wasm": "application/wasm",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".ogg": "audio/ogg",
  ".mp4": "video/mp4",
  ".webm": "video/webm",
  ".txt": "text/plain; charset=utf-8",
  ".xml": "application/xml; charset=utf-8",
  ".map": "application/json; charset=utf-8",
};

function mimeType(path: string): string {
  return MIME_TYPES[extname(path).toLowerCase()] ?? "application/octet-stream";
}

function isInside(root: string, path: string): boolean {
  const fromRoot = relative(root, path);
  return (
    fromRoot !== "" &&
    fromRoot !== ".." &&
    !fromRoot.startsWith(`..${sep}`) &&
    !isAbsolute(fromRoot)
  );
}

export function inlineScriptHashes(htmlPath: string): string[] {
  try {
    const html = readFileSync(htmlPath, "utf8");
    const hashes: string[] = [];
    const regex = /<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi;
    let match: RegExpExecArray | null;
    while ((match = regex.exec(html)) !== null) {
      const body = match[1] ?? "";
      if (body.length > 0) {
        const hash = createHash("sha256").update(body, "utf8").digest("base64");
        hashes.push(`'sha256-${hash}'`);
      }
    }
    return hashes;
  } catch {
    return [];
  }
}

export function buildRemoteCsp(indexHtmlPath: string): string {
  const scriptSrc = ["'self'", ...inlineScriptHashes(indexHtmlPath)].join(" ");
  return `default-src 'self'; script-src ${scriptSrc}; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; object-src 'none'; frame-src 'none'; base-uri 'none'; form-action 'none'`;
}

export type ServeSchemeOptions = {
  scheme: string;
  host: string;
  root: string;
  requestUrl: string;
  method: string;
  csp: string;
};

export async function serveSchemeFile({
  scheme,
  host,
  root,
  requestUrl,
  method,
  csp,
}: ServeSchemeOptions): Promise<Response> {
  if (method !== "GET") {
    return new Response(null, { status: 403 });
  }
  let url: URL;
  let pathname: string;
  try {
    url = new URL(requestUrl);
    pathname = decodeURIComponent(url.pathname);
  } catch {
    return new Response(null, { status: 403 });
  }
  if (pathname === "/") pathname = "/index.html";
  if (
    url.protocol !== `${scheme}:` ||
    url.host !== host ||
    url.username !== "" ||
    url.password !== "" ||
    pathname.includes("\0") ||
    pathname.includes("\\")
  ) {
    return new Response(null, { status: 403 });
  }
  const resolvedRoot = resolve(root);
  const path = resolve(resolvedRoot, `.${pathname}`);
  if (!isInside(resolvedRoot, path)) {
    return new Response(null, { status: 403 });
  }
  try {
    const [realRoot, realFile] = await Promise.all([realpath(resolvedRoot), realpath(path)]);
    if (isInside(realRoot, realFile)) {
      return new Response(new Uint8Array(await readFile(realFile)), {
        headers: {
          "Content-Type": mimeType(path),
          "Content-Security-Policy": csp,
          "X-Content-Type-Options": "nosniff",
        },
      });
    }
  } catch {
    // Missing files and unreadable paths fall through to 404 below.
  }
  return new Response(null, {
    status: 404,
    headers: { "Content-Security-Policy": csp },
  });
}
