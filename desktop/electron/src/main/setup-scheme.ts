// The privileged custom scheme that serves the bundled setup UI, and nothing else.
import { readFile, realpath } from "node:fs/promises";
import { extname, isAbsolute, relative, resolve, sep } from "node:path";

export const SETUP_SCHEME = "kohaku-setup";
const SETUP_HOST = "app";
export const SETUP_ORIGIN_PREFIX = `${SETUP_SCHEME}://${SETUP_HOST}/`;
export const SETUP_PAGE_URL = `${SETUP_ORIGIN_PREFIX}index.html`;

// The setup UI uses only external script and style files, so no 'unsafe-inline'.
export const SETUP_CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
].join("; ");

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
};

export function isSetupUrl(url: string | undefined): boolean {
  return url !== undefined && url.startsWith(SETUP_ORIGIN_PREFIX);
}

export function mimeType(path: string): string {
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

/** Maps a setup-scheme URL to a path under `root`, or null if it may not be served. */
export function resolveSetupPath(root: string, requestUrl: string): string | null {
  let url: URL;
  let pathname: string;
  try {
    url = new URL(requestUrl);
    // Decoding can reveal separators and dot segments that URL parsing left alone,
    // so containment is checked on the decoded path.
    pathname = decodeURIComponent(url.pathname);
  } catch {
    return null;
  }
  if (
    url.protocol !== `${SETUP_SCHEME}:` ||
    url.host !== SETUP_HOST ||
    url.username !== "" ||
    url.password !== "" ||
    pathname.includes("\0") ||
    pathname.includes("\\")
  ) {
    return null;
  }
  const path = resolve(root, `.${pathname}`);
  return isInside(resolve(root), path) ? path : null;
}

export async function serveSetupFile(root: string, requestUrl: string): Promise<Response> {
  const path = resolveSetupPath(root, requestUrl);
  if (path !== null) {
    try {
      // A symlink inside the UI directory must not lead out of it.
      const [realRoot, realFile] = await Promise.all([realpath(root), realpath(path)]);
      if (isInside(realRoot, realFile)) {
        return new Response(new Uint8Array(await readFile(realFile)), {
          headers: {
            "Content-Type": mimeType(path),
            "Content-Security-Policy": SETUP_CSP,
            "X-Content-Type-Options": "nosniff",
          },
        });
      }
    } catch {
      // Missing files and directories fall through to the 404 below.
    }
  }
  return new Response(null, {
    status: 404,
    headers: { "Content-Security-Policy": SETUP_CSP },
  });
}
