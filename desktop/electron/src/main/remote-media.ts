import { REMOTE_SCHEME } from "./navigation";
import type { RemoteClient } from "./remote-client";

// Only signed, same-gateway reads enter the native media stream. The renderer
// never receives a bearer token or a general-purpose gateway proxy.
export async function serveRemoteMedia(
  request: Request, host: string, client?: Pick<RemoteClient, "openMedia">,
): Promise<Response> {
  const url = new URL(request.url);
  const range = request.headers.get("Range") ?? "";
  if (request.method !== "GET" || url.protocol !== REMOTE_SCHEME + ":" ||
      url.host !== host || url.username || url.password || url.search || url.hash ||
      !/^\/api\/media\/[A-Za-z0-9_-]{1,128}\/[A-Za-z0-9_-]{1,512}$/.test(url.pathname))
    return new Response(null, { status: 403 });
  if (range && !/^bytes=(?:\d{1,19}-\d{0,19}|-\d{1,19})$/.test(range))
    return new Response(null, { status: 416 });
  if (!client || request.signal.aborted) return new Response(null, { status: 503 });

  const path = url.pathname.replace("/api/", "/mobile/v1/");
  const media = await client.openMedia(path, range, request.signal).catch(() => null);
  if (!media) return new Response(null, { status: 502 });
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    request.signal.removeEventListener("abort", close);
    void media.close().catch(() => {});
  };
  if (request.signal.aborted || (media.status !== 200 && media.status !== 206)) {
    close();
    return new Response(null, { status: media.status >= 400 && media.status < 600 ? media.status : 502 });
  }
  request.signal.addEventListener("abort", close, { once: true });
  try {
    const headers = new Headers(media.headers);
    headers.set("Cache-Control", "no-store");
    headers.set("X-Content-Type-Options", "nosniff");
    headers.set("Content-Security-Policy", "default-src 'none'; sandbox");
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
    const body = new ReadableStream<Uint8Array>({
      async pull(controller) {
        try {
          const chunk = await media.read();
          if (closed) return;
          if (chunk) controller.enqueue(Buffer.from(chunk, "base64"));
          else { controller.close(); close(); }
        } catch (error) {
          if (!closed) controller.error(error);
          close();
        }
      },
      cancel: close,
    });
    return new Response(body, { status: media.status, headers });
  } catch {
    close();
    return new Response(null, { status: 502 });
  }
}
