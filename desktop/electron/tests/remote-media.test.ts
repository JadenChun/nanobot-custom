import { describe, expect, it, vi } from "vitest";
import { serveRemoteMedia } from "../src/main/remote-media";

const host = "fedora.example.ts.net";
const url = "kohaku-remote://" + host + "/api/media/abc_1/def-2";
function fixture(status = 206) {
  const read = vi.fn().mockResolvedValueOnce("AAEC").mockResolvedValue("");
  const close = vi.fn(async () => undefined);
  const openMedia = vi.fn(async () => ({
    id: 42, status, headers: { "Content-Type": "video/mp4", "Content-Range": "bytes 4-6/10" },
    read, close,
  }));
  return { openMedia, read, close };
}

describe("remote media", () => {
  it("streams a signed range and releases the stream at EOF", async () => {
    const client = fixture();
    const request = new Request(url, { headers: { Range: "bytes=4-6" } });
    const response = await serveRemoteMedia(request, host, client);
    expect(client.openMedia).toHaveBeenCalledWith("/mobile/v1/media/abc_1/def-2", "bytes=4-6", request.signal);
    expect(response.status).toBe(206);
    expect(response.headers.get("content-range")).toBe("bytes 4-6/10");
    expect(response.headers.get("content-security-policy")).toContain("sandbox");
    expect(new Uint8Array(await response.arrayBuffer())).toEqual(new Uint8Array([0, 1, 2]));
    expect(client.close).toHaveBeenCalledOnce();
  });

  it("does not proxy unrelated hosts, operations, query strings or multi-ranges", async () => {
    const client = fixture();
    for (const request of [
      new Request(url.replace(host, "other.ts.net")), new Request(url + "?other=1"),
      new Request(url + "/extra"), new Request(url, { method: "POST" }),
      new Request(url, { headers: { Range: "bytes=1-2,3-4" } }),
    ]) expect((await serveRemoteMedia(request, host, client)).ok).toBe(false);
    expect(client.openMedia).not.toHaveBeenCalled();
  });

  it("discards denial bodies and closes cancelled streams exactly once", async () => {
    const denied = fixture(403);
    const response = await serveRemoteMedia(new Request(url), host, denied);
    expect(response.status).toBe(403);
    expect(denied.read).not.toHaveBeenCalled();
    expect(denied.close).toHaveBeenCalledOnce();
    const client = fixture(200);
    const controller = new AbortController();
    const stream = await serveRemoteMedia(new Request(url, { signal: controller.signal }), host, client);
    controller.abort();
    await stream.body?.cancel();
    expect(client.close).toHaveBeenCalledOnce();
  });
});
