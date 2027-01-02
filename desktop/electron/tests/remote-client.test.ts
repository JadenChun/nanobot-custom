import { createHash, createPublicKey, verify } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  createProfile,
  gatewayName,
  normalizeGatewayName,
  parseTarget,
  proofHeaders,
  RemoteClient,
} from "../src/main/remote-client";

const tempDirs: string[] = [];
afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe("gateway display names", () => {
  it("uses the device label for existing profiles and supports a local alias", () => {
    const profile = { origin: "https://fedora.example.ts.net:8443" };
    expect(gatewayName(profile)).toBe("Fedora");
    expect(gatewayName({ ...profile, displayName: normalizeGatewayName("  Office PC  ") })).toBe("Office PC");
    expect(gatewayName({ ...profile, displayName: normalizeGatewayName("  ") })).toBe("Fedora");
  });

  it("rejects invalid display names", () => {
    for (const value of [null, "a".repeat(49), "a\nb", "a\u202eb"]) {
      expect(() => normalizeGatewayName(value)).toThrow();
    }
  });
});

describe("parseTarget", () => {
  const challenge = "1234567890abcdef.abcdefghijklmnop.1234567890abcdef";

  it("accepts a valid kohaku pairing link", () => {
    const parsed = parseTarget(
      `kohaku://pair?origin=${encodeURIComponent("https://box.tailnet.ts.net")}&challenge=${challenge}&installation=desktop-12345&transport=tailscale`,
      "",
    );
    expect(parsed).toEqual({
      origin: "https://box.tailnet.ts.net",
      installation: "desktop-12345",
      challenge,
      code: "",
    });
  });

  it("accepts a direct HTTPS Tailscale origin with an 8-digit code", () => {
    const parsed = parseTarget("https://box.tailnet.ts.net", "12345678");
    expect(parsed.origin).toBe("https://box.tailnet.ts.net");
    expect(parsed.challenge).toBeNull();
    expect(parsed.code).toBe("12345678");
    expect(parsed.installation).toMatch(/^[a-zA-Z0-9][a-zA-Z0-9._-]{7,127}$/);
  });

  it("rejects non-Tailscale hosts, HTTP, bad codes, unknown params, and malformed challenges", () => {
    expect(() => parseTarget("http://box.tailnet.ts.net", "12345678")).toThrow();
    expect(() => parseTarget("https://example.com", "12345678")).toThrow();
    expect(() => parseTarget("https://box.tailnet.ts.net", "1234")).toThrow();
    expect(() =>
      parseTarget(`kohaku://pair?origin=https://box.tailnet.ts.net&challenge=${challenge}&extra=1`, ""),
    ).toThrow();
    expect(() =>
      parseTarget(`kohaku://pair?origin=https://box.tailnet.ts.net&challenge=bad`, ""),
    ).toThrow();
    expect(() =>
      parseTarget(`kohaku://pair?origin=https://box.tailnet.ts.net&challenge=${challenge}&transport=lan`, ""),
    ).toThrow();
  });
});

describe("createProfile and proofHeaders", () => {
  it("produces canonical sorted claims and a valid P-256 DER signature", () => {
    const profile = createProfile(parseTarget("https://box.tailnet.ts.net", "12345678"));
    const pubDer = createPublicKey(profile.privateKey).export({ type: "spki", format: "der" });
    const claims = {
      version: 2,
      purpose: "remote.access",
      instance_id: "inst-1",
      origin: profile.origin,
      installation_id: profile.installation,
      device_fingerprint: createHash("sha256").update(pubDer).digest("hex"),
      device_generation: 1,
      challenge_id: "chal-1",
      nonce: "nonce-1",
      expires_at: Math.floor(Date.now() / 1000) + 60,
    };

    const headers = proofHeaders(profile, claims);
    const bytes = Buffer.from(headers["X-Nanobot-Proof-Claims"]!, "base64url");
    const sig = Buffer.from(headers["X-Nanobot-Device-Signature"]!, "base64url");

    const parsed = JSON.parse(bytes.toString("utf8"));
    expect(Object.keys(parsed)).toEqual(Object.keys(claims).sort());
    expect(verify("sha256", bytes, profile.privateKey, sig)).toBe(true);
  });

  it("rejects mismatched origin, installation, fingerprint, or expired claims", () => {
    const profile = createProfile(parseTarget("https://box.tailnet.ts.net", "12345678"));
    const pubDer = createPublicKey(profile.privateKey).export({ type: "spki", format: "der" });
    const valid = {
      version: 2,
      purpose: "remote.access",
      instance_id: "inst-1",
      origin: profile.origin,
      installation_id: profile.installation,
      device_fingerprint: createHash("sha256").update(pubDer).digest("hex"),
      device_generation: 1,
      challenge_id: "chal-1",
      nonce: "nonce-1",
      expires_at: Math.floor(Date.now() / 1000) + 60,
    };

    expect(() => proofHeaders(profile, { ...valid, origin: "https://other.ts.net" })).toThrow();
    expect(() => proofHeaders(profile, { ...valid, installation_id: "other-id" })).toThrow();
    expect(() => proofHeaders(profile, { ...valid, device_fingerprint: "0".repeat(64) })).toThrow();
    expect(() => proofHeaders(profile, { ...valid, expires_at: Math.floor(Date.now() / 1000) - 5 })).toThrow();
  });
});

describe("RemoteClient end-to-end with mock broker", () => {
  function writeMockBroker(dir: string, mode: "pair_code" | "pair_link" | "recover"): string {
    const script = join(dir, "mock-broker.js");
    writeFileSync(
      script,
      `#!/usr/bin/env node
const readline = require("node:readline");
const crypto = require("node:crypto");
const mode = ${JSON.stringify(mode)};
let cfg = null;
let polled = false;
let activeSocket = 0;
let nextSocket = 42;
const streams = new Set();
const emit = (o) => process.stdout.write(JSON.stringify(o) + "\\n");
const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
  const msg = JSON.parse(line);
  if (!cfg) {
    cfg = msg;
    emit({ event: { type: "node_state", state: "needs_login", login_url: "https://login.tailscale.com/a/test" } });
    setTimeout(() => emit({ event: { type: "node_state", state: "ready" } }), 500);
    return;
  }
  const { id, op, request } = msg;
  if (op === "media_open") {
    if (streams.size >= 8 || msg.token !== "tok-recover") return emit({ id, error: "media refused" });
    streams.add(id);
    return emit({ id, value: { id, status: 200, headers: {} } });
  }
  if (op === "media_close") streams.delete(msg.target);
  if (op === "http") {
    emit({ id, value: id });
    const reqOp = request.operation;
    let body = { ok: true };
    if (reqOp === "mobile_pair_code") {
      body = { status: "pending", comparison_code: "123-456", challenge: "1234567890abcdef.abcdefghijklmnop.1234567890abcdef" };
    } else if (reqOp === "mobile_pair_collect") {
      body = { status: "pending", comparison_code: "789-012" };
    } else if (reqOp === "mobile_pair_poll") {
      if (!polled) {
        polled = true;
        body = { status: "pending", comparison_code: "789-012" };
      } else {
        body = {
          status: "approved",
          proof_challenge: {
            version: 2,
            purpose: "remote.access",
            instance_id: "gw-1",
            origin: cfg.origin,
            installation_id: cfg.installation_id,
            device_fingerprint: mode === "pair_code" ? undefined : undefined,
            device_generation: 1,
            challenge_id: "chal-1",
            nonce: "nonce-1",
            expires_at: Math.ceil(Date.now() / 1000) + 60,
          },
        };
        if (globalThis.__fp) body.proof_challenge.device_fingerprint = globalThis.__fp;
      }
    } else if (reqOp === "mobile_pair_prove" || reqOp === "mobile_pair_recover_complete") {
      body = { access_token: "tok-" + mode, installation_id: cfg.installation_id };
    } else if (reqOp === "mobile_pair_recover") {
      globalThis.__fp = crypto.createHash("sha256").update(Buffer.from(request.headers["X-Nanobot-Device-Key"], "base64url")).digest("hex");
      body = {
        proof_challenge: {
          version: 2,
          purpose: "remote.access",
          instance_id: "gw-1",
          origin: cfg.origin,
          installation_id: cfg.installation_id,
          device_fingerprint: globalThis.__fp,
          device_generation: 1,
          challenge_id: "chal-rec",
          nonce: "nonce-rec",
          expires_at: Math.ceil(Date.now() / 1000) + 60,
        },
      };
    } else if (reqOp === "mobile_handshake") {
      body = { capabilities: { chat: true } };
    }
    if (request.headers && request.headers["X-Nanobot-Device-Key"]) {
      globalThis.__fp = crypto.createHash("sha256").update(Buffer.from(request.headers["X-Nanobot-Device-Key"], "base64url")).digest("hex");
    }
    if (reqOp === "mobile_pair_poll" && body.status === "approved") {
      body.proof_challenge.device_fingerprint = globalThis.__fp;
    }
    emit({ event: { type: "http_response", request_id: id, status: 200, body_base64: Buffer.from(JSON.stringify(body)).toString("base64") } });
    return;
  }
  if (op === "open") {
    if (activeSocket) return emit({ id, error: "operation already in progress" });
    activeSocket = nextSocket++;
    return emit({ id, value: activeSocket });
  }
  if (op === "close" && msg.target === activeSocket) activeSocket = 0;
  if (op === "send" && msg.target !== activeSocket) return emit({ id, error: "wrong socket" });
  emit({ id, value: true });
});
`,
      { mode: 0o755 },
    );
    return script;
  }

  it("handles needs_login -> ready, recovery, handshake, transport ops, and clean stop", async () => {
    const dir = mkdtempSync(join(tmpdir(), "kohaku-rc-"));
    tempDirs.push(dir);
    const profile = createProfile(parseTarget("https://box.tailnet.ts.net", "12345678"));
    const broker = writeMockBroker(dir, "recover");
    const client = new RemoteClient(profile, broker, dir);
    let failed = 0;
    client.onFailure = () => { failed++; };
    const updates: Array<[string, boolean | undefined]> = [];

    await client.connect((text, login) => updates.push([text, login]));
    expect(updates.some(([, login]) => login === true)).toBe(true);
    expect(await client.transport("open", 0, null)).toBe(42);
    expect(await client.transport("send", 42, new TextEncoder().encode("hi"))).toBe(true);
    expect(await client.transport("auth", 42, null)).toBe(true);
    expect(await client.transport("resume", 0, null)).toBe(true);
    // Reload without a renderer close, then a late close from the old page.
    expect(await client.transport("open", 0, null)).toBe(43);
    await client.transport("close", 42, null);
    expect(await client.transport("send", 43, new Uint8Array([1]))).toBe(true);
    const opening = client.transport("open", 0, null);
    const retiring = client.retireSocket();
    expect(await opening).toBe(44);
    await retiring;
    expect(await client.transport("open", 0, null)).toBe(45);
    expect(await client.transport("cancel", 9999, null)).toBeUndefined();

    client.stop();
    expect(failed).toBe(1);
    await expect(client.transport("open", 0, null)).rejects.toThrow();
  });

  it("queues gallery requests behind native streams and skips cancelled reads", async () => {
    const dir = mkdtempSync(join(tmpdir(), "kohaku-media-"));
    tempDirs.push(dir);
    const profile = createProfile(parseTarget("https://box.tailnet.ts.net", "12345678"));
    const client = new RemoteClient(profile, writeMockBroker(dir, "recover"), dir);
    try {
      await client.connect(() => {});
      const path = "/mobile/v1/media/sig/payload";
      const batch = await Promise.all(Array.from({ length: 8 }, () => client.openMedia(path, "")));
      const abort = new AbortController();
      const cancelled = expect(client.openMedia(path, "", abort.signal)).rejects.toThrow("Cancelled");
      abort.abort();
      const waiting = client.openMedia(path, "");
      await batch.shift()!.close();
      await cancelled;
      batch.push(await waiting);
      await Promise.all(batch.map(stream => stream.close()));
    } finally {
      client.stop();
    }
  });

  it("pairs by link with poll and device proof", async () => {
    const dir = mkdtempSync(join(tmpdir(), "kohaku-rc-pair-"));
    tempDirs.push(dir);
    const challenge = "1234567890abcdef.abcdefghijklmnop.1234567890abcdef";
    const target = parseTarget(
      `kohaku://pair?origin=https://box.tailnet.ts.net&challenge=${challenge}&installation=desktop-12345`,
      "",
    );
    const profile = createProfile(target);
    const broker = writeMockBroker(dir, "pair_link");
    const client = new RemoteClient(profile, broker, dir);
    const updates: string[] = [];

    try {
      await client.connect((text) => updates.push(text), target);
      expect(updates.some((u) => u.includes("789-012"))).toBe(true);
    } finally {
      client.stop();
    }
  });
});
