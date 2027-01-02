import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash, createPublicKey, generateKeyPairSync, randomBytes, randomUUID, sign } from "node:crypto";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";

export type Profile = {
  id: string;
  origin: string;
  displayName?: string;
  installation: string;
  privateKey: string;
  stateKey: string;
};

export function gatewayName(profile: Pick<Profile, "origin" | "displayName">) {
  const machine = new URL(profile.origin).hostname.split(".")[0]!;
  return profile.displayName || machine.charAt(0).toUpperCase() + machine.slice(1);
}

export function normalizeGatewayName(value: unknown) {
  if (typeof value !== "string" || value.length > 48 || /[\p{Cc}\p{Bidi_Control}]/u.test(value))
    throw Error("Use a single line of up to 48 characters.");
  return value.trim();
}

type Headers = Record<string, string>;
type Event = {
  type: string; code?: string; state?: string; login_url?: string; request_id?: number;
  status?: number; body_base64?: string; headers?: Headers;
};
type Delivery = {
  status?: string; comparison_code?: string; challenge?: string; installation_id?: string;
  access_token?: string; proof_challenge?: Record<string, unknown>; error?: string;
};

export function parseTarget(input: string, code: string) {
  const link = new URL(input.trim());
  const pairing = link.protocol === "kohaku:";
  if (pairing && (link.host !== "pair" || link.username || link.password || link.hash ||
      link.pathname || (link.searchParams.has("transport") && link.searchParams.get("transport") !== "tailscale") || [...link.searchParams.keys()].some(key =>
        !["origin", "challenge", "installation", "transport"].includes(key) ||
        link.searchParams.getAll(key).length !== 1))) throw Error("Invalid pairing link");
  const origin = pairing ? new URL(link.searchParams.get("origin") ?? "") : link;
  if (origin.protocol !== "https:" || origin.username || origin.password || origin.hash ||
      origin.search || origin.pathname !== "/" || !origin.hostname.endsWith(".ts.net")) {
    throw Error("Enter the HTTPS Tailscale address shown in Remote Access.");
  }
  const challenge = link.searchParams.get("challenge");
  if (pairing) challengeHeaders(challenge);
  else if (!/^\d{8}$/.test(code)) throw Error("Enter the eight-digit setup code.");
  const installation = link.searchParams.get("installation") ?? randomUUID();
  if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{7,127}$/.test(installation)) throw Error("Invalid device ID");
  return { origin: origin.origin, installation, challenge, code };
}

export function createProfile(target: ReturnType<typeof parseTarget>): Profile {
  const { privateKey } = generateKeyPairSync("ec", { namedCurve: "prime256v1" });
  return { id: randomUUID(), origin: target.origin, installation: target.installation,
    privateKey: privateKey.export({ type: "pkcs8", format: "pem" }).toString(),
    stateKey: randomBytes(32).toString("base64") };
}

function challengeHeaders(value?: string | null): Headers {
  if (!value || !/^[a-zA-Z0-9-]{16,64}\.[\w-]{16,128}\.[\w-]{16,128}$/.test(value))
    throw Error("Invalid pairing challenge. Copy a fresh link.");
  const [id, nonce, secret] = value.split(".");
  return { "X-Nanobot-Pairing-Id": id!, "X-Nanobot-Pairing-Nonce": nonce!,
    "X-Nanobot-Pairing-Secret": secret! };
}

function publicKey(profile: Profile) {
  return createPublicKey(profile.privateKey).export({ type: "spki", format: "der" });
}

export function proofHeaders(profile: Profile, claims?: Record<string, unknown>) {
  const integers = ["version", "device_generation", "expires_at"];
  const fields = [...integers, "purpose", "instance_id", "origin", "installation_id",
    "device_fingerprint", "challenge_id", "nonce"].sort();
  if (!claims || Object.keys(claims).length !== fields.length ||
      fields.some(key => integers.includes(key)
        ? !Number.isSafeInteger(claims[key]) || Number(claims[key]) < 1
        : typeof claims[key] !== "string" || !claims[key]) ||
      claims.version !== 2 || claims.purpose !== "remote.access" ||
      claims.origin !== profile.origin || claims.installation_id !== profile.installation ||
      claims.device_fingerprint !== createHash("sha256").update(publicKey(profile)).digest("hex") ||
      Number(claims.expires_at) <= Date.now() / 1000) throw Error("Gateway device proof mismatch");
  const bytes = Buffer.from(JSON.stringify(claims, fields));
  return { "X-Nanobot-Proof-Claims": bytes.toString("base64url"),
    "X-Nanobot-Device-Signature": sign("sha256", bytes, profile.privateKey).toString("base64url") };
}

type Pending = { resolve: (value: unknown) => void; reject: (error: Error) => void };
export class RemoteClient {
  private child: ChildProcessWithoutNullStreams;
  private sequence = 0;
  private pending = new Map<number, Pending>();
  private requests = new Map<number, Pending>();
  private early = new Map<number, Event>();
  private token = "";
  private mediaCount = 0;
  private mediaQueue: Array<() => void> = [];
  private rotating?: Promise<boolean>;
  private socket?: Promise<number>;
  private state = "starting";
  login = "";
  onEvent: (event: Event) => void = () => {};
  onFailure: () => void = () => {};

  constructor(readonly profile: Profile, executable: string, directory: string) {
    const child = this.child = spawn(executable, [], { cwd: directory, stdio: "pipe" });
    child.stderr.resume();
    child.stdin.on("error", () => this.stop());
    child.on("error", () => this.stop());
    child.on("exit", () => this.stop());
    const lines = createInterface({ input: child.stdout });
    lines.on("line", line => {
      try {
        const { id, error, value, event } = JSON.parse(line);
        if (event) this.receive(event);
        else if (error) this.pending.get(id)?.reject(Error(error));
        else this.pending.get(id)?.resolve(value);
      } catch { this.stop(); }
    });
    child.stdin.write(JSON.stringify({ origin: profile.origin, installation_id: profile.installation,
      state_dir: directory, state_key_base64: profile.stateKey,
      hostname: "kohaku-desktop-" + profile.id.slice(0, 6) }) + "\n");
  }

  private receive(event: Event) {
    if (this.state === "closed") return;
    if (event.type === "node_state") {
      this.state = event.state ?? "error";
      this.login = event.login_url ?? "";
      this.onEvent({ type: "node_state", state: this.state });
    } else if (event.request_id) {
      const pending = this.requests.get(event.request_id);
      if (pending) pending.resolve(event);
      else if (this.early.size < 64) this.early.set(event.request_id, event);
    } else if (event.type.startsWith("ws_")) this.onEvent(event);
  }

  private wait<T>(map: Map<number, Pending>, id: number, timeout: number) {
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        map.delete(id);
        reject(Error("Gateway request timed out"));
      }, timeout);
      const finish = () => { clearTimeout(timer); map.delete(id); };
      map.set(id, {
        resolve: value => { finish(); resolve(value as T); },
        reject: error => { finish(); reject(error); },
      });
    });
  }

  private call<T>(op: string, args: object = {}): Promise<T> {
    if (this.state === "closed" || this.pending.size >= 80 || this.child.stdin.writableNeedDrain)
      return Promise.reject(Error("Transport unavailable or busy"));
    const id = ++this.sequence;
    // Media opens have a five-minute native context. Keep the reply correlated
    // so a late stream ID can still be closed after cancellation.
    const result = this.wait<T>(this.pending, id, op === "media_open" ? 305000 : 35000);
    this.child.stdin.write(JSON.stringify({ id, op, ...args }) + "\n");
    return result;
  }

  // Match the native broker's eight stream slots. Gallery loads may fan out
  // beyond that limit. Hold each slot until native close has completed.
  async openMedia(path: string, range: string, signal?: AbortSignal) {
    if (this.mediaCount >= 8) {
      if (this.mediaQueue.length >= 128) throw Error("Media queue full");
      await new Promise<void>(resolve => this.mediaQueue.push(resolve));
    } else {
      this.mediaCount++;
    }
    const release = () => {
      const next = this.mediaQueue.shift();
      if (next) next();
      else this.mediaCount--;
    };
    try {
      if (signal?.aborted) throw Error("Cancelled");
      const info = await this.call<{ id: number; status: number; headers: Headers }>(
        "media_open", { token: this.token, request: { path, headers: { Range: range } } },
      );
      return {
        ...info,
        read: () => this.call<string>("media_read", { target: info.id }),
        close: () => this.call("media_close", { target: info.id }).finally(release),
      };
    } catch (error) {
      release();
      throw error;
    }
  }

  private async http(request: object, publish = false) {
    const id = await this.call<number>("http", { request });
    const response = this.wait<Event>(this.requests, id, 125000);
    const early = this.early.get(id);
    this.early.delete(id);
    if (early) this.requests.get(id)?.resolve(early);
    if (publish) {
      void response.then(event => this.onEvent(event), () =>
        this.onEvent({ type: "http_error", request_id: id, code: "transport_closed" }));
    }
    return { id, response };
  }

  private async pairRequest(action: string, headers: Headers): Promise<Delivery> {
    const { response } = await this.http({ operation: "mobile_pair_" + action.replace("/", "_"),
      path: "/mobile/v1/pair/" + action, method: "GET", headers, native: true, timeout_ms: 20000 });
    const event = await response;
    if (!event.status) throw Error("Gateway unreachable. Check Tailscale and Remote Access.");
    if (!event.body_base64) throw Error("Gateway unavailable (HTTP " + event.status + ")");
    const result = JSON.parse(Buffer.from(event.body_base64, "base64").toString()) as Delivery;
    if (event.status !== 200) throw Error(result.error || "Pairing failed (" + event.status + ")");
    return result;
  }

  private identity() {
    return { "X-Nanobot-Installation": this.profile.installation,
      "X-Nanobot-Device-Key": publicKey(this.profile).toString("base64url") };
  }

  private accept(result: Delivery) {
    if (!result.access_token || result.installation_id !== this.profile.installation)
      throw Error("The gateway did not confirm this device.");
    this.token = result.access_token;
    return true;
  }

  private async recover() {
    const request = await this.pairRequest("recover", this.identity());
    return this.accept(await this.pairRequest("recover/complete", {
      "X-Nanobot-Installation": this.profile.installation,
      ...proofHeaders(this.profile, request.proof_challenge),
    }));
  }

  private refresh() {
    this.rotating ??= this.recover().finally(() => { this.rotating = undefined; });
    return this.rotating;
  }

  async connect(update: (text: string, login?: boolean) => void, target?: ReturnType<typeof parseTarget>) {
    update("Connecting to Tailscale…");
    const deadline = Date.now() + 300000;
    while (this.state !== "ready") {
      if (this.state === "closed" || this.state === "error" || Date.now() > deadline)
        throw Error("Tailscale could not connect. Try again.");
      if (this.login) update("Sign in to the gateway’s tailnet.", true);
      await delay(400);
    }
    update("Connecting to " + gatewayName(this.profile) + "…");
    if (target) {
      const collect = target.challenge ? challengeHeaders(target.challenge) : { "X-Nanobot-Pairing-Code": target.code };
      let result = await this.pairRequest(target.challenge ? "collect" : "code",
        { ...collect, ...this.identity(), "X-Nanobot-Label": "Kohaku Desktop" });
      const headers = challengeHeaders(target.challenge || result.challenge);
      while (result.status !== "approved") {
        if (Date.now() > deadline) throw Error("Pairing expired. Request a fresh code.");
        update("Approve this device on the host. Compare code " + (result.comparison_code ?? "…"));
        await delay(1800);
        result = await this.pairRequest("poll", headers);
      }
      this.accept(result.access_token ? result : await this.pairRequest("prove", {
        "X-Nanobot-Pairing-Id": headers["X-Nanobot-Pairing-Id"]!,
        ...proofHeaders(this.profile, result.proof_challenge),
      }));
    } else await this.refresh();
    const { response } = await this.http({ operation: "mobile_handshake", method: "GET",
      path: "/mobile/v1/handshake", headers: this.auth() });
    if ((await response).status !== 200) throw Error("Gateway handshake failed");
  }

  private auth() { return { Authorization: "Bearer " + this.token }; }

  // A renderer can disappear without running its cleanup. The broker outlives
  // reloads and owns just one socket, including an in-progress handshake.
  async retireSocket(target?: number) {
    const socket = this.socket;
    if (!socket) return;
    const id = await socket.catch(() => undefined);
    if (target !== undefined && target !== id) return;
    if (this.socket === socket) this.socket = undefined;
    if (id) await this.call("close", { target: id }).catch(() => undefined);
  }

  async transport(op: string, target: number, data: unknown) {
    switch (op) {
      case "http": {
        const request = data as { operation: string; method: string; path: string;
          bodyBase64?: string; timeoutMs?: number; headers?: Headers };
        if (!request.operation.startsWith("mobile_") || request.bodyBase64 && request.bodyBase64.length > 1400000)
          throw Error("Invalid request");
        const headers = Object.fromEntries(Object.entries(request.headers ?? {}).filter(([key]) =>
          /^(accept|content-type|range|if-none-match)$/i.test(key)));
        return (await this.http({ operation: request.operation, path: request.path,
          method: request.method, body_base64: request.bodyBase64, timeout_ms: request.timeoutMs,
          headers: { ...headers, ...this.auth() } }, true)).id;
      }
      case "open": {
        const ready = this.retireSocket();
        this.socket = ready.then(() => this.call<number>("open", { token: this.token }));
        return this.socket;
      }
      case "send":
        if (!(data instanceof Uint8Array) || data.length > 37748736) throw Error("Invalid frame");
        return this.call("send", { target, data: Buffer.from(data).toString("base64") });
      case "auth":
        await this.call("send", { target, data: Buffer.from(JSON.stringify({
          type: "auth_refresh", access_token: this.token })).toString("base64") });
        return true;
      case "close": return this.retireSocket(target);
      case "ping": case "resume": return this.call(op, { target });
      case "cancel":
        if (this.requests.has(target)) return this.call("cancel", { target });
        return;
      case "refresh": return this.refresh();
      default: throw Error("Unsupported transport operation");
    }
  }

  stop() {
    if (this.state === "closed") return;
    this.state = "closed";
    const child = this.child;
    const timer = setTimeout(() => {
      try { child.kill(); } catch {}
    }, 3000);
    timer.unref?.();
    child.once("exit", () => clearTimeout(timer));
    child.stdin.end();
    for (const map of [this.pending, this.requests])
      for (const pending of map.values()) pending.reject(Error("Transport closed"));
    this.onFailure();
  }
}
