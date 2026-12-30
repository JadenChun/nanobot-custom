// Main process only. Never expose the browser pipe or session IDs to a renderer or agent.
import { execFile, spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { constants } from "node:fs";
import { access, lstat, mkdir, realpath } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";

const run = promisify(execFile);
const flatpakId = "com.google.Chrome";
type Installation = { kind: "native"; executable: string } | { kind: "flatpak" };

export async function discoverLinuxChrome(): Promise<Installation[]> {
  if (process.platform !== "linux") return [];
  const installations: Installation[] = [];
  for (const executable of ["/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/opt/google/chrome/google-chrome"]) {
    try {
      await access(executable, constants.X_OK);
      installations.push({ kind: "native", executable });
      break;
    } catch { /* Try the next standard installation. */ }
  }
  try {
    await run("/usr/bin/flatpak", ["info", flatpakId], { timeout: 5000 });
    installations.push({ kind: "flatpak" });
  } catch { /* Flatpak or Google Chrome is absent. */ }
  return installations;
}

type Result = Record<string, unknown>;
type Pending = {
  resolve: (result: Result) => void;
  reject: (error: Error) => void;
  timer: NodeJS.Timeout;
};
type Listener = (method: string, params: Result, session: string) => void;

// Chrome uses file descriptors 3 and 4 for null-delimited JSON. Map them inside the
// sandbox because Flatpak does not forward extra descriptors. Keep stdout free of logs.
const pipeCommand = 'exec "$@" 3<&0 4>&1 </dev/null 1>&2';

export class ManagedChrome {
  readonly #pending = new Map<number, Pending>();
  readonly #listeners = new Set<Listener>();
  readonly #exit: Promise<void>;
  #next = 0;
  #closed = false;

  private constructor(private readonly child: ChildProcessWithoutNullStreams) {
    this.#exit = new Promise((resolve) => child.once("close", () => {
      this.#disconnect();
      resolve();
    }));
    child.on("error", () => this.#disconnect());
    child.stdin.on("error", () => this.#disconnect());
    child.stdout.on("error", () => this.#disconnect());
    child.stderr.resume();
    let buffer = "";
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      buffer += chunk;
      if (buffer.length > 32 * 1024 * 1024) return this.#disconnect();
      let end: number;
      while ((end = buffer.indexOf("\0")) >= 0) {
        const line = buffer.slice(0, end);
        buffer = buffer.slice(end + 1);
        try {
          const message = JSON.parse(line);
          if (message.id !== undefined) {
            const pending = this.#pending.get(message.id);
            if (!pending) continue;
            clearTimeout(pending.timer);
            this.#pending.delete(message.id);
            if (message.error) pending.reject(new Error("Chrome rejected the command."));
            else pending.resolve(message.result);
          } else if (message.sessionId && message.method) {
            for (const listener of this.#listeners) listener(message.method, message.params, message.sessionId);
          }
        } catch {
          this.#disconnect();
          return;
        }
      }
    });
  }

  // The caller supplies Kohaku's private application data directory, never a personal profile.
  static async launch(installation: Installation, appData: string): Promise<ManagedChrome> {
    const profile = join(await realpath(appData), "managed-chrome", installation.kind);
    await mkdir(profile, { mode: 0o700, recursive: true });
    if (await realpath(profile) !== profile) throw new Error("The Chrome profile path contains a symbolic link.");
    const lock = await lstat(join(profile, "SingletonLock")).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== "ENOENT") throw error;
      return null;
    });
    if (lock) throw new Error("The Chrome profile is in use or locked.");
    const args = [
      "--headless=new", "--no-first-run", "--no-default-browser-check",
      "--disable-background-networking", "--remote-debugging-pipe",
      `--user-data-dir=${profile}`, "about:blank",
    ];
    const child = installation.kind === "flatpak"
      ? spawn("/usr/bin/flatpak", ["run", `--filesystem=${profile}`, "--command=sh", flatpakId,
        "-c", pipeCommand, "sh", "/app/bin/chrome", ...args])
      : spawn("/bin/sh", ["-c", pipeCommand, "sh", installation.executable, ...args]);
    const chrome = new ManagedChrome(child);
    try {
      const version = await chrome.#send("Browser.getVersion");
      if (!String(version.product).startsWith("Chrome/")) throw new Error("Unexpected browser.");
      return chrome;
    } catch (error) {
      await chrome.close();
      throw error;
    }
  }

  #disconnect(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.child.stdin.destroy();
    this.#listeners.clear();
    for (const pending of this.#pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(new Error("Chrome disconnected."));
    }
    this.#pending.clear();
  }

  #send(method: string, params: Result = {}, sessionId?: string): Promise<Result> {
    if (this.#closed) return Promise.reject(new Error("Chrome disconnected."));
    const id = ++this.#next;
    const data = JSON.stringify({ id, method, params, sessionId });
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.#pending.delete(id);
        reject(new Error("Chrome did not respond."));
      }, 15000);
      this.#pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(data + "\0");
    });
  }

  async createPage() {
    const { targetId } = await this.#send("Target.createTarget", { url: "about:blank" });
    if (typeof targetId !== "string") throw new Error("Chrome did not create a page.");
    const close = () => this.#send("Target.closeTarget", { targetId });
    try {
      const { sessionId } = await this.#send("Target.attachToTarget", { targetId, flatten: true });
      if (typeof sessionId !== "string") throw new Error("Chrome did not attach the page.");
      const listeners = new Set<Listener>();
      const unsubscribe = (listener: Listener) => {
        listeners.delete(listener);
        this.#listeners.delete(listener);
      };
      const send = (method: string, params: Result = {}) => this.#send(method, params, sessionId);
      const subscribe = (listener: (method: string, params: Result) => void) => {
        const receive: Listener = (method, params, session) => {
          if (session === sessionId) listener(method, params);
        };
        listeners.add(receive);
        this.#listeners.add(receive);
        return () => unsubscribe(receive);
      };
      return {
        targetId,
        send,
        subscribe,
        // One capture per page. The host distributes the frames to authorized viewers.
        async startPreview(maxEdge: number, onFrame: (jpeg: Buffer) => void) {
          const stop = subscribe((method, params) => {
            if (method !== "Page.screencastFrame") return;
            void send("Page.screencastFrameAck", { sessionId: params.sessionId }).catch(() => {});
            if (typeof params.data === "string") onFrame(Buffer.from(params.data, "base64"));
          });
          try {
            await send("Page.startScreencast", {
              format: "jpeg", quality: 80, maxWidth: maxEdge, maxHeight: maxEdge,
            });
          } catch (error) {
            stop();
            throw error;
          }
          return async () => {
            stop();
            await send("Page.stopScreencast");
          };
        },
        close: () => {
          for (const listener of listeners) unsubscribe(listener);
          return close();
        },
      };
    } catch (error) {
      await close().catch(() => {});
      throw error;
    }
  }

  async close(): Promise<void> {
    const timer = setTimeout(() => this.child.kill("SIGKILL"), 5000);
    try {
      if (!this.#closed) await this.#send("Browser.close").catch(() => {});
      await this.#exit;
    } finally {
      clearTimeout(timer);
    }
  }
}
