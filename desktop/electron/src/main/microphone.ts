// The microphone permission. macOS asks the system. Linux has its own prompt and remembers the
// answer in a private file, which the earlier Rust shell also wrote.

import {
  closeSync,
  constants,
  fstatSync,
  fsyncSync,
  openSync,
  readSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname } from "node:path";
import type { MessageBoxOptions, SystemPreferences } from "electron";
import { preferencePath, type Roots } from "./preferences";

export type MicrophoneDeps = {
  /** Locates the choice file. Its platform selects the behavior. */
  roots: Roots;
  systemPreferences: Pick<SystemPreferences, "getMediaAccessStatus" | "askForMediaAccess">;
  /** `dialog.showMessageBox`, bound to the chat window. */
  showMessageBox: (options: MessageBoxOptions) => Promise<{ response: number }>;
};

export type MediaQuery = {
  /** The serialized origin asking for access. */
  origin: string;
  /** The current gateway's serialized origin. */
  allowedGatewayOrigin: string;
  mediaTypes: readonly string[];
  platform: string;
};

/** "ask": not allowed yet, but a permission request may put the question to the user. */
export type MediaDecision = "grant" | "ask" | "deny";

const NOFOLLOW_NONBLOCK = constants.O_NOFOLLOW | constants.O_NONBLOCK;

function choicePath(roots: Roots): string | null {
  try {
    return `${dirname(preferencePath(roots))}/microphone`;
  } catch {
    return null;
  }
}

function readChoice(roots: Roots): boolean | null {
  const path = choicePath(roots);
  if (path === null) return null;
  try {
    const fd = openSync(path, constants.O_RDONLY | NOFOLLOW_NONBLOCK);
    try {
      if (!fstatSync(fd).isFile()) return null;
      // Two bytes are enough to reject anything longer than one.
      const buffer = Buffer.alloc(2);
      let length = 0;
      let count = -1;
      while (length < buffer.length && count !== 0) {
        count = readSync(fd, buffer, length, buffer.length - length, null);
        length += count;
      }
      const choice = buffer.toString("latin1", 0, length);
      return choice === "1" ? true : choice === "0" ? false : null;
    } finally {
      closeSync(fd);
    }
  } catch {
    return null;
  }
}

function syncAndClose(fd: number, write?: string): void {
  try {
    if (write !== undefined) writeFileSync(fd, write);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

/** A choice that cannot be saved is asked for again next time. */
function writeChoice(roots: Roots, allowed: boolean): void {
  const path = choicePath(roots);
  if (path === null) return;
  const temporary = `${path}.tmp`;
  try {
    const fd = openSync(
      temporary,
      constants.O_WRONLY | constants.O_CREAT | constants.O_TRUNC | NOFOLLOW_NONBLOCK,
      0o600,
    );
    try {
      syncAndClose(fd, allowed ? "1" : "0");
      renameSync(temporary, path);
    } catch (error) {
      unlinkSync(temporary);
      throw error;
    }
    syncAndClose(openSync(dirname(path), constants.O_RDONLY));
  } catch {
    // Not saved.
  }
}

/** What may happen for this query, without prompting. */
export function decideMediaPermission(
  { origin, allowedGatewayOrigin, mediaTypes, platform }: MediaQuery,
  { roots, systemPreferences }: Pick<MicrophoneDeps, "roots" | "systemPreferences">,
): MediaDecision {
  if (origin === "" || origin === "null" || origin !== allowedGatewayOrigin) return "deny";
  if (mediaTypes.length === 0 || mediaTypes.some((type) => type !== "audio")) return "deny";
  if (platform === "darwin") {
    const status = systemPreferences.getMediaAccessStatus("microphone");
    if (status === "granted") return "grant";
    return status === "not-determined" ? "ask" : "deny";
  }
  if (platform !== "linux") return "deny";
  // As in the Rust shell, a remembered "Not now" is asked again when the page wants audio.
  return readChoice(roots) === true ? "grant" : "ask";
}

export type Microphone = {
  /** request_on_first_chat: settles the question early. Resolves once any prompt is closed. */
  requestOnFirstChat(): Promise<void>;
  /** For the permission request handler. */
  request(ask: Omit<MediaQuery, "platform">): Promise<boolean>;
  /** For Chromium's synchronous permission checks. */
  check(ask: Omit<MediaQuery, "platform">): boolean;
};

export function createMicrophone(deps: MicrophoneDeps): Microphone {
  const { roots, systemPreferences, showMessageBox } = deps;
  const { platform } = roots;
  let promptPending = false;

  async function prompt(): Promise<boolean> {
    if (promptPending) return false;
    promptPending = true;
    try {
      const { response } = await showMessageBox({
        type: "question",
        title: "Microphone access",
        message: "Allow Kohaku to use your microphone for voice input?",
        buttons: ["Allow", "Not now"],
        cancelId: 1,
        noLink: true,
      });
      const allowed = response === 0;
      writeChoice(roots, allowed);
      return allowed;
    } catch {
      return false;
    } finally {
      promptPending = false;
    }
  }

  async function askSystem(): Promise<boolean> {
    try {
      return await systemPreferences.askForMediaAccess("microphone");
    } catch {
      return false;
    }
  }

  const decide = (ask: Omit<MediaQuery, "platform">) =>
    decideMediaPermission({ ...ask, platform }, deps);

  return {
    async requestOnFirstChat() {
      if (platform === "darwin") {
        if (systemPreferences.getMediaAccessStatus("microphone") === "not-determined") {
          await askSystem();
        }
      } else if (platform === "linux" && readChoice(roots) === null) {
        await prompt();
      }
    },
    async request(ask) {
      const decision = decide(ask);
      if (decision !== "ask") return decision === "grant";
      return platform === "darwin" ? askSystem() : prompt();
    },
    check: (ask) => decide(ask) === "grant",
  };
}
