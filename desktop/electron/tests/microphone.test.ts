import {
  chmodSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { MessageBoxOptions } from "electron";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  createMicrophone,
  decideMediaPermission,
  type MediaQuery,
  type MicrophoneDeps,
} from "../src/main/microphone";

const GATEWAY = "http://127.0.0.1:18881";
const ASK = { origin: GATEWAY, allowedGatewayOrigin: GATEWAY, mediaTypes: ["audio"] };

let home: string;
let appDirectory: string;
let choice: string;

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "mic-"));
  appDirectory = join(home, "config", "kohaku-desktop");
  choice = join(appDirectory, "microphone");
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

type Status = ReturnType<MicrophoneDeps["systemPreferences"]["getMediaAccessStatus"]>;

function harness(platform: string, { status = "not-determined" as Status, response = 0 } = {}) {
  const systemPreferences = {
    getMediaAccessStatus: vi.fn((_type: string): Status => status),
    askForMediaAccess: vi.fn(async (_type: string) => true),
  };
  const showMessageBox = vi.fn(async (_options: MessageBoxOptions) => ({ response }));
  const deps: MicrophoneDeps = {
    // Never the process environment: that would be the user's real choice.
    roots: {
      env: { HOME: home, XDG_CONFIG_HOME: join(home, "config") },
      platform,
      bundleDirectories: [],
    },
    systemPreferences,
    showMessageBox,
  };
  return { deps, systemPreferences, showMessageBox, microphone: createMicrophone(deps) };
}

function remember(value: string): void {
  mkdirSync(appDirectory, { recursive: true, mode: 0o700 });
  writeFileSync(choice, value, { mode: 0o600 });
}

describe("decideMediaPermission", () => {
  const decide = (query: Partial<MediaQuery>, platform = "darwin", status: Status = "granted") =>
    decideMediaPermission(
      { ...ASK, platform, ...query },
      harness(platform, { status }).deps,
    );

  it("grants audio to the exact gateway origin only", () => {
    expect(decide({})).toBe("grant");
    for (const origin of [
      "http://127.0.0.1:18882",
      "http://localhost:18881",
      "https://127.0.0.1:18881",
      `${GATEWAY}/`,
      `${GATEWAY}.example.invalid`,
      "",
    ]) {
      expect(decide({ origin }), origin).toBe("deny");
    }
    expect(decide({ origin: "null", allowedGatewayOrigin: "null" })).toBe("deny");
    expect(decide({ origin: "", allowedGatewayOrigin: "" })).toBe("deny");
  });

  it("denies anything but audio", () => {
    for (const mediaTypes of [[], ["video"], ["audio", "video"], ["unknown"]]) {
      expect(decide({ mediaTypes })).toBe("deny");
    }
  });

  it("follows the macOS authorization status", () => {
    expect(decide({}, "darwin", "granted")).toBe("grant");
    expect(decide({}, "darwin", "not-determined")).toBe("ask");
    for (const status of ["denied", "restricted", "unknown"] as const) {
      expect(decide({}, "darwin", status)).toBe("deny");
    }
  });

  it("follows the remembered choice on Linux", () => {
    expect(decide({}, "linux")).toBe("ask");
    remember("0");
    expect(decide({}, "linux")).toBe("ask");
    remember("1");
    expect(decide({}, "linux")).toBe("grant");
    expect(decide({ origin: "http://127.0.0.1:1" }, "linux")).toBe("deny");
  });

  it("denies other platforms", () => {
    expect(decide({}, "win32")).toBe("deny");
  });
});

describe("microphone on macOS", () => {
  it("asks on first chat only while the status is undetermined", async () => {
    for (const status of ["not-determined", "granted", "denied", "restricted"] as const) {
      const { microphone, systemPreferences, showMessageBox } = harness("darwin", { status });
      await microphone.requestOnFirstChat();
      expect(systemPreferences.askForMediaAccess.mock.calls).toEqual(
        status === "not-determined" ? [["microphone"]] : [],
      );
      expect(showMessageBox).not.toHaveBeenCalled();
    }
  });

  it("answers a request with the system's decision", async () => {
    const undetermined = harness("darwin");
    expect(undetermined.microphone.check(ASK)).toBe(false);
    await expect(undetermined.microphone.request(ASK)).resolves.toBe(true);
    undetermined.systemPreferences.askForMediaAccess.mockResolvedValueOnce(false);
    await expect(undetermined.microphone.request(ASK)).resolves.toBe(false);
    undetermined.systemPreferences.askForMediaAccess.mockRejectedValueOnce(new Error("no"));
    await expect(undetermined.microphone.request(ASK)).resolves.toBe(false);

    const denied = harness("darwin", { status: "denied" });
    await expect(denied.microphone.request(ASK)).resolves.toBe(false);
    expect(denied.systemPreferences.askForMediaAccess).not.toHaveBeenCalled();
  });

  it("never touches the choice file", async () => {
    const { microphone } = harness("darwin");
    await microphone.requestOnFirstChat();
    await microphone.request(ASK);
    expect(readdirSync(home)).toEqual([]);
  });
});

describe("microphone on Linux", () => {
  it("prompts with the Tauri wording and remembers Allow privately", async () => {
    const { microphone, showMessageBox, systemPreferences } = harness("linux");
    await microphone.requestOnFirstChat();
    expect(showMessageBox.mock.calls[0]![0]).toMatchObject({
      title: "Microphone access",
      message: "Allow Kohaku to use your microphone for voice input?",
      buttons: ["Allow", "Not now"],
      cancelId: 1,
    });
    expect(readFileSync(choice, "utf8")).toBe("1");
    expect(statSync(choice).mode & 0o777).toBe(0o600);
    expect(statSync(appDirectory).mode & 0o777).toBe(0o700);
    expect(readdirSync(appDirectory)).toEqual(["microphone"]);
    expect(microphone.check(ASK)).toBe(true);
    await expect(microphone.request(ASK)).resolves.toBe(true);
    expect(showMessageBox).toHaveBeenCalledTimes(1);
    expect(systemPreferences.getMediaAccessStatus).not.toHaveBeenCalled();
  });

  it("remembers Not now, but asks again when the page wants audio", async () => {
    const { microphone, showMessageBox } = harness("linux", { response: 1 });
    await expect(microphone.request(ASK)).resolves.toBe(false);
    expect(readFileSync(choice, "utf8")).toBe("0");
    await microphone.requestOnFirstChat();
    expect(showMessageBox).toHaveBeenCalledTimes(1);
    expect(microphone.check(ASK)).toBe(false);
    await microphone.request(ASK);
    expect(showMessageBox).toHaveBeenCalledTimes(2);
  });

  it("carries a choice over from the Tauri build", async () => {
    remember("1");
    const { microphone, showMessageBox } = harness("linux");
    await microphone.requestOnFirstChat();
    await expect(microphone.request(ASK)).resolves.toBe(true);
    expect(showMessageBox).not.toHaveBeenCalled();
  });

  it("treats anything but 1 or 0 in a regular file as no choice", () => {
    const { microphone } = harness("linux");
    for (const value of ["", "10", "1\n", "yes"]) {
      remember(value);
      expect(microphone.check(ASK), JSON.stringify(value)).toBe(false);
    }
    rmSync(choice);
    const target = join(home, "target");
    writeFileSync(target, "1");
    symlinkSync(target, choice);
    expect(microphone.check(ASK)).toBe(false);
  });

  it("shows one prompt at a time", async () => {
    const { microphone, showMessageBox } = harness("linux");
    let answer: (value: { response: number }) => void;
    showMessageBox.mockImplementationOnce(() => new Promise((resolve) => (answer = resolve)));
    const first = microphone.request(ASK);
    await expect(microphone.request(ASK)).resolves.toBe(false);
    await microphone.requestOnFirstChat();
    expect(showMessageBox).toHaveBeenCalledTimes(1);
    answer!({ response: 0 });
    await expect(first).resolves.toBe(true);
  });

  it("saves nothing when the dialog fails, and can ask again", async () => {
    const { microphone, showMessageBox } = harness("linux");
    showMessageBox.mockRejectedValueOnce(new Error("no window"));
    await expect(microphone.request(ASK)).resolves.toBe(false);
    expect(readdirSync(appDirectory)).toEqual([]);
    await expect(microphone.request(ASK)).resolves.toBe(true);
  });

  it("honors the answer without writing through a symlink or into a shared directory", async () => {
    const { microphone } = harness("linux");
    mkdirSync(appDirectory, { recursive: true, mode: 0o700 });
    const target = join(home, "target");
    writeFileSync(target, "keep");
    symlinkSync(target, `${choice}.tmp`);
    await expect(microphone.request(ASK)).resolves.toBe(true);
    expect(readFileSync(target, "utf8")).toBe("keep");
    expect(readdirSync(appDirectory)).toEqual(["microphone.tmp"]);

    rmSync(`${choice}.tmp`);
    chmodSync(appDirectory, 0o755);
    await expect(microphone.request(ASK)).resolves.toBe(true);
    expect(readdirSync(appDirectory)).toEqual([]);
  });

  it("removes the temporary file when it cannot replace the choice", async () => {
    const { microphone } = harness("linux");
    mkdirSync(choice, { recursive: true, mode: 0o700 });
    await expect(microphone.request(ASK)).resolves.toBe(true);
    expect(readdirSync(appDirectory)).toEqual(["microphone"]);
  });

  it("does not prompt a page that is not the gateway", async () => {
    const { microphone, showMessageBox } = harness("linux");
    await expect(microphone.request({ ...ASK, origin: "http://127.0.0.1:1" })).resolves.toBe(
      false,
    );
    expect(showMessageBox).not.toHaveBeenCalled();
  });
});
