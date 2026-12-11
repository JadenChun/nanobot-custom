// The module-level wiring of src/main/index.ts, run as a packaged build with Electron mocked.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  app: {
    isPackaged: true,
    getAppPath: () => "/opt/app/resources/app.asar",
    getPath: (name: string) => `/home/a/${name}`,
    getVersion: () => "0.4.0",
    setPath: vi.fn(),
    exit: vi.fn(),
    on: vi.fn(),
  },
  acquire: vi.fn(),
}));

vi.mock("electron", () => ({
  app: mocks.app,
  protocol: { registerSchemesAsPrivileged: vi.fn() },
}));
vi.mock("../src/main/single-instance", () => ({
  acquire: mocks.acquire,
  createPendingFocus: () => ({ focus: vi.fn(), attach: vi.fn() }),
}));
const pinned = [["userData", "/home/a/appData/Kohaku"]];
const argv = process.argv;
const resourcesPath = Object.getOwnPropertyDescriptor(process, "resourcesPath");
const warningListeners = process.listeners("warning");

beforeEach(() => {
  vi.resetModules();
  vi.clearAllMocks();
  Object.defineProperty(process, "resourcesPath", {
    value: "/opt/app/resources",
    configurable: true,
  });
  // A packaged build must ignore the smoke test's override.
  vi.stubEnv("KOHAKU_DESKTOP_TEST_USER_DATA", "/tmp/override");
  vi.spyOn(console, "log").mockImplementation(() => {});
});

afterEach(() => {
  process.argv = argv;
  if (resourcesPath) Object.defineProperty(process, "resourcesPath", resourcesPath);
  else Reflect.deleteProperty(process, "resourcesPath");
  // `start` replaces the warning listeners.
  process.removeAllListeners("warning");
  for (const listener of warningListeners) process.on("warning", listener);
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("a packaged launch", () => {
  it("pins user data before it takes the single-instance lock", async () => {
    process.argv = ["/opt/app/kohaku"];
    let pinnedAtLock: unknown[] = [];
    mocks.acquire.mockImplementation(() => {
      pinnedAtLock = [...mocks.app.setPath.mock.calls];
      return { kind: "secondary" };
    });
    await import("../src/main/index");
    await vi.waitFor(() => expect(mocks.app.exit).toHaveBeenCalledWith(0));
    expect(mocks.acquire).toHaveBeenCalledOnce();
    expect(pinnedAtLock).toEqual(pinned);
  });

  it("answers --version without taking the lock", async () => {
    process.argv = ["/opt/app/kohaku", "--version"];
    await import("../src/main/index");
    expect(console.log).toHaveBeenCalledWith("kohaku-desktop 0.4.0");
    expect(mocks.app.exit).toHaveBeenCalledWith(0);
    expect(mocks.app.setPath.mock.calls).toEqual(pinned);
    expect(mocks.acquire).not.toHaveBeenCalled();
  });
});
