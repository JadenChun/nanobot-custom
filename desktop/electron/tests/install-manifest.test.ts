import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { runCliCommand } from "../src/main/cli";
import {
  isInstallManifestValid,
  runtimeFiles,
  USER_DATA_NAME,
  userDataDirectory,
} from "../src/main/install-manifest";

const valid = {
  protocol_version: 1,
  backend_versions: ["0.3.0"],
  required_capabilities: ["managed-gateway-v1"],
};
const check = (change: Record<string, unknown>) =>
  isInstallManifestValid(JSON.stringify({ ...valid, ...change }));
const manifestPath = resolve(__dirname, "../../backend-compat.json");

describe("install manifest", () => {
  it("accepts a valid manifest, including the shipped one", () => {
    expect(check({})).toBe(true);
    expect(isInstallManifestValid(readFileSync(manifestPath, "utf8"))).toBe(true);
  });

  it("rejects a wrong or missing protocol", () => {
    expect(check({ protocol_version: 2 })).toBe(false);
    expect(check({ protocol_version: "1" })).toBe(false);
    expect(check({ protocol_version: undefined })).toBe(false);
  });

  it("rejects a missing capability", () => {
    expect(check({ required_capabilities: [] })).toBe(false);
    expect(check({ required_capabilities: undefined })).toBe(false);
    expect(check({ required_capabilities: "managed-gateway-v1" })).toBe(false);
  });

  it("rejects a missing backend version", () => {
    expect(check({ backend_versions: ["0.2.0"] })).toBe(false);
    expect(check({ backend_versions: undefined })).toBe(false);
    expect(check({ backend_versions: "0.3.0" })).toBe(false);
  });

  it("rejects malformed documents", () => {
    for (const source of ["", "{", "null", "[]", "1"]) {
      expect(isInstallManifestValid(source)).toBe(false);
    }
  });
});

describe("command line", () => {
  const options = { version: "1.2.3", manifestPath };

  it("prints the version", () => {
    expect(runCliCommand(["--version"], options)).toEqual({
      exitCode: 0,
      stdout: "kohaku-desktop 1.2.3",
    });
  });

  it("checks the install manifest", () => {
    expect(runCliCommand(["--check-install"], options)?.exitCode).toBe(0);
    expect(
      runCliCommand(["--check-install"], { ...options, manifestPath: "/nonexistent" })?.exitCode,
    ).toBe(1);
  });

  it("starts the app otherwise", () => {
    expect(runCliCommand([], options)).toBeNull();
    expect(runCliCommand(["--other", "--version"], options)).toBeNull();
  });
});

describe("install layout", () => {
  it("pins user data apart from the shared preference directory", () => {
    expect(userDataDirectory("/home/a/.config")).toBe("/home/a/.config/Kohaku");
    expect(["kohaku-desktop", "org.kohaku.desktop"]).not.toContain(USER_DATA_NAME);
  });

  it("names the package, executables and bundle id", () => {
    const read = (path: string) => readFileSync(resolve(__dirname, "..", path), "utf8");
    const { name, desktopName } = JSON.parse(read("package.json")) as Record<string, unknown>;
    expect(name).toBe("kohaku-desktop");
    expect(desktopName).toBe("kohaku-desktop.desktop");
    const builder = read("electron-builder.yml");
    // Computer Use knows the app by this id.
    expect(builder).toMatch(/^appId: org\.kohaku\.desktop$/m);
    expect(builder).toMatch(/^productName: Kohaku$/m);
    expect(builder).toMatch(/^  executableName: kohaku-desktop$/m);
    expect(read("build/after-pack.cjs")).toContain('const EXECUTABLE = "kohaku-desktop";');
  });

  it("reads a packaged build's files from app.asar, and the tray icon beside it", () => {
    const appRoot = "/opt/app/resources/app.asar";
    expect(runtimeFiles({ isPackaged: true, appRoot, resourcesPath: "/opt/app/resources" })).toEqual(
      {
        manifestPath: `${appRoot}/dist/backend-compat.json`,
        setupRoot: `${appRoot}/ui`,
        iconPath: "/opt/app/resources/icon.png",
      },
    );
  });

  it("reads the sibling directories in development", () => {
    const appRoot = "/repo/desktop/electron";
    expect(runtimeFiles({ isPackaged: false, appRoot, resourcesPath: "/unused" })).toEqual({
      manifestPath: "/repo/desktop/backend-compat.json",
      setupRoot: "/repo/desktop/ui/dist",
      iconPath: "/repo/desktop/electron/build/icon.png",
    });
  });
});
