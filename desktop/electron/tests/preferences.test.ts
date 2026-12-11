import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  bundledInterpreterNearExe,
  load,
  MAX_PREFERENCES_BYTES,
  missingDefaultConfig,
  type Preferences,
  preferencePath,
  remove,
  type Roots,
  setupDefaults,
  store,
  validate,
} from "../src/main/preferences";

const selection: Preferences = {
  config_path: "/tmp/selected/config.json",
  interpreter_path: "/tmp/venv/bin/python",
  workspace: null,
};

let sandbox: string;
let home: string;
// Stands in for the real home: anything that ignored the injected roots would write here.
let ambientHome: string;

beforeEach(() => {
  sandbox = realpathSync(mkdtempSync(join(tmpdir(), "kohaku-preferences-")));
  home = join(sandbox, "home");
  ambientHome = join(sandbox, "ambient");
  mkdirSync(home);
  mkdirSync(ambientHome);
  vi.stubEnv("HOME", ambientHome);
  vi.stubEnv("XDG_CONFIG_HOME", undefined);
  vi.stubEnv("XDG_DATA_HOME", undefined);
});

afterEach(() => {
  vi.unstubAllEnvs();
  try {
    expect(readdirSync(ambientHome)).toEqual([]);
  } finally {
    rmSync(sandbox, { recursive: true, force: true });
  }
});

function roots(overrides: Partial<Roots> = {}): Roots {
  return { env: { HOME: home }, platform: "linux", bundleDirectories: [], ...overrides };
}

function thrown(operation: () => unknown): unknown {
  try {
    operation();
  } catch (error) {
    return error;
  }
  throw new Error("expected the operation to throw");
}

function executable(path: string): string {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, "");
  chmodSync(path, 0o700);
  return path;
}

function writePreferences(contents: string | Buffer, mode = 0o600): string {
  const path = preferencePath(roots());
  writeFileSync(path, contents);
  chmodSync(path, mode);
  return path;
}

describe("ported Rust tests", () => {
  it("suggests the standard config and prefers the desktop install", () => {
    const defaults = setupDefaults(roots());
    expect(defaults?.config_path).toBe(join(home, ".kohaku/config.json"));
    expect(existsSync(join(home, ".kohaku"))).toBe(false);
    expect(defaults?.interpreter_path).toBeNull();
    for (const selector of ["current", "desktop-current"]) {
      const python = executable(
        join(home, ".local/share/kohaku", selector, "env/bin/python"),
      );
      expect(setupDefaults(roots())?.interpreter_path).toBe(python);
    }
  });

  it("requires absolute selectors and preserves a null workspace", () => {
    const valid = { ...selection };
    expect(() => validate(valid)).not.toThrow();
    expect(valid.workspace).toBeNull();
    expect(thrown(() => validate({ ...valid, config_path: "relative.json" }))).toBe(
      "selection_invalid",
    );
  });
});

describe("validate", () => {
  it("limits every selector to 4096 UTF-8 bytes", () => {
    const longest = `/${"a".repeat(4095)}`;
    expect(() => validate({ ...selection, workspace: longest })).not.toThrow();
    for (const field of ["config_path", "interpreter_path", "workspace"] as const) {
      for (const bad of [`${longest}a`, `/${"é".repeat(2048)}`, "", "relative", "/\ud800"]) {
        expect(thrown(() => validate({ ...selection, [field]: bad }))).toBe("selection_invalid");
      }
    }
  });
});

describe("setup defaults", () => {
  it("resolves the release symlink but keeps the interpreter symlink", () => {
    const release = join(home, ".local/share/kohaku-release/releases/1");
    const target = executable(join(sandbox, "base-python"));
    mkdirSync(join(release, "venv/bin"), { recursive: true });
    symlinkSync(target, join(release, "venv/bin/python"));
    symlinkSync("releases/1", join(home, ".local/share/kohaku-release/current"));
    expect(setupDefaults(roots())?.interpreter_path).toBe(join(release, "venv/bin/python"));
  });

  it("falls back to the direct release venv, then to a bundled one", () => {
    const resources = join(sandbox, "app/Resources");
    const bundled = executable(join(resources, "env/bin/python"));
    const options = roots({ bundleDirectories: [join(sandbox, "app"), resources] });
    expect(setupDefaults(options)?.interpreter_path).toBe(bundled);
    const direct = executable(join(home, ".local/share/kohaku-release/venv/bin/python"));
    expect(setupDefaults(options)?.interpreter_path).toBe(direct);
  });

  it("searches bundle directories in order and skips files that are not executable", () => {
    const first = join(sandbox, "first");
    const second = join(sandbox, "second");
    const venv = executable(join(first, "venv/bin/python"));
    const env = executable(join(first, "env/bin/python"));
    const later = executable(join(second, "venv/bin/python"));
    expect(bundledInterpreterNearExe([first, second])).toBe(venv);
    chmodSync(venv, 0o600);
    expect(bundledInterpreterNearExe([first, second])).toBe(env);
    chmodSync(env, 0o600);
    expect(bundledInterpreterNearExe([first, second])).toBe(later);
  });

  it("needs an absolute HOME", () => {
    for (const env of [{}, { HOME: "" }, { HOME: "relative" }]) {
      expect(setupDefaults(roots({ env }))).toBeNull();
    }
  });

  it("reports only a missing default config", () => {
    const config = join(home, ".kohaku/config.json");
    expect(missingDefaultConfig(config, roots())).toBe(true);
    expect(missingDefaultConfig(`${home}//.kohaku/./config.json`, roots())).toBe(true);
    expect(missingDefaultConfig(join(home, "other.json"), roots())).toBe(false);
    mkdirSync(dirname(config));
    symlinkSync(join(sandbox, "absent"), config);
    expect(missingDefaultConfig(config, roots())).toBe(false);
  });
});

describe("paths", () => {
  it("uses the platform config directory", () => {
    expect(preferencePath(roots())).toBe(
      join(home, ".config/kohaku-desktop/preferences.json"),
    );
    expect(preferencePath(roots({ platform: "darwin" }))).toBe(
      join(home, "Library/Application Support/kohaku-desktop/preferences.json"),
    );
  });

  it("prefers XDG_CONFIG_HOME on both platforms and creates private directories", () => {
    const base = join(sandbox, "xdg/config");
    for (const platform of ["linux", "darwin"]) {
      const options = roots({ platform, env: { HOME: home, XDG_CONFIG_HOME: base } });
      expect(preferencePath(options)).toBe(join(base, "kohaku-desktop/preferences.json"));
    }
    expect(statSync(join(base, "kohaku-desktop")).mode & 0o777).toBe(0o700);
  });

  it("rejects unusable bases", () => {
    const link = join(sandbox, "link");
    symlinkSync(home, link);
    for (const env of [
      {},
      { HOME: "" },
      { HOME: "relative" },
      { HOME: home, XDG_CONFIG_HOME: "" },
      { HOME: home, XDG_CONFIG_HOME: "relative" },
      { HOME: home, XDG_CONFIG_HOME: link },
    ]) {
      expect(thrown(() => preferencePath(roots({ env })))).toBe("preferences_unavailable");
    }
  });

  it("rejects an application directory that others can access", () => {
    const directory = dirname(preferencePath(roots()));
    chmodSync(directory, 0o750);
    expect(thrown(() => load(roots()))).toBe("preferences_unavailable");
    expect(thrown(() => store(selection, roots()))).toBe("preferences_unavailable");
    expect(thrown(() => remove(roots()))).toBe("preferences_unavailable");
  });
});

describe("load, store and remove", () => {
  it("returns null when the file is missing", () => {
    expect(load(roots())).toBeNull();
  });

  it("round-trips in serde's format with a private file", () => {
    for (const workspace of [null, '/tmp/work "space"\n é']) {
      store({ ...selection, workspace }, roots());
      expect(load(roots())).toEqual({ ...selection, workspace });
    }
    store(selection, roots());
    const path = preferencePath(roots());
    expect(readFileSync(path, "utf8")).toBe(
      '{"config_path":"/tmp/selected/config.json",' +
        '"interpreter_path":"/tmp/venv/bin/python","workspace":null}',
    );
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(readdirSync(dirname(path))).toEqual(["preferences.json"]);
  });

  it("accepts a file without a workspace", () => {
    writePreferences('{"config_path":"/a","interpreter_path":"/b"}\n');
    expect(load(roots())).toEqual({
      config_path: "/a",
      interpreter_path: "/b",
      workspace: null,
    });
  });

  it("rejects an invalid selection without writing", () => {
    expect(thrown(() => store({ ...selection, config_path: "x" }, roots()))).toBe(
      "selection_invalid",
    );
    expect(load(roots())).toBeNull();
    writePreferences('{"config_path":"x","interpreter_path":"/b"}');
    expect(thrown(() => load(roots()))).toBe("selection_invalid");
  });

  it("rejects what serde would reject", () => {
    const base = '"config_path":"/a","interpreter_path":"/b"';
    for (const contents of [
      "",
      "{",
      "null",
      "[]",
      "{}",
      '{"config_path":"/a"}',
      `{${base},"extra":1}`,
      `{${base},"__proto__":{}}`,
      `{${base},"config_path":"/c"}`,
      `{${base},"workspace":1}`,
      `{${base},"workspace":"/\\ud800"}`,
      `\ufeff{${base}}`,
      Buffer.concat([Buffer.from(`{${base},"workspace":"/`), Buffer.from([0xff, 0x22, 0x7d])]),
    ]) {
      writePreferences(contents);
      expect(thrown(() => load(roots())), String(contents)).toBe("preferences_invalid");
    }
  });

  it("caps the file at 16 KiB", () => {
    const body = JSON.stringify(selection);
    writePreferences(body.padEnd(MAX_PREFERENCES_BYTES, " "));
    expect(load(roots())).toEqual(selection);
    writePreferences(body.padEnd(MAX_PREFERENCES_BYTES + 1, " "));
    expect(thrown(() => load(roots()))).toBe("preferences_invalid");

    // Control characters expand to six bytes each when escaped.
    const huge = `/${"\u0001".repeat(4000)}`;
    expect(thrown(() => store({ ...selection, workspace: huge }, roots()))).toBe(
      "preferences_invalid",
    );
  });

  it("rejects a file that others can access", () => {
    for (const mode of [0o640, 0o604, 0o666]) {
      writePreferences(JSON.stringify(selection), mode);
      expect(thrown(() => load(roots()))).toBe("preferences_unavailable");
    }
  });

  it("does not follow a symlinked preference file", () => {
    const target = join(sandbox, "elsewhere.json");
    writeFileSync(target, JSON.stringify(selection), { mode: 0o600 });
    symlinkSync(target, preferencePath(roots()));
    expect(thrown(() => load(roots()))).toBe("preferences_unavailable");
  });

  it("does not overwrite an existing temporary file", () => {
    const path = preferencePath(roots());
    const temp = join(dirname(path), `preferences.tmp-${process.pid}`);
    writeFileSync(temp, "other", { mode: 0o600 });
    expect(thrown(() => store(selection, roots()))).toBe("preferences_unavailable");
    expect(readFileSync(temp, "utf8")).toBe("other");
    expect(existsSync(path)).toBe(false);
  });

  it("removes the file and tolerates a missing one", () => {
    store(selection, roots());
    remove(roots());
    expect(load(roots())).toBeNull();
    expect(() => remove(roots())).not.toThrow();
  });
});
