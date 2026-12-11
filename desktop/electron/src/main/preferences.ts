// The saved backend selection. The earlier Rust shell wrote the same file: paths, JSON field
// names and permission checks stay as they were, so a saved selection carries over.
// Failures are thrown as plain string codes.

import {
  chmodSync,
  closeSync,
  constants,
  existsSync,
  fstatSync,
  fsyncSync,
  lstatSync,
  mkdirSync,
  openSync,
  readSync,
  realpathSync,
  renameSync,
  statSync,
  type Stats,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname } from "node:path";
import type { SetupDefaults } from "./controller-api";

export type { SetupDefaults };

export const MAX_PREFERENCES_BYTES = 16 * 1024;
const MAX_PATH_BYTES = 4096;

export type Preferences = {
  config_path: string;
  interpreter_path: string;
  workspace: string | null;
};

/** Everything this module takes from the host process. */
export type Roots = {
  env: Readonly<Record<string, string | undefined>>;
  platform: string;
  /** Directories searched for a bundled `venv` or `env`, in order. */
  bundleDirectories: readonly string[];
};

export function defaultRoots(): Roots {
  const { resourcesPath } = process as { resourcesPath?: string };
  const releaseDirectory = dirname(dirname(process.execPath));
  return {
    env: process.env,
    platform: process.platform,
    bundleDirectories: resourcesPath ? [releaseDirectory, resourcesPath] : [releaseDirectory],
  };
}

// Unlike path.join, this keeps `..` and an empty base relative, as PathBuf::join does.
function join(base: string, ...parts: string[]): string {
  return parts.reduce(
    (path, part) => (path === "" || path.endsWith("/") ? path + part : `${path}/${part}`),
    base,
  );
}

function isAbsolute(path: string): boolean {
  return path.startsWith("/");
}

// Rust compares paths by component, so repeated, trailing and `.` separators are ignored.
function samePath(left: string, right: string): boolean {
  const key = (path: string) =>
    `${isAbsolute(path)}:${path.split("/").filter((part) => part !== "" && part !== ".").join("/")}`;
  return key(left) === key(right);
}

function errorCode(error: unknown): string | undefined {
  return (error as NodeJS.ErrnoException).code;
}

function attempt<T>(operation: () => T, code = "preferences_unavailable"): T {
  try {
    return operation();
  } catch {
    throw code;
  }
}

function isSelector(path: unknown): boolean {
  return (
    typeof path === "string" &&
    // A Rust String cannot hold a lone surrogate.
    !/\p{Surrogate}/u.test(path) &&
    Buffer.byteLength(path) <= MAX_PATH_BYTES &&
    isAbsolute(path)
  );
}

export function validate(value: Preferences): void {
  if (
    !isSelector(value.config_path) ||
    !isSelector(value.interpreter_path) ||
    (value.workspace != null && !isSelector(value.workspace))
  ) {
    throw "selection_invalid";
  }
}

function homeDirectory({ env }: Roots): string | null {
  const home = env.HOME;
  return home !== undefined && isAbsolute(home) ? home : null;
}

function configUnder(home: string): string {
  return join(home, ".kohaku", "config.json");
}

function isExecutableFile(path: string): boolean {
  try {
    const metadata = statSync(path);
    return metadata.isFile() && (metadata.mode & 0o111) !== 0;
  } catch {
    return false;
  }
}

function resolveReleasePython(
  root: string,
  selector: string,
  relativePython: string,
): string | null {
  let release: string;
  try {
    release = realpathSync.native(join(root, selector));
  } catch {
    return null;
  }
  // Resolve the release, not its interpreter symlink: Python needs the
  // venv's bin path to find its pyvenv.cfg.
  const python = join(release, relativePython);
  return isExecutableFile(python) ? python : null;
}

function installedInterpreter(home: string): string | null {
  const managed = join(home, ".local/share/kohaku");
  const releaseRoot = join(home, ".local/share/kohaku-release");
  const direct = join(releaseRoot, "venv/bin/python");
  return (
    resolveReleasePython(managed, "desktop-current", "env/bin/python") ??
    resolveReleasePython(managed, "current", "env/bin/python") ??
    resolveReleasePython(releaseRoot, "desktop-current", "venv/bin/python") ??
    resolveReleasePython(releaseRoot, "current", "venv/bin/python") ??
    (isExecutableFile(direct) ? direct : null)
  );
}

export function bundledInterpreterNearExe(
  baseDirectories: readonly string[] = defaultRoots().bundleDirectories,
): string | null {
  for (const base of baseDirectories) {
    for (const relative of ["venv/bin/python", "env/bin/python"]) {
      const candidate = join(base, relative);
      if (isExecutableFile(candidate)) return candidate;
    }
  }
  return null;
}

export function setupDefaults(roots: Roots = defaultRoots()): SetupDefaults | null {
  const home = homeDirectory(roots);
  if (home === null) return null;
  return {
    config_path: configUnder(home),
    interpreter_path:
      installedInterpreter(home) ?? bundledInterpreterNearExe(roots.bundleDirectories),
  };
}

export function missingDefaultConfig(path: string, roots: Roots = defaultRoots()): boolean {
  const home = homeDirectory(roots);
  if (home === null || !samePath(configUnder(home), path)) return false;
  try {
    lstatSync(path);
    return false;
  } catch (error) {
    return errorCode(error) === "ENOENT";
  }
}

function isOwned(metadata: Stats): boolean {
  return metadata.uid === process.geteuid?.();
}

function ensureBaseDirectory(path: string): void {
  if (!existsSync(path)) attempt(() => mkdirSync(path, { recursive: true }));
  const metadata = attempt(() => lstatSync(path));
  if (!metadata.isDirectory() || !isOwned(metadata)) throw "preferences_unavailable";
}

function ensurePrivateDirectory(path: string): void {
  let created = false;
  try {
    mkdirSync(path);
    created = true;
  } catch (error) {
    if (errorCode(error) !== "EEXIST") throw "preferences_unavailable";
  }
  if (created) attempt(() => chmodSync(path, 0o700));
  const metadata = attempt(() => lstatSync(path));
  if (!metadata.isDirectory() || !isOwned(metadata) || (metadata.mode & 0o077) !== 0) {
    throw "preferences_unavailable";
  }
}

function validatePrivateFile(metadata: Stats): void {
  if (!metadata.isFile() || !isOwned(metadata) || (metadata.mode & 0o077) !== 0) {
    throw "preferences_unavailable";
  }
}

function configBase({ env, platform }: Roots): string {
  if (env.XDG_CONFIG_HOME !== undefined) return env.XDG_CONFIG_HOME;
  if (env.HOME === undefined) throw "preferences_unavailable";
  if (platform === "linux") return join(env.HOME, ".config");
  if (platform === "darwin") return join(env.HOME, "Library", "Application Support");
  throw "preferences_unavailable";
}

/** Returns the preference file path, creating its private directory if needed. */
export function preferencePath(roots: Roots = defaultRoots()): string {
  const base = configBase(roots);
  if (!isAbsolute(base)) throw "preferences_unavailable";
  ensureBaseDirectory(base);
  const appDirectory = join(base, "kohaku-desktop");
  ensurePrivateDirectory(appDirectory);
  return join(appDirectory, "preferences.json");
}

function readCapped(fd: number): Buffer {
  const buffer = Buffer.alloc(MAX_PREFERENCES_BYTES + 1);
  let length = 0;
  while (length < buffer.length) {
    const count = attempt(() => readSync(fd, buffer, length, buffer.length - length, null));
    if (count === 0) break;
    length += count;
  }
  return buffer.subarray(0, length);
}

// Accepts what serde accepts for `Preferences` with `deny_unknown_fields`, objects only.
function parsePreferences(data: Buffer): Preferences {
  // `ignoreBOM` leaves a byte order mark in the text so that JSON.parse rejects it.
  const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  const text = attempt(() => decoder.decode(data), "preferences_invalid");
  const parsed: unknown = attempt(() => JSON.parse(text), "preferences_invalid");
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw "preferences_invalid";
  }
  const { config_path, interpreter_path, workspace = null, ...unknown } = parsed as Record<
    string,
    unknown
  >;
  // JSON.parse keeps the last duplicate key; serde rejects duplicates.
  const writtenKeys = text.match(/"(?:\\.|[^"\\])*"(\s*:)?/g)?.filter((t) => t.endsWith(":"));
  const isString = (value: unknown): value is string =>
    typeof value === "string" && !/\p{Surrogate}/u.test(value);
  if (
    Object.keys(unknown).length > 0 ||
    writtenKeys?.length !== Object.keys(parsed).length ||
    !isString(config_path) ||
    !isString(interpreter_path) ||
    !(workspace === null || isString(workspace))
  ) {
    throw "preferences_invalid";
  }
  return { config_path, interpreter_path, workspace };
}

/** Returns null when no preference file exists. */
export function load(roots: Roots = defaultRoots()): Preferences | null {
  const path = preferencePath(roots);
  let fd: number;
  try {
    // libuv adds O_CLOEXEC itself.
    fd = openSync(path, constants.O_RDONLY | constants.O_NOFOLLOW);
  } catch (error) {
    if (errorCode(error) === "ENOENT") return null;
    throw "preferences_unavailable";
  }
  let data: Buffer;
  try {
    const metadata = attempt(() => fstatSync(fd));
    validatePrivateFile(metadata);
    if (metadata.size > MAX_PREFERENCES_BYTES) throw "preferences_invalid";
    data = readCapped(fd);
  } finally {
    closeSync(fd);
  }
  if (data.length > MAX_PREFERENCES_BYTES) throw "preferences_invalid";
  const value = parsePreferences(data);
  validate(value);
  return value;
}

export function store(value: Preferences, roots: Roots = defaultRoots()): void {
  validate(value);
  const path = preferencePath(roots);
  const temp = path.replace(/\.json$/, `.tmp-${process.pid}`);
  // Field order and `null` match serde_json's output.
  const bytes = Buffer.from(
    JSON.stringify({
      config_path: value.config_path,
      interpreter_path: value.interpreter_path,
      workspace: value.workspace ?? null,
    }),
  );
  if (bytes.length > MAX_PREFERENCES_BYTES) throw "preferences_invalid";
  const fd = attempt(() =>
    openSync(
      temp,
      constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | constants.O_NOFOLLOW,
      0o600,
    ),
  );
  try {
    validatePrivateFile(attempt(() => fstatSync(fd)));
    attempt(() => writeFileSync(fd, bytes));
    attempt(() => fsyncSync(fd));
  } finally {
    closeSync(fd);
  }
  attempt(() => renameSync(temp, path));
  const parent = attempt(() => openSync(dirname(path), constants.O_RDONLY));
  try {
    attempt(() => fsyncSync(parent));
  } finally {
    closeSync(parent);
  }
}

export function remove(roots: Roots = defaultRoots()): void {
  const path = preferencePath(roots);
  try {
    unlinkSync(path);
  } catch (error) {
    if (errorCode(error) !== "ENOENT") throw "preferences_unavailable";
  }
}
