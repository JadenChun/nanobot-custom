import { mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  type Area,
  placeWindow,
  readWindowState,
  saveWindowState,
  type StatefulWindow,
  writeWindowState,
} from "../src/main/window-state";

const primary: Area = { x: 0, y: 25, width: 1440, height: 875 };
const secondary: Area = { x: 1440, y: 0, width: 2560, height: 1440 };
const displays = [primary, secondary];

let directory: string;
let path: string;

beforeEach(() => {
  directory = mkdtempSync(join(tmpdir(), "kohaku-window-state-"));
  path = join(directory, "nested", "window-state.json");
});

afterEach(() => rmSync(directory, { recursive: true, force: true }));

const fakeWindow = (maximized = false, destroyed = false): StatefulWindow => ({
  isDestroyed: () => destroyed,
  isMaximized: () => maximized,
  getNormalBounds: () => ({ x: 40, y: 60, width: 900, height: 700 }),
});

describe("window state file", () => {
  it("round-trips size, position and maximized on macOS", () => {
    saveWindowState(path, fakeWindow(true), "darwin");
    expect(readWindowState(path)).toEqual({
      x: 40,
      y: 60,
      width: 900,
      height: 700,
      maximized: true,
    });
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(readdirSync(join(directory, "nested"))).toEqual(["window-state.json"]);
  });

  it("does not save a position on Linux", () => {
    saveWindowState(path, fakeWindow(), "linux");
    expect(JSON.parse(readFileSync(path, "utf8"))).toEqual({
      width: 900,
      height: 700,
      maximized: false,
    });
  });

  it("saves nothing for a destroyed window", () => {
    saveWindowState(path, fakeWindow(false, true), "darwin");
    expect(readWindowState(path)).toBeNull();
  });

  it("ignores a missing or damaged file", () => {
    expect(readWindowState(path)).toBeNull();
    const file = join(directory, "state.json");
    for (const text of ["", "{", "null", "[]", '{"width":0,"height":700}', '{"width":"900"}']) {
      writeFileSync(file, text);
      expect(readWindowState(file), text).toBeNull();
    }
    writeFileSync(file, '{"width":900,"height":700,"x":1}');
    expect(readWindowState(file)).toEqual({ width: 900, height: 700, maximized: false });
  });

  it("ignores a failed write", () => {
    const file = join(directory, "file");
    writeFileSync(file, "");
    expect(() =>
      writeWindowState(join(file, "state.json"), { width: 1, height: 1, maximized: false }),
    ).not.toThrow();
  });
});

describe("window placement", () => {
  const saved = { width: 900, height: 700, x: 100, y: 100, maximized: false };

  it("uses the default size, centered, with nothing saved", () => {
    expect(placeWindow(null, displays, secondary, "linux")).toEqual({
      width: 1120,
      height: 780,
      maximized: false,
    });
  });

  it("leaves room below a new window on macOS, down to the minimum", () => {
    expect(placeWindow(null, displays, primary, "darwin").height).toBe(755);
    const small = { x: 0, y: 0, width: 800, height: 600 };
    expect(placeWindow(null, [small], small, "darwin")).toEqual({
      width: 800,
      height: 620,
      maximized: false,
    });
  });

  it("restores a visible window where it was", () => {
    expect(placeWindow(saved, displays, primary, "darwin")).toEqual(saved);
    const onSecondary = { ...saved, x: 2000, y: 300, maximized: true };
    expect(placeWindow(onSecondary, displays, primary, "darwin")).toEqual(onSecondary);
  });

  it("pulls a partly visible window onto the display that shows most of it", () => {
    expect(placeWindow({ ...saved, x: -300, y: 600 }, displays, primary, "darwin")).toEqual({
      ...saved,
      x: 0,
      y: 200,
    });
    expect(placeWindow({ ...saved, x: 1300 }, displays, primary, "darwin").x).toBe(1440);
  });

  it("centers a window that is entirely off-screen", () => {
    const placement = placeWindow({ ...saved, x: 9000 }, displays, primary, "darwin");
    expect(placement).toEqual({ width: 900, height: 700, maximized: false });
  });

  it("clamps the size to the display and the minimum", () => {
    const huge = { ...saved, width: 5000, height: 5000 };
    expect(placeWindow(huge, [primary], primary, "darwin")).toEqual({
      x: 0,
      y: 25,
      width: 1440,
      height: 875,
      maximized: false,
    });
    const tiny = placeWindow({ ...saved, width: 10, height: 10 }, displays, primary, "darwin");
    expect(tiny).toMatchObject({ width: 520, height: 620 });
  });

  it("restores size but never position on Linux", () => {
    expect(placeWindow({ ...saved, width: 2000 }, displays, primary, "linux")).toEqual({
      width: 2000,
      height: 700,
      maximized: false,
    });
  });
});
