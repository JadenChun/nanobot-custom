import { describe, expect, it } from "vitest";
import { testOverrides } from "../src/main/test-overrides";

const env = { KOHAKU_DESKTOP_TEST_USER_DATA: "/tmp/data" };

describe("test overrides", () => {
  it("apply to unpackaged runs", () => {
    expect(testOverrides(false, env)).toEqual({ userData: "/tmp/data" });
  });

  it("are ignored by a packaged build", () => {
    expect(testOverrides(true, env)).toEqual({});
  });

  it("need absolute paths", () => {
    for (const value of [undefined, "", "relative"]) {
      expect(testOverrides(false, { KOHAKU_DESKTOP_TEST_USER_DATA: value })).toEqual({
        userData: undefined,
      });
    }
  });
});
