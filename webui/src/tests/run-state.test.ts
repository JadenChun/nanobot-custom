import { describe, expect, it } from "vitest";

import { parseRunState } from "@/lib/run-state";

const BASE_RUN_STATE = {
  state: "running",
  turn_id: "turn-1",
  run_id: "run-1",
  source_incarnation: "inc-1",
  started_at: 1_700_000_000,
  can_stop: true,
  can_steer: false,
} as const;

describe("parseRunState", () => {
  it("preserves explicit null and rejects non-object inputs", () => {
    expect(parseRunState(null)).toBeNull();
    expect(parseRunState(undefined)).toBeUndefined();
    expect(parseRunState("running")).toBeUndefined();
    expect(parseRunState([])).toBeUndefined();
    expect(parseRunState({ ...BASE_RUN_STATE, state: "idle" })).toBeUndefined();
    expect(parseRunState({ ...BASE_RUN_STATE, can_stop: "yes" })).toBeUndefined();
  });

  it("preserves a safe working_direction string and direction_sequence", () => {
    const parsed = parseRunState({
      ...BASE_RUN_STATE,
      working_direction: "Checking the RM 22,000.00 ceiling",
      direction_sequence: 4,
    });
    expect(parsed).toEqual({
      ...BASE_RUN_STATE,
      working_direction: "Checking the RM 22,000.00 ceiling",
      direction_sequence: 4,
    });
  });

  it("preserves explicit null working_direction to clear prior direction", () => {
    const parsed = parseRunState({
      ...BASE_RUN_STATE,
      working_direction: null,
      direction_sequence: 5,
    });
    expect(parsed).toEqual({
      ...BASE_RUN_STATE,
      working_direction: null,
      direction_sequence: 5,
    });
    expect(parsed?.working_direction).toBeNull();
  });

  it("treats absent working_direction from older servers as unavailable while keeping controls", () => {
    const parsed = parseRunState({ ...BASE_RUN_STATE, can_steer: true });
    expect(parsed).toEqual({ ...BASE_RUN_STATE, can_steer: true });
    expect(parsed?.working_direction).toBeUndefined();
    expect(parsed?.can_stop).toBe(true);
    expect(parsed?.can_steer).toBe(true);
  });

  it.each([
    ["number", 42],
    ["boolean", true],
    ["object", { text: "bad" }],
    ["array", ["bad"]],
    ["empty string", ""],
    ["whitespace only", "   \t  "],
    ["control characters", "Checking\u0000secret"],
  ])("treats malformed working_direction (%s) as unavailable without rejecting RunState", (_label, badDirection) => {
    const parsed = parseRunState({
      ...BASE_RUN_STATE,
      can_steer: true,
      working_direction: badDirection,
      direction_sequence: "not-a-number",
    });
    expect(parsed).toEqual({
      ...BASE_RUN_STATE,
      can_steer: true,
    });
    expect(parsed?.working_direction).toBeUndefined();
    expect(parsed?.direction_sequence).toBeUndefined();
    expect(parsed?.can_stop).toBe(true);
    expect(parsed?.can_steer).toBe(true);
  });
});
