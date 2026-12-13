import type { RunLifecycleState, RunState } from "@/lib/types";

const RUN_STATES: ReadonlySet<RunLifecycleState> = new Set([
  "running",
  "waiting_approval",
  "stopping",
]);

// eslint-disable-next-line no-control-regex
const CONTROL_CHAR_RE = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function nullableString(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function parseWorkingDirectionField(value: unknown): string | null | undefined {
  if (value === null) return null;
  if (typeof value !== "string") return undefined;
  if (CONTROL_CHAR_RE.test(value)) return undefined;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function parseDirectionSequenceField(value: unknown): number | undefined {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
    return undefined;
  }
  return value;
}

export function sameRunStateIdentity(
  a: RunState | null | undefined,
  b: RunState | null | undefined,
): boolean {
  if (!a || !b) return false;
  return (
    a.source_incarnation === b.source_incarnation
    && a.turn_id === b.turn_id
    && a.run_id === b.run_id
  );
}

/** Merge an incoming RunState snapshot without regressing direction_sequence on the same run. */
export function mergeRunStateSnapshot(
  current: RunState | null | undefined,
  candidate: RunState | null | undefined,
): RunState | null | undefined {
  if (candidate === undefined) return current;
  if (candidate === null) return null;
  if (
    current
    && sameRunStateIdentity(current, candidate)
    && current.direction_sequence !== undefined
    && candidate.direction_sequence !== undefined
    && candidate.direction_sequence < current.direction_sequence
  ) {
    return {
      ...candidate,
      ...(current.working_direction !== undefined
        ? { working_direction: current.working_direction }
        : {}),
      direction_sequence: current.direction_sequence,
    };
  }
  return candidate;
}

/** Validate a live or hydrated run state at the WebUI boundary. */
export function parseRunState(value: unknown): RunState | null | undefined {
  if (value === null) return null;
  if (!isRecord(value)) return undefined;
  const state = value.state;
  const startedAt = value.started_at;
  if (
    typeof state !== "string"
    || !RUN_STATES.has(state as RunLifecycleState)
    || !nullableString(value.turn_id)
    || !nullableString(value.run_id)
    || !nullableString(value.source_incarnation)
    || !(startedAt === null || (typeof startedAt === "number" && Number.isFinite(startedAt)))
    || typeof value.can_stop !== "boolean"
    || typeof value.can_steer !== "boolean"
  ) return undefined;

  const parsed: RunState = {
    state: state as RunLifecycleState,
    turn_id: value.turn_id,
    run_id: value.run_id,
    source_incarnation: value.source_incarnation,
    started_at: startedAt,
    can_stop: value.can_stop,
    can_steer: value.can_steer,
  };

  if ("working_direction" in value) {
    const direction = parseWorkingDirectionField(value.working_direction);
    if (direction !== undefined) {
      parsed.working_direction = direction;
    }
  }

  if ("direction_sequence" in value) {
    const sequence = parseDirectionSequenceField(value.direction_sequence);
    if (sequence !== undefined) {
      parsed.direction_sequence = sequence;
    }
  }

  return parsed;
}
