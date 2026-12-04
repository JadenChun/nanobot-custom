import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { releaseFocusWithin, useExitPresence } from "@/hooks/useExitPresence";

describe("useExitPresence", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("keeps the last value through the exit window, then drops it", () => {
    const { result, rerender } = renderHook(
      ({ value }: { value: string | null }) => useExitPresence(value, 200),
      { initialProps: { value: "first" as string | null } },
    );
    expect(result.current).toEqual({ value: "first", open: true });

    rerender({ value: null });
    expect(result.current).toEqual({ value: "first", open: false });

    act(() => vi.advanceTimersByTime(199));
    expect(result.current.value).toBe("first");
    act(() => vi.advanceTimersByTime(1));
    expect(result.current).toEqual({ value: null, open: false });
  });

  it("reopens immediately when a value returns during the exit", () => {
    const { result, rerender } = renderHook(
      ({ value }: { value: string | null }) => useExitPresence(value, 200),
      { initialProps: { value: "first" as string | null } },
    );
    rerender({ value: null });
    rerender({ value: "second" });
    expect(result.current).toEqual({ value: "second", open: true });

    act(() => vi.advanceTimersByTime(400));
    expect(result.current).toEqual({ value: "second", open: true });
  });

  it("never reports a value that was not set", () => {
    const { result } = renderHook(() => useExitPresence<string>(null));
    expect(result.current).toEqual({ value: null, open: false });
  });
});

describe("releaseFocusWithin", () => {
  it("blurs focus held inside the container only", () => {
    const inside = document.createElement("div");
    const button = document.createElement("button");
    const other = document.createElement("button");
    inside.append(button);
    document.body.append(inside, other);

    button.focus();
    expect(releaseFocusWithin(inside)).toBe(true);
    expect(document.activeElement).toBe(document.body);

    other.focus();
    expect(releaseFocusWithin(inside)).toBe(false);
    expect(document.activeElement).toBe(other);
    expect(releaseFocusWithin(null)).toBe(false);

    inside.remove();
    other.remove();
  });
});
