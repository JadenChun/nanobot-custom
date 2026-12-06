import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ThinkingReasoningShell } from "@/components/thread/activity/ThinkingReasoningShell";

afterEach(() => {
  vi.useRealTimers();
});

function renderShell(expanded: boolean) {
  return render(
    <ThinkingReasoningShell
      active={false}
      expanded={expanded}
      label="Thought"
      viewportRef={() => undefined}
      contentRef={() => undefined}
      fadeTop={false}
      fadeBottom={false}
      onToggle={vi.fn()}
      onScroll={vi.fn()}
    >
      <button type="button">Hidden action</button>
    </ThinkingReasoningShell>,
  );
}

describe("ThinkingReasoningShell", () => {
  it("makes collapsed descendants inert as well as visually hidden", () => {
    const { rerender } = renderShell(false);
    const disclosure = screen.getByRole("button", { name: "Thought" });
    const collapsible = disclosure.nextElementSibling;

    expect(collapsible).toHaveAttribute("inert");
    expect(collapsible).toHaveAttribute("aria-hidden", "true");

    rerender(
      <ThinkingReasoningShell
        active={false}
        expanded
        label="Thought"
        viewportRef={() => undefined}
        contentRef={() => undefined}
        fadeTop={false}
        fadeBottom={false}
        onToggle={vi.fn()}
        onScroll={vi.fn()}
      >
        <button type="button">Hidden action</button>
      </ThinkingReasoningShell>,
    );

    expect(disclosure.nextElementSibling).not.toHaveAttribute("inert");
    expect(disclosure.nextElementSibling).toHaveAttribute("aria-hidden", "false");
  });

  it("keeps the collapsible grid mounted for smooth first-step expand and defers contentVisibility until collapse settles", () => {
    vi.useFakeTimers();
    const { rerender } = render(
      <ThinkingReasoningShell
        active
        expanded
        hasDetails={false}
        label="Working"
        viewportRef={() => undefined}
        contentRef={() => undefined}
        fadeTop={false}
        fadeBottom={false}
        onToggle={vi.fn()}
        onScroll={vi.fn()}
      >
        <div>First step</div>
      </ThinkingReasoningShell>,
    );

    const status = screen.getByRole("status", { name: "Working" });
    const collapsible = status.nextElementSibling as HTMLElement;
    expect(collapsible).not.toBeNull();
    expect(collapsible).toHaveClass("grid-rows-[0fr]", "opacity-0");

    // Transition pending -> first detail on the same mounted shell:
    rerender(
      <ThinkingReasoningShell
        active
        expanded
        hasDetails
        label="Working · 1s"
        viewportRef={() => undefined}
        contentRef={() => undefined}
        fadeTop={false}
        fadeBottom={false}
        onToggle={vi.fn()}
        onScroll={vi.fn()}
      >
        <div>First step</div>
      </ThinkingReasoningShell>,
    );

    const disclosure = screen.getByRole("button", { name: "Working · 1s" });
    expect(disclosure.nextElementSibling).toBe(collapsible);
    expect(collapsible).toHaveClass("grid-rows-[1fr]", "opacity-100");
    const clip = collapsible.firstElementChild as HTMLElement;
    expect(clip.style.contentVisibility).not.toBe("hidden");

    // Collapse after completion: contentVisibility must stay visible while the
    // 220ms grid-template-rows animation runs, then hide once settled.
    rerender(
      <ThinkingReasoningShell
        active={false}
        expanded={false}
        hasDetails
        label="Worked for 1s"
        viewportRef={() => undefined}
        contentRef={() => undefined}
        fadeTop={false}
        fadeBottom={false}
        onToggle={vi.fn()}
        onScroll={vi.fn()}
      >
        <div>First step</div>
      </ThinkingReasoningShell>,
    );

    expect(collapsible).toHaveClass("grid-rows-[0fr]", "opacity-0");
    expect(clip.style.contentVisibility).not.toBe("hidden");

    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(clip.style.contentVisibility).toBe("hidden");
  });
});
