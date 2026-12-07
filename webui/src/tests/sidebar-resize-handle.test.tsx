import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SidebarResizeHandle } from "@/components/SidebarResizeHandle";

function Harness({
  initial = 232,
  onEnd,
  onDragging,
}: {
  initial?: number;
  onEnd: (width: number) => void;
  onDragging?: (dragging: boolean) => void;
}) {
  const [width, setWidth] = useState(initial);
  return (
    <div dir="ltr">
      <output data-testid="width">{width}</output>
      <SidebarResizeHandle
        width={width}
        onResize={setWidth}
        onResizeEnd={onEnd}
        onDraggingChange={onDragging}
      />
    </div>
  );
}

describe("SidebarResizeHandle", () => {
  beforeEach(() => {
    HTMLElement.prototype.setPointerCapture = vi.fn();
    HTMLElement.prototype.releasePointerCapture = vi.fn();
  });

  it("follows the pointer, clamps, and reports the final width once", () => {
    const onEnd = vi.fn();
    const onDragging = vi.fn();
    render(<Harness onEnd={onEnd} onDragging={onDragging} />);
    const handle = screen.getByRole("separator", { name: "Resize sidebar" });

    fireEvent.pointerDown(handle, { button: 0, pointerId: 1, clientX: 232 });
    expect(onDragging).toHaveBeenLastCalledWith(true);
    fireEvent.pointerMove(handle, { pointerId: 1, clientX: 282 });
    expect(screen.getByTestId("width")).toHaveTextContent("282");
    fireEvent.pointerMove(handle, { pointerId: 1, clientX: 900 });
    expect(screen.getByTestId("width")).toHaveTextContent("360");
    fireEvent.pointerMove(handle, { pointerId: 1, clientX: -500 });
    expect(screen.getByTestId("width")).toHaveTextContent("200");
    fireEvent.pointerMove(handle, { pointerId: 1, clientX: 252 });
    fireEvent.pointerUp(handle, { pointerId: 1 });

    expect(onDragging).toHaveBeenLastCalledWith(false);
    expect(onEnd).toHaveBeenCalledTimes(1);
    expect(onEnd).toHaveBeenCalledWith(252);

    // Moves after release are ignored.
    fireEvent.pointerMove(handle, { pointerId: 1, clientX: 400 });
    expect(screen.getByTestId("width")).toHaveTextContent("252");
  });

  it("ignores non-primary buttons", () => {
    const onEnd = vi.fn();
    render(<Harness onEnd={onEnd} />);
    const handle = screen.getByRole("separator", { name: "Resize sidebar" });
    fireEvent.pointerDown(handle, { button: 2, pointerId: 1, clientX: 232 });
    fireEvent.pointerMove(handle, { pointerId: 1, clientX: 300 });
    expect(screen.getByTestId("width")).toHaveTextContent("232");
  });
});
