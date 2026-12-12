import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import {
  anchoredScrollPosition,
  centeringOffset,
  clampImageScale,
  computeFitScale,
  MAX_IMAGE_SCALE,
  MIN_IMAGE_SCALE,
  pinchFactor,
  ZoomableImage,
} from "@/components/ZoomableImage";

function defineSize(el: HTMLElement, props: Record<string, number>) {
  for (const [key, value] of Object.entries(props)) {
    Object.defineProperty(el, key, { configurable: true, value });
  }
}

function renderViewer(src = "/media/a.png") {
  const utils = render(<ZoomableImage src={src} alt="chart.png" />);
  const surface = screen.getByTestId("image-viewer-surface");
  defineSize(surface, { clientWidth: 424, clientHeight: 324 });
  const img = screen.getByRole("img", { name: "chart.png" });
  defineSize(img, { naturalWidth: 800, naturalHeight: 600 });
  return { ...utils, surface, img };
}

function wheelEvent(init: { deltaY: number; ctrlKey?: boolean; clientX?: number; clientY?: number }) {
  // happy-dom's WheelEvent drops modifier and pointer fields, so build on MouseEvent.
  const event = new MouseEvent("wheel", {
    ctrlKey: init.ctrlKey ?? false,
    clientX: init.clientX ?? 0,
    clientY: init.clientY ?? 0,
    cancelable: true,
    bubbles: true,
  });
  Object.defineProperty(event, "deltaY", { value: init.deltaY });
  return event;
}

function loadImage(img: HTMLElement) {
  act(() => {
    fireEvent.load(img);
  });
}

describe("ZoomableImage helpers", () => {
  it("clamps scale into the supported range", () => {
    expect(clampImageScale(0.001)).toBe(MIN_IMAGE_SCALE);
    expect(clampImageScale(100)).toBe(MAX_IMAGE_SCALE);
    expect(clampImageScale(2)).toBe(2);
    expect(clampImageScale(Number.NaN)).toBe(1);
  });

  it("fits within the box minus padding and never enlarges", () => {
    expect(computeFitScale({ width: 800, height: 600 }, { width: 424, height: 324 })).toBeCloseTo(0.5);
    expect(computeFitScale({ width: 100, height: 50 }, { width: 424, height: 324 })).toBe(1);
    expect(computeFitScale({ width: 800, height: 600 }, { width: 0, height: 0 })).toBe(1);
  });

  it("computes pinch factors and centering offsets", () => {
    expect(pinchFactor(100, 150)).toBeCloseTo(1.5);
    expect(pinchFactor(0, 150)).toBe(1);
    expect(centeringOffset(400, 100)).toBe(150);
    expect(centeringOffset(400, 900)).toBe(0);
  });

  it("keeps the anchored point under the pointer", () => {
    const next = anchoredScrollPosition(
      { px: 100, py: 50, ratioX: 0.5, ratioY: 0.25 },
      { width: 2000, height: 1000 },
      { width: 400, height: 300 },
    );
    expect(next).toEqual({ left: 900, top: 200 });
  });
});

describe("ZoomableImage", () => {
  it("starts fitted and reports the fit percentage once loaded", () => {
    const { img } = renderViewer();
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("—");
    expect(screen.getByTestId("image-zoom-fit")).toBeDisabled();
    loadImage(img);
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("50%");
    expect(screen.getByTestId("image-zoom-fit")).toHaveAttribute("aria-pressed", "true");
    expect(img).toHaveStyle({ width: "400px", height: "300px" });
  });

  it("zooms with the toolbar and switches between fit and 100%", () => {
    const { img } = renderViewer();
    loadImage(img);
    fireEvent.click(screen.getByTestId("image-zoom-in"));
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("63%");
    expect(screen.getByTestId("image-zoom-fit")).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(screen.getByTestId("image-zoom-actual"));
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("100%");
    expect(img).toHaveStyle({ width: "800px", height: "600px" });
    fireEvent.click(screen.getByTestId("image-zoom-out"));
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("80%");
    fireEvent.click(screen.getByTestId("image-zoom-fit"));
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("50%");
    expect(screen.getByTestId("image-zoom-fit")).toHaveAttribute("aria-pressed", "true");
  });

  it("stops at the maximum zoom", () => {
    const { img } = renderViewer();
    loadImage(img);
    for (let i = 0; i < 20; i += 1) fireEvent.click(screen.getByTestId("image-zoom-in"));
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("800%");
    expect(screen.getByTestId("image-zoom-in")).toBeDisabled();
  });

  it("zooms with ctrl+wheel and keeps the pointer position anchored", () => {
    const { img, surface } = renderViewer();
    loadImage(img);
    fireEvent.click(screen.getByTestId("image-zoom-actual"));
    surface.getBoundingClientRect = () =>
      ({ left: 0, top: 0, right: 424, bottom: 324, width: 424, height: 324, x: 0, y: 0 }) as DOMRect;
    surface.scrollLeft = 0;
    surface.scrollTop = 0;
    // Pointer at (200, 100) sits over image point (200, 100) of the 800x600 image.
    const event = wheelEvent({
      deltaY: -Math.log(2) / 0.01,
      ctrlKey: true,
      clientX: 200,
      clientY: 100,
    });
    act(() => {
      surface.dispatchEvent(event);
    });
    expect(event.defaultPrevented).toBe(true);
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("200%");
    // ratio 0.25 / 0.1667 of the new 1600x1200 image minus the pointer offset.
    expect(surface.scrollLeft).toBeCloseTo(400 - 200);
    expect(surface.scrollTop).toBeCloseTo(200 - 100);
  });

  it("ignores plain wheel scrolling", () => {
    const { img, surface } = renderViewer();
    loadImage(img);
    const event = wheelEvent({ deltaY: -120 });
    act(() => {
      surface.dispatchEvent(event);
    });
    expect(event.defaultPrevented).toBe(false);
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("50%");
  });

  it("supports keyboard shortcuts", () => {
    const { img, surface } = renderViewer();
    loadImage(img);
    fireEvent.keyDown(surface, { key: "1" });
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("100%");
    fireEvent.keyDown(surface, { key: "+" });
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("125%");
    fireEvent.keyDown(surface, { key: "-" });
    fireEvent.keyDown(surface, { key: "-" });
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("80%");
    fireEvent.keyDown(surface, { key: "0" });
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("50%");
  });

  it("toggles between fit and 100% on double click", () => {
    const { img, surface } = renderViewer();
    loadImage(img);
    fireEvent.doubleClick(surface);
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("100%");
    fireEvent.doubleClick(surface);
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("50%");
  });

  it("pinch-zooms with two pointers", () => {
    const { img, surface } = renderViewer();
    loadImage(img);
    fireEvent.click(screen.getByTestId("image-zoom-actual"));
    surface.getBoundingClientRect = () =>
      ({ left: 0, top: 0, right: 424, bottom: 324, width: 424, height: 324, x: 0, y: 0 }) as DOMRect;
    fireEvent.pointerDown(surface, { pointerId: 1, clientX: 100, clientY: 100 });
    fireEvent.pointerDown(surface, { pointerId: 2, clientX: 200, clientY: 100 });
    fireEvent.pointerMove(surface, { pointerId: 2, clientX: 300, clientY: 100 });
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("200%");
    fireEvent.pointerUp(surface, { pointerId: 2 });
    fireEvent.pointerUp(surface, { pointerId: 1 });
    fireEvent.pointerMove(surface, { pointerId: 1, clientX: 500, clientY: 100 });
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("200%");
  });

  it("re-fits when the container is resized", () => {
    let notify: (() => void) | null = null;
    class FakeResizeObserver {
      constructor(callback: () => void) {
        notify = callback;
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    }
    vi.stubGlobal("ResizeObserver", FakeResizeObserver);
    try {
      const { img, surface } = renderViewer();
      loadImage(img);
      expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("50%");
      defineSize(surface, { clientWidth: 824, clientHeight: 624 });
      act(() => {
        notify?.();
      });
      expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("100%");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("resets when the file changes", () => {
    const { img, rerender } = renderViewer("/media/a.png");
    loadImage(img);
    fireEvent.click(screen.getByTestId("image-zoom-actual"));
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("100%");
    rerender(<ZoomableImage key="/media/b.png" src="/media/b.png" alt="chart.png" />);
    expect(screen.getByTestId("image-zoom-readout")).toHaveTextContent("—");
  });
});
