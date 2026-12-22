import { useEffect, useRef, useState, type RefObject } from "react";

import type { DesktopBrowserApi } from "@/lib/desktop-host";

import { clippingAncestors, overlayCovers, visibleRect, type PlacedRect } from "./placement";

const ZERO: PlacedRect = { x: 0, y: 0, width: 0, height: 0 };

/**
 * Keeps the desktop app's native browser view on top of `ref`'s element.
 *
 * The native view is not part of the page, so nothing here moves it for free: the element's
 * box is read once per animation frame (this also follows the panel's slide animation, page
 * zoom, scrolling and window resizes) and sent to the desktop app only when it changed. The view
 * steps aside while something floats over it and while the app's window is hidden.
 *
 * Returns whether the view is currently hidden behind an overlay, so the caller can show the
 * still picture in its place.
 */
export function useBrowserPlacement(
  ref: RefObject<HTMLElement | null>,
  api: DesktopBrowserApi | null,
  sessionKey: string,
  active: boolean,
): { covered: boolean } {
  const [covered, setCovered] = useState(false);
  const coveredRef = useRef(false);

  useEffect(() => {
    const element = ref.current;
    if (!active || !api || !element) {
      coveredRef.current = false;
      setCovered(false);
      return undefined;
    }
    let frame = 0;
    let paused = false;
    let overlaysDirty = true;
    let clippers = clippingAncestors(element);
    let lastRect: PlacedRect = ZERO;
    let lastSent = "";

    const send = (rect: PlacedRect, visible: boolean, still: boolean) => {
      const key = `${visible}|${still}|${rect.x}|${rect.y}|${rect.width}|${rect.height}`;
      if (key === lastSent) return;
      lastSent = key;
      api.place({ session_key: sessionKey, rect, visible, ...(still ? { still: true } : {}) });
    };
    const setCoveredState = (value: boolean) => {
      if (coveredRef.current === value) return;
      coveredRef.current = value;
      setCovered(value);
    };

    const tick = () => {
      frame = requestAnimationFrame(tick);
      if (paused) return;
      const rect = visibleRect(element, clippers);
      if (rect === null) {
        setCoveredState(false);
        send(lastRect, false, false);
        return;
      }
      const moved = rect.x !== lastRect.x || rect.y !== lastRect.y
        || rect.width !== lastRect.width || rect.height !== lastRect.height;
      lastRect = rect;
      if (overlaysDirty || moved) {
        overlaysDirty = false;
        setCoveredState(overlayCovers(element, rect));
      }
      if (coveredRef.current) send(rect, false, true);
      else send(rect, true, false);
    };

    const markDirty = () => { overlaysDirty = true; };
    const onHide = () => {
      paused = true;
      send(lastRect, false, false);
    };
    const onShow = () => {
      paused = false;
      lastSent = "";
      overlaysDirty = true;
    };
    const observer = new MutationObserver(markDirty);
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["style", "class", "hidden", "data-state", "aria-hidden"],
    });
    const resizeObserver = typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(() => {
        clippers = clippingAncestors(element);
        markDirty();
      });
    resizeObserver?.observe(element);
    window.addEventListener("nanobot:desktop-hide", onHide);
    window.addEventListener("nanobot:desktop-show", onShow);
    window.addEventListener("resize", markDirty);
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      resizeObserver?.disconnect();
      window.removeEventListener("nanobot:desktop-hide", onHide);
      window.removeEventListener("nanobot:desktop-show", onShow);
      window.removeEventListener("resize", markDirty);
      // Leaving: the view goes back to the background, or stays hidden if it already is.
      lastSent = "";
      send(lastRect, false, false);
      // Reset both, or the next run would skip clearing a `covered` left over from this one.
      coveredRef.current = false;
      setCovered(false);
    };
  }, [active, api, ref, sessionKey]);

  return { covered: active && covered };
}
