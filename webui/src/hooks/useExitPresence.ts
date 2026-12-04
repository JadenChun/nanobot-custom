import { useEffect, useState } from "react";

/** Exit animations in the WebUI run for at most ~200ms; keep a small margin. */
export const EXIT_PRESENCE_MS = 240;

export interface ExitPresence<T> {
  /** The live value, or the last non-null value while its exit animation plays. */
  value: T | null;
  /** Whether the surface should be in its open state. */
  open: boolean;
}

/**
 * Keep the last non-null value around briefly after it is cleared.
 *
 * Surfaces such as dialogs and toasts are often rendered only while a piece of
 * state is set (`pending ? <Dialog open /> : null`). Clearing that state
 * unmounts the surface immediately, so its close animation never plays. Render
 * `value` with `open` instead: the surface receives `open={false}` with its
 * previous content, animates out, and is dropped after `exitMs`.
 */
export function useExitPresence<T>(
  value: T | null | undefined,
  exitMs: number = EXIT_PRESENCE_MS,
): ExitPresence<T> {
  const live = value ?? null;
  const [previous, setPrevious] = useState<T | null>(live);
  const [exiting, setExiting] = useState<T | null>(null);

  if (previous !== live) {
    setPrevious(live);
    setExiting(live === null ? previous : null);
  }

  useEffect(() => {
    if (exiting === null) return;
    const timer = window.setTimeout(() => setExiting(null), exitMs);
    return () => window.clearTimeout(timer);
  }, [exiting, exitMs]);

  return { value: live ?? exiting, open: live !== null };
}

/**
 * A closing surface may stay mounted while it animates out. Drop focus held
 * inside it so focus does not sit on content that is hidden from assistive
 * technology and about to unmount. Returns whether focus was released.
 */
export function releaseFocusWithin(container: Element | null | undefined): boolean {
  const active = document.activeElement;
  if (!container || !(active instanceof HTMLElement) || !container.contains(active)) return false;
  active.blur();
  return true;
}
