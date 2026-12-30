/** A rectangle in CSS pixels of the chat page. */
export interface PlacedRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Elements that float above the page. The native browser view sits above all web content, so
 * while one of these overlaps it the view has to step aside.
 */
export const OVERLAY_SELECTOR = [
  '[role="dialog"]',
  '[role="alertdialog"]',
  '[role="menu"]',
  '[role="listbox"]',
  '[role="tooltip"]',
  "[data-radix-popper-content-wrapper]",
  "[data-sonner-toast]",
  '[role="status"][data-toast]',
  // The floating Live View preview and its drag ghost (ComputerUseLiveView).
  "[data-browser-overlay]",
].join(",");

/**
 * Modal surfaces take the user's attention whole: the view hides under them wherever they are.
 * Radix dialogs do not set `aria-modal`, so a dialog counts as modal unless it says otherwise;
 * non-modal ones (`aria-modal="false"`) only matter where they overlap.
 */
function isModal(node: Element): boolean {
  const role = node.getAttribute("role");
  return role === "alertdialog"
    || (role === "dialog" && node.getAttribute("aria-modal") !== "false");
}

/** Ancestors that clip their content, nearest first. Rarely changes, so callers cache it. */
export function clippingAncestors(element: HTMLElement): HTMLElement[] {
  const clippers: HTMLElement[] = [];
  for (let node = element.parentElement; node && node !== document.body; node = node.parentElement) {
    const style = getComputedStyle(node);
    if (
      style.overflowX !== "visible" || style.overflowY !== "visible"
      || style.contain.includes("paint")
    ) clippers.push(node);
  }
  return clippers;
}

/** The part of `element` that is actually on screen, or null when none of it is. */
export function visibleRect(element: HTMLElement, clippers: readonly HTMLElement[]): PlacedRect | null {
  const box = element.getBoundingClientRect();
  let left = box.left;
  let top = box.top;
  let right = box.right;
  let bottom = box.bottom;
  const clip = (l: number, t: number, r: number, b: number) => {
    left = Math.max(left, l);
    top = Math.max(top, t);
    right = Math.min(right, r);
    bottom = Math.min(bottom, b);
  };
  clip(0, 0, window.innerWidth, window.innerHeight);
  for (const clipper of clippers) {
    const c = clipper.getBoundingClientRect();
    clip(c.left, c.top, c.right, c.bottom);
  }
  const x = Math.round(left);
  const y = Math.round(top);
  const width = Math.round(right) - x;
  const height = Math.round(bottom) - y;
  if (!(width >= 1 && height >= 1)) return null;
  return { x, y, width, height };
}

/**
 * Whether an overlay is really showing. Closed popups often stay mounted, faded out and marked
 * `aria-hidden` or `data-state="closed"`; those must not keep the view hidden.
 */
function renders(node: Element): boolean {
  if (node.getAttribute("data-state") === "closed") return false;
  if (node.closest('[aria-hidden="true"], [hidden], [inert]')) return false;
  if (typeof node.checkVisibility === "function") {
    return node.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  }
  const style = getComputedStyle(node);
  return style.display !== "none" && style.visibility !== "hidden" && style.opacity !== "0";
}

/** Whether something floating above the page overlaps `rect`, ignoring what holds `element`. */
export function overlayCovers(element: HTMLElement, rect: PlacedRect): boolean {
  for (const node of document.querySelectorAll(OVERLAY_SELECTOR)) {
    if (node.contains(element) || element.contains(node) || !renders(node)) continue;
    if (isModal(node)) return true;
    const box = node.getBoundingClientRect();
    if (box.width <= 0 || box.height <= 0) continue;
    if (
      box.left < rect.x + rect.width && box.right > rect.x
      && box.top < rect.y + rect.height && box.bottom > rect.y
    ) return true;
  }
  return false;
}

/** What to open for text typed in the address bar. Null for an empty entry. */
export function normalizeAddress(input: string, allowSearch = true): string | null {
  const text = input.trim();
  if (!text) return null;
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(text)) return text;
  if (/^(localhost|\d{1,3}(\.\d{1,3}){3})(:\d+)?([/?#]|$)/i.test(text)) return `http://${text}`;
  if (!/\s/.test(text) && /^[^./]+(\.[^./]+)+(:\d+)?([/?#].*)?$/.test(text)) return `https://${text}`;
  if (!allowSearch) return null;
  return `https://duckduckgo.com/?q=${encodeURIComponent(text)}`;
}
