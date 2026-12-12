import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import {
  SIDEBAR_DEFAULT_WIDTH,
  SIDEBAR_KEYBOARD_STEP,
  SIDEBAR_MAX_WIDTH,
  SIDEBAR_MIN_WIDTH,
  clampSidebarWidth,
} from "@/lib/sidebar-layout";
import { cn } from "@/lib/utils";

interface SidebarResizeHandleProps {
  width: number;
  /** Live width while dragging or using the keyboard. */
  onResize: (width: number) => void;
  /** Called once a gesture ends, with the final width, so it can be persisted. */
  onResizeEnd: (width: number) => void;
  onDraggingChange?: (dragging: boolean) => void;
}

/** Drag/keyboard separator on the docked sidebar's inline-end edge. */
export function SidebarResizeHandle({
  width,
  onResize,
  onResizeEnd,
  onDraggingChange,
}: SidebarResizeHandleProps) {
  const { t } = useTranslation();
  const dragRef = useRef<{ pointer: number; startX: number; width: number; direction: number } | null>(null);
  const latestRef = useRef(width);
  latestRef.current = width;
  const [dragging, setDragging] = useState(false);

  const finish = () => {
    if (!dragRef.current) return;
    dragRef.current = null;
    setDragging(false);
    onDraggingChange?.(false);
    onResizeEnd(latestRef.current);
  };

  const apply = (next: number) => {
    const clamped = clampSidebarWidth(next);
    latestRef.current = clamped;
    onResize(clamped);
    return clamped;
  };

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={t("sidebar.resize", "Resize sidebar")}
      aria-valuemin={SIDEBAR_MIN_WIDTH}
      aria-valuemax={SIDEBAR_MAX_WIDTH}
      aria-valuenow={width}
      tabIndex={0}
      data-testid="sidebar-resize-handle"
      data-dragging={dragging ? "true" : undefined}
      className={cn(
        "host-no-drag absolute inset-y-0 end-0 z-30 w-2 cursor-col-resize touch-none select-none",
        "after:absolute after:inset-y-0 after:end-0 after:w-px after:bg-transparent after:transition-colors",
        "hover:after:bg-foreground/20 focus-visible:outline-none focus-visible:after:bg-ring",
        "data-[dragging=true]:after:bg-foreground/30",
      )}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        dragRef.current = {
          pointer: event.pointerId,
          startX: event.clientX,
          width,
          // The sidebar hugs the inline-start edge, so dragging toward the
          // inline-end grows it: +x in LTR, -x in RTL.
          direction: getComputedStyle(event.currentTarget).direction === "rtl" ? -1 : 1,
        };
        setDragging(true);
        onDraggingChange?.(true);
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        const drag = dragRef.current;
        if (drag?.pointer !== event.pointerId) return;
        apply(drag.width + (event.clientX - drag.startX) * drag.direction);
      }}
      onPointerUp={finish}
      onPointerCancel={finish}
      onLostPointerCapture={finish}
      onDoubleClick={() => {
        onResizeEnd(apply(SIDEBAR_DEFAULT_WIDTH));
      }}
      onKeyDown={(event) => {
        const rtl = getComputedStyle(event.currentTarget).direction === "rtl";
        const step = SIDEBAR_KEYBOARD_STEP * (event.shiftKey ? 3 : 1);
        let next: number;
        switch (event.key) {
          case "ArrowLeft": next = width + (rtl ? step : -step); break;
          case "ArrowRight": next = width + (rtl ? -step : step); break;
          case "Home": next = SIDEBAR_MIN_WIDTH; break;
          case "End": next = SIDEBAR_MAX_WIDTH; break;
          case "Enter": next = SIDEBAR_DEFAULT_WIDTH; break;
          default: return;
        }
        event.preventDefault();
        onResizeEnd(apply(next));
      }}
    />
  );
}
