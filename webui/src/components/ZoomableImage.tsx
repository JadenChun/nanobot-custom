import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { useTranslation } from "react-i18next";

import { cn } from "@/lib/utils";

export const MIN_IMAGE_SCALE = 0.1;
export const MAX_IMAGE_SCALE = 8;
export const IMAGE_ZOOM_STEP = 1.25;
const FIT_PADDING = 24;

export interface ImageSize {
  width: number;
  height: number;
}

type ZoomState = { mode: "fit" } | { mode: "custom"; scale: number };

interface ScrollAnchor {
  /** Pointer offset inside the scroll container's viewport. */
  px: number;
  py: number;
  /** Position under the pointer as a ratio of the image size. */
  ratioX: number;
  ratioY: number;
}

export function clampImageScale(scale: number): number {
  if (!Number.isFinite(scale)) return 1;
  return Math.min(MAX_IMAGE_SCALE, Math.max(MIN_IMAGE_SCALE, scale));
}

/** Scale that shows the whole image inside the box, never enlarging past 100 %. */
export function computeFitScale(natural: ImageSize, box: ImageSize): number {
  if (natural.width <= 0 || natural.height <= 0) return 1;
  if (box.width <= 0 || box.height <= 0) return 1;
  return Math.min(
    1,
    Math.max(1, box.width - FIT_PADDING) / natural.width,
    Math.max(1, box.height - FIT_PADDING) / natural.height,
  );
}

/** Factor to apply to the scale when two pointers move from prevDistance to nextDistance. */
export function pinchFactor(prevDistance: number, nextDistance: number): number {
  if (prevDistance <= 0 || nextDistance <= 0) return 1;
  return nextDistance / prevDistance;
}

/** Offset of an auto-margin centred image inside the scroll container (0 once it overflows). */
export function centeringOffset(boxSize: number, imageSize: number): number {
  return Math.max(0, (boxSize - imageSize) / 2);
}

/** Scroll position that keeps the anchored image point under the pointer after a resize. */
export function anchoredScrollPosition(
  anchor: ScrollAnchor,
  nextImage: ImageSize,
  box: ImageSize,
): { left: number; top: number } {
  return {
    left:
      anchor.ratioX * nextImage.width +
      centeringOffset(box.width, nextImage.width) -
      anchor.px,
    top:
      anchor.ratioY * nextImage.height +
      centeringOffset(box.height, nextImage.height) -
      anchor.py,
  };
}

const TOOL_BUTTON =
  "inline-flex h-7 min-w-7 items-center justify-center rounded-md px-1.5 text-xs " +
  "text-muted-foreground transition-colors hover:bg-muted hover:text-foreground " +
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring " +
  "disabled:pointer-events-none disabled:opacity-40";

interface ZoomableImageProps {
  src: string;
  alt: string;
}

/**
 * Image viewer with fit / 100 % / step zoom, ctrl+wheel and pinch zoom anchored at the
 * pointer, and keyboard shortcuts. Mount it with key={src} so zoom resets per file.
 */
export function ZoomableImage({ src, alt }: ZoomableImageProps) {
  const { t } = useTranslation();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [natural, setNatural] = useState<ImageSize | null>(null);
  const [box, setBox] = useState<ImageSize>({ width: 0, height: 0 });
  const [zoom, setZoom] = useState<ZoomState>({ mode: "fit" });
  const anchorRef = useRef<ScrollAnchor | null>(null);
  const pointersRef = useRef(new Map<number, { x: number; y: number }>());
  const pinchDistanceRef = useRef<number | null>(null);

  const fitScale = natural ? computeFitScale(natural, box) : 1;
  const scale = zoom.mode === "fit" ? fitScale : zoom.scale;
  const imageSize: ImageSize | null = natural
    ? { width: natural.width * scale, height: natural.height * scale }
    : null;

  const latestRef = useRef({ scale, natural, box, fitScale });
  latestRef.current = { scale, natural, box, fitScale };

  const measure = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    setBox((prev) =>
      prev.width === el.clientWidth && prev.height === el.clientHeight
        ? prev
        : { width: el.clientWidth, height: el.clientHeight },
    );
  }, []);

  useLayoutEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [measure]);

  // Apply the pointer anchor after the new size has been laid out.
  useLayoutEffect(() => {
    const anchor = anchorRef.current;
    const el = containerRef.current;
    if (!anchor || !el || !imageSize) return;
    anchorRef.current = null;
    const next = anchoredScrollPosition(anchor, imageSize, {
      width: el.clientWidth,
      height: el.clientHeight,
    });
    el.scrollLeft = Math.max(0, next.left);
    el.scrollTop = Math.max(0, next.top);
  });

  const zoomTo = useCallback((nextScale: number, point?: { x: number; y: number }) => {
    const el = containerRef.current;
    const { scale: current, natural: size, box: boxSize } = latestRef.current;
    if (!size) return;
    const clamped = clampImageScale(nextScale);
    if (el) {
      const rect = el.getBoundingClientRect();
      const px = point ? point.x - rect.left : boxSize.width / 2;
      const py = point ? point.y - rect.top : boxSize.height / 2;
      const imgW = size.width * current;
      const imgH = size.height * current;
      anchorRef.current = {
        px,
        py,
        ratioX: imgW > 0 ? (el.scrollLeft + px - centeringOffset(boxSize.width, imgW)) / imgW : 0.5,
        ratioY: imgH > 0 ? (el.scrollTop + py - centeringOffset(boxSize.height, imgH)) / imgH : 0.5,
      };
    }
    setZoom({ mode: "custom", scale: clamped });
  }, []);

  const zoomBy = useCallback(
    (factor: number, point?: { x: number; y: number }) => {
      zoomTo(latestRef.current.scale * factor, point);
    },
    [zoomTo],
  );

  const zoomByRef = useRef(zoomBy);
  zoomByRef.current = zoomBy;

  // Native non-passive listener so ctrl/cmd + wheel (and trackpad pinch) can be intercepted.
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      if (!latestRef.current.natural) return;
      event.preventDefault();
      zoomByRef.current(Math.exp(-event.deltaY * 0.01), {
        x: event.clientX,
        y: event.clientY,
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const setFit = useCallback(() => setZoom({ mode: "fit" }), []);
  const setActual = useCallback(() => zoomTo(1), [zoomTo]);

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "+" || event.key === "=") {
      event.preventDefault();
      zoomBy(IMAGE_ZOOM_STEP);
    } else if (event.key === "-" || event.key === "_") {
      event.preventDefault();
      zoomBy(1 / IMAGE_ZOOM_STEP);
    } else if (event.key === "0") {
      event.preventDefault();
      setFit();
    } else if (event.key === "1") {
      event.preventDefault();
      setActual();
    }
  };

  const pinchMidpoint = () => {
    const [a, b] = [...pointersRef.current.values()];
    if (!a || !b) return null;
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y) };
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    pointersRef.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointersRef.current.size === 2) {
      pinchDistanceRef.current = pinchMidpoint()?.distance ?? null;
    }
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!pointersRef.current.has(event.pointerId)) return;
    pointersRef.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointersRef.current.size !== 2) return;
    const mid = pinchMidpoint();
    const prev = pinchDistanceRef.current;
    if (!mid || prev === null) return;
    const factor = pinchFactor(prev, mid.distance);
    pinchDistanceRef.current = mid.distance;
    if (factor !== 1) zoomBy(factor, { x: mid.x, y: mid.y });
  };

  const onPointerEnd = (event: ReactPointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(event.pointerId);
    if (pointersRef.current.size < 2) pinchDistanceRef.current = null;
  };

  const percent = Math.round(scale * 100);
  const ready = natural !== null;

  return (
    <div className="relative h-full min-h-0 bg-muted/20" data-testid="image-viewer">
      <div
        ref={containerRef}
        tabIndex={0}
        role="group"
        aria-label={alt}
        className="flex h-full w-full overflow-auto outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
        style={{ touchAction: "pan-x pan-y" }}
        onKeyDown={onKeyDown}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerEnd}
        onPointerCancel={onPointerEnd}
        onDoubleClick={() => (zoom.mode === "fit" ? setActual() : setFit())}
        data-testid="image-viewer-surface"
      >
        <img
          src={src}
          alt={alt}
          className={cn("m-auto shrink-0 rounded-control", !imageSize && "max-h-full max-w-full object-contain")}
          style={
            imageSize
              ? { width: imageSize.width, height: imageSize.height, maxWidth: "none" }
              : undefined
          }
          loading="eager"
          decoding="async"
          draggable={false}
          onLoad={(event) => {
            const img = event.currentTarget;
            measure();
            if (img.naturalWidth > 0 && img.naturalHeight > 0) {
              setNatural({ width: img.naturalWidth, height: img.naturalHeight });
            }
          }}
        />
      </div>
      <div
        role="toolbar"
        aria-label={t("filePreview.zoomToolbar", { defaultValue: "Image zoom" })}
        className="absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-0.5 rounded-lg border border-border/60 bg-background/90 p-0.5 shadow-sm backdrop-blur"
        data-testid="image-viewer-toolbar"
      >
        <button
          type="button"
          className={TOOL_BUTTON}
          disabled={!ready || scale <= MIN_IMAGE_SCALE}
          onClick={() => zoomBy(1 / IMAGE_ZOOM_STEP)}
          title={t("filePreview.zoomOut", { defaultValue: "Zoom out" })}
          aria-label={t("filePreview.zoomOut", { defaultValue: "Zoom out" })}
          data-testid="image-zoom-out"
        >
          <ZoomOut className="h-4 w-4" aria-hidden />
        </button>
        <span
          className="min-w-[3.25rem] text-center text-xs tabular-nums text-muted-foreground"
          aria-label={t("filePreview.zoomLevel", {
            percent,
            defaultValue: "Zoom level {{percent}}%",
          })}
          data-testid="image-zoom-readout"
        >
          {ready ? percent + "%" : "—"}
        </span>
        <button
          type="button"
          className={TOOL_BUTTON}
          disabled={!ready || scale >= MAX_IMAGE_SCALE}
          onClick={() => zoomBy(IMAGE_ZOOM_STEP)}
          title={t("filePreview.zoomIn", { defaultValue: "Zoom in" })}
          aria-label={t("filePreview.zoomIn", { defaultValue: "Zoom in" })}
          data-testid="image-zoom-in"
        >
          <ZoomIn className="h-4 w-4" aria-hidden />
        </button>
        <span className="mx-0.5 h-4 w-px bg-border" aria-hidden />
        <button
          type="button"
          className={cn(TOOL_BUTTON, zoom.mode === "fit" && "bg-muted text-foreground")}
          disabled={!ready}
          aria-pressed={zoom.mode === "fit"}
          onClick={setFit}
          title={t("filePreview.zoomFit", { defaultValue: "Fit to view" })}
          aria-label={t("filePreview.zoomFit", { defaultValue: "Fit to view" })}
          data-testid="image-zoom-fit"
        >
          <Maximize2 className="h-4 w-4" aria-hidden />
        </button>
        <button
          type="button"
          className={cn(
            TOOL_BUTTON,
            zoom.mode === "custom" && Math.abs(scale - 1) < 1e-6 && "bg-muted text-foreground",
          )}
          disabled={!ready}
          onClick={setActual}
          title={t("filePreview.zoomActual", { defaultValue: "Actual size (100%)" })}
          aria-label={t("filePreview.zoomActual", { defaultValue: "Actual size (100%)" })}
          data-testid="image-zoom-actual"
        >
          1:1
        </button>
      </div>
    </div>
  );
}
