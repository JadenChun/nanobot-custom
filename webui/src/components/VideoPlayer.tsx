import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { CircleAlert, Download, Loader2, RotateCw } from "lucide-react";
import { useTranslation } from "react-i18next";

import { cn } from "@/lib/utils";

/** Shape reserved before the clip reports its size, so the layout does not jump. */
const FALLBACK_ASPECT_RATIO = 16 / 9;

type VideoStatus = "loading" | "ready" | "error";

interface VideoPlayerProps {
  src: string;
  label: string;
  /** Suggested file name for the download link shown when the clip cannot play. */
  fileName?: string;
  /**
   * "inline" sizes the player to the clip's aspect ratio within the given caps
   * (message attachments). "fill" fits the clip inside its parent, which must
   * have a definite size (preview panels).
   */
  layout: "inline" | "fill";
  /** Inline caps, in rem. */
  maxWidthRem?: number;
  maxHeightRem?: number;
  className?: string;
}

/**
 * Desktop video player shared by chat attachments and the file preview panel.
 *
 * The clip never sizes the layout by its intrinsic resolution: inline players
 * reserve an aspect-ratio box, and fill players are fitted to the measured
 * parent. A clip the browser cannot load gets a readable fallback with retry
 * and download actions instead of a dead black control bar. It renders only
 * phrasing elements so it can sit inside a Markdown paragraph.
 */
export function VideoPlayer({
  src,
  label,
  fileName,
  layout,
  maxWidthRem = 32,
  maxHeightRem = 26,
  className,
}: VideoPlayerProps) {
  const { t } = useTranslation();
  const videoRef = useRef<HTMLVideoElement>(null);
  const frameRef = useRef<HTMLSpanElement>(null);
  const [status, setStatus] = useState<VideoStatus>("loading");
  const [aspectRatio, setAspectRatio] = useState(FALLBACK_ASPECT_RATIO);
  const [bounds, setBounds] = useState<{ width: number; height: number } | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    // A paused player can keep a byte range open until its source is unloaded.
    return () => releaseVideoElement(video);
  }, []);

  useLayoutEffect(() => {
    if (layout !== "fill") return;
    const frame = frameRef.current;
    if (!frame) return;
    const measure = () => {
      const width = frame.clientWidth;
      const height = frame.clientHeight;
      setBounds((current) => (
        current && current.width === width && current.height === height ? current : { width, height }
      ));
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(frame);
    return () => observer.disconnect();
  }, [layout]);

  const onLoadedMetadata = useCallback(() => {
    const video = videoRef.current;
    if (video?.videoWidth && video.videoHeight) {
      setAspectRatio(video.videoWidth / video.videoHeight);
    }
    setStatus("ready");
  }, []);

  const retry = useCallback(() => {
    setStatus("loading");
    videoRef.current?.load();
  }, []);

  const failed = status === "error";
  const videoStyle: CSSProperties | undefined = layout === "fill" && bounds
    ? fitWithin(bounds, aspectRatio)
    : undefined;

  const player = (
    <video
      ref={videoRef}
      src={src}
      controls={!failed}
      playsInline
      preload="metadata"
      aria-label={label}
      onLoadedMetadata={onLoadedMetadata}
      onError={() => setStatus("error")}
      style={videoStyle}
      className={cn(
        "bg-black object-contain",
        layout === "inline" ? "absolute inset-0 h-full w-full" : "rounded-control",
        layout === "fill" && !videoStyle && "max-h-full max-w-full",
        failed && "invisible",
      )}
    />
  );

  const overlay = failed ? (
    <span
      role="status"
      className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-muted/60 px-4 text-center text-xs text-muted-foreground"
    >
      <CircleAlert className="h-5 w-5" aria-hidden />
      <span>{t("message.videoUnavailable", { defaultValue: "This video can't be played here." })}</span>
      <span className="flex items-center gap-2">
        <button
          type="button"
          onClick={retry}
          className="inline-flex items-center gap-1 rounded-md border border-border/70 bg-background px-2 py-1 text-foreground hover:bg-muted"
        >
          <RotateCw className="h-3.5 w-3.5" aria-hidden />
          {t("message.videoRetry", { defaultValue: "Try again" })}
        </button>
        <a
          href={src}
          download={fileName ?? true}
          className="inline-flex items-center gap-1 rounded-md border border-border/70 bg-background px-2 py-1 text-foreground hover:bg-muted"
        >
          <Download className="h-3.5 w-3.5" aria-hidden />
          {t("message.videoDownload", { defaultValue: "Download video" })}
        </a>
      </span>
    </span>
  ) : status === "loading" ? (
    <span className="pointer-events-none absolute inset-0 grid place-items-center" aria-busy="true">
      <Loader2 className="h-5 w-5 animate-spin text-white/80 motion-reduce:animate-none" aria-hidden />
      <span className="sr-only">{t("message.mediaLoading", { defaultValue: "Loading media…" })}</span>
    </span>
  ) : null;

  if (layout === "inline") {
    return (
      <span
        className={cn("relative block max-w-full overflow-hidden bg-black", className)}
        style={{
          aspectRatio: String(aspectRatio),
          width: `min(${maxWidthRem}rem, ${(maxHeightRem * aspectRatio).toFixed(3)}rem)`,
        }}
        data-video-status={status}
      >
        {player}
        {overlay}
      </span>
    );
  }

  return (
    <span
      ref={frameRef}
      className={cn("relative flex h-full w-full min-w-0 items-center justify-center overflow-hidden", className)}
      data-video-status={status}
    >
      {player}
      {overlay}
    </span>
  );
}

function fitWithin(bounds: { width: number; height: number }, ratio: number): CSSProperties | undefined {
  if (bounds.width <= 0 || bounds.height <= 0) return undefined;
  const width = Math.min(bounds.width, bounds.height * ratio);
  return { width: Math.floor(width), height: Math.floor(width / ratio) };
}

function releaseVideoElement(video: HTMLVideoElement | null): void {
  if (!video?.hasAttribute("src")) return;
  video.removeAttribute("src");
  if (typeof video.load === "function") {
    video.load();
  }
}
