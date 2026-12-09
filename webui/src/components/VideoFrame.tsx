import { useEffect, useRef } from "react";

import { queueDesktopPreview } from "@/lib/mobile-media";

export function drawVideoFrame(video: HTMLVideoElement, canvas: HTMLCanvasElement, maxEdge = 384): boolean {
  const context = canvas.getContext("2d");
  if (!context || !video.videoWidth || !video.videoHeight) return false;
  const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  try {
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return true;
  } catch {
    return false;
  }
}

export function VideoFrame({ src, onFrame, onError, desktopQueue }: {
  src: string;
  onFrame: (video: HTMLVideoElement) => void;
  onError: () => void;
  desktopQueue?: "thumbnail" | "viewer";
}) {
  const ref = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    let timeout: number | undefined;
    const start = () => {
      timeout = window.setTimeout(onError, 30_000);
      video.src = src;
    };
    const leaveQueue = desktopQueue ? queueDesktopPreview(start, desktopQueue === "viewer") : undefined;
    if (!desktopQueue) start();
    return () => {
      // A paused preview can hold an open byte range until the video is unloaded.
      window.clearTimeout(timeout);
      if (video.hasAttribute("src")) {
        video.removeAttribute("src");
        video.load();
      }
      leaveQueue?.();
    };
  }, [src, onError, desktopQueue]);

  return (
    <video
      ref={ref}
      muted
      playsInline
      preload="auto"
      aria-hidden
      className="pointer-events-none absolute inset-0 h-full w-full opacity-0"
      onLoadedData={(event) => onFrame(event.currentTarget)}
      onError={onError}
    />
  );
}
