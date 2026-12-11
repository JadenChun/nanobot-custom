import { useEffect, useState, type RefObject } from "react";

function createPreviewQueue(limit: number) {
  const waiting: Array<() => void> = [];
  let active = 0;
  return (start: () => void) => {
    const run = () => {
      active += 1;
      start();
    };
    if (active < limit) run();
    else waiting.push(run);

    return () => {
      const index = waiting.indexOf(run);
      if (index >= 0) {
        waiting.splice(index, 1);
        return;
      }
      active -= 1;
      waiting.shift()?.();
    };
  };
}

// Leave room in the Android broker (eight streams) for active playback.
export const queueMobilePreview = createPreviewQueue(3);

export function useMediaPreviewVisibility(ref: RefObject<HTMLElement>, enabled: boolean) {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!enabled || !node) return;
    if (typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(([entry]) => {
      const intersecting = Boolean(entry?.isIntersecting);
      if (intersecting) observer.disconnect();
      setVisible(intersecting);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [enabled, ref]);
  return visible;
}

export type MediaSourceStatus = "ready" | "loading" | "error";

export interface MediaSource {
  src?: string;
  status: MediaSourceStatus;
}

/**
 * Resolve one signed media URL for the current surface.
 *
 * Both surfaces use the URL as-is: the browser fetches it directly, and the
 * Android WebView intercepts `/api/media/...` and streams the bytes through the
 * native transport (see `NativeMediaInterceptor`). No base64 bridge hop is
 * involved, so loading state is owned by the `<img>`/`<video>` element itself.
 */
export function useMediaSource(url: string | undefined): MediaSource {
  const [source, setSource] = useState<MediaSource>(() => (
    url ? { src: url, status: "ready" } : { status: "error" }
  ));
  useEffect(() => {
    setSource(url ? { src: url, status: "ready" } : { status: "error" });
  }, [url]);
  return source;
}

/** Backwards-compatible helper for callers that only need the resolved URL. */
export function useMobileMediaUrl(url: string | undefined): string | undefined {
  return useMediaSource(url).src;
}
