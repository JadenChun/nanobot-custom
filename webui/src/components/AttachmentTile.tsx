import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { FileIcon, ImageIcon, Loader2, PlaySquare } from "lucide-react";
import { useTranslation } from "react-i18next";

import { MobileVideoPlayer } from "@/components/MobileVideoPlayer";
import { VideoPlayer } from "@/components/VideoPlayer";
import { useMediaSource } from "@/lib/mobile-media";
import { isMobileRuntimeActive } from "@/lib/mobile-runtime";
import { cn } from "@/lib/utils";
import type { UIMediaAttachment } from "@/lib/types";

interface AttachmentTileProps {
  attachment: UIMediaAttachment;
  className?: string;
  inline?: boolean;
  variant?: "default" | "compact";
}

export function AttachmentTile({ attachment, className, inline = false, variant = "default" }: AttachmentTileProps) {
  const { t } = useTranslation();
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [failed, setFailed] = useState(false);
  const [imageLoaded, setImageLoaded] = useState(false);
  const media = useMediaSource(attachment.url);
  const resolvedUrl = media.src;
  const hasUrl = typeof resolvedUrl === "string" && resolvedUrl.length > 0;
  const label = attachmentLabel(attachment, t);

  useLayoutEffect(() => {
    setFailed(false);
    const node = imgRef.current;
    if (node && node.complete && node.naturalWidth > 0) {
      setImageLoaded(true);
      return;
    }
    setImageLoaded(false);
  }, [resolvedUrl]);

  if (attachment.kind === "image" && hasUrl && !failed) {
    return (
      <AttachmentFrame
        attachment={attachment}
        className={className}
        inline={inline}
        variant={variant}
      >
        <a
          href={resolvedUrl}
          target="_blank"
          rel="noreferrer noopener"
          className={cn(
            "relative block bg-muted/20",
            !imageLoaded && (variant === "compact" ? "min-h-24 min-w-24" : "min-h-40 min-w-40"),
          )}
          aria-label={attachment.name
            ? t("message.openAttachment", { name: attachment.name })
            : t("lightbox.open", { defaultValue: "Open image" })}
        >
          <img
            ref={imgRef}
            src={resolvedUrl}
            alt={attachment.name ?? ""}
            decoding="async"
            draggable={false}
            onLoad={() => setImageLoaded(true)}
            onError={() => setFailed(true)}
            className={cn(
              "block h-auto max-w-full bg-background object-contain transition-opacity duration-200",
              imageLoaded ? "opacity-100" : "opacity-0",
              variant === "compact" ? "max-h-40" : "max-h-[34rem]",
            )}
          />
          {imageLoaded ? null : (
            <span
              className="absolute inset-0 grid place-items-center bg-muted/40"
              aria-busy="true"
              aria-label={t("message.mediaLoading", { defaultValue: "Loading media…" })}
            >
              <Loader2
                className="h-5 w-5 animate-spin text-muted-foreground motion-reduce:animate-none"
                aria-hidden
              />
            </span>
          )}
        </a>
      </AttachmentFrame>
    );
  }

  if (attachment.kind === "video" && hasUrl) {
    const videoLabel = attachment.name ? `${label}: ${attachment.name}` : label;
    const mobile = isMobileRuntimeActive();
    return (
      <AttachmentFrame
        attachment={attachment}
        className={className}
        inline={inline}
        variant={variant}
      >
        {mobile ? (
          <MobileVideoPlayer
            key={resolvedUrl}
            src={resolvedUrl}
            label={videoLabel}
            className={cn("block w-full bg-black", variant === "compact" ? "max-h-40" : "max-h-[26rem]")}
          />
        ) : (
          <VideoPlayer
            key={resolvedUrl}
            src={resolvedUrl}
            label={videoLabel}
            fileName={attachment.name}
            layout="inline"
            maxWidthRem={variant === "compact" ? 20 : 32}
            maxHeightRem={variant === "compact" ? 10 : 26}
          />
        )}
      </AttachmentFrame>
    );
  }

  const Icon = attachment.kind === "video"
    ? PlaySquare
    : attachment.kind === "image"
      ? ImageIcon
      : FileIcon;
  const body = (
    <>
      <Icon className="h-4 w-4 flex-none" aria-hidden />
      <span className="min-w-0 truncate">{attachment.name ?? label}</span>
    </>
  );

  if (hasUrl && !failed) {
    return (
      <a
        href={resolvedUrl}
        download={attachment.name ?? label}
        title={attachment.name ?? undefined}
        aria-label={label}
        className={cn(
          "flex max-w-[18rem] items-center gap-2 rounded-control",
          "border border-border/60 bg-muted/40 px-3 py-2 text-xs text-muted-foreground",
          "transition-colors hover:bg-muted/55 hover:text-foreground",
          variant === "compact" && "max-w-[14rem] rounded-xl px-2.5 py-1.5 text-[11.5px]",
          className,
        )}
      >
        {body}
      </a>
    );
  }

  return (
    <div
      className={cn(
        "flex max-w-[18rem] items-center gap-2 rounded-control",
        "border border-border/60 bg-muted/35 px-3 py-2 text-xs text-muted-foreground",
        variant === "compact" && "max-w-[14rem] rounded-xl px-2.5 py-1.5 text-[11.5px]",
        className,
      )}
      title={attachment.name ?? undefined}
      aria-label={label}
    >
      {body}
      <span className="sr-only">
        {t("message.attachmentUnavailable", { defaultValue: "Attachment unavailable" })}
      </span>
    </div>
  );
}

function AttachmentFrame({
  attachment,
  children,
  className,
  inline = false,
  variant = "default",
}: {
  attachment: UIMediaAttachment;
  children: ReactNode;
  className?: string;
  inline?: boolean;
  variant?: "default" | "compact";
}) {
  const frameClassName = cn(
    "not-prose my-3 block w-fit max-w-full overflow-hidden rounded-control",
    "border border-border/60 bg-muted/40",
    attachment.kind === "image" && "bg-background/85",
    // The desktop player sizes itself to the clip; the mobile player fills the frame.
    attachment.kind === "video" && isMobileRuntimeActive() && "w-[min(100%,32rem)]",
    variant === "compact" && "my-1 rounded-xl shadow-none",
    variant === "compact" && attachment.kind === "video" && isMobileRuntimeActive() && "w-[min(100%,20rem)]",
    className,
  );
  const bodyClassName = "block max-w-full";
  const body = inline ? (
    <span className={bodyClassName}>{children}</span>
  ) : (
    <div className={bodyClassName}>{children}</div>
  );
  return inline ? (
    <span className={frameClassName}>
      {body}
    </span>
  ) : (
    <figure className={frameClassName}>
      {body}
    </figure>
  );
}

function attachmentLabel(attachment: UIMediaAttachment, t: ReturnType<typeof useTranslation>["t"]): string {
  if (attachment.kind === "video") {
    return t("message.videoAttachment", { defaultValue: "Video attachment" });
  }
  if (attachment.kind === "image") {
    return t("message.imageAttachment", { defaultValue: "Image attachment" });
  }
  return t("message.fileAttachment", { defaultValue: "File attachment" });
}
