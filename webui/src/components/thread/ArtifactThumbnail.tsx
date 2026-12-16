import { FileText, Film, Image as ImageIcon, ListChecks, Music } from "lucide-react";

import { AssetPreview } from "@/components/AssetPreview";
import type { SessionArtifact } from "@/lib/types";
import { cn } from "@/lib/utils";

export type ArtifactMediaKind = "image" | "video" | "audio";

/** The kind of media an artifact holds, or null for plans and documents. */
export function artifactMediaKind(artifact: Pick<SessionArtifact, "kind" | "mime">): ArtifactMediaKind | null {
  if (artifact.kind !== "media") return null;
  if (artifact.mime.startsWith("video/")) return "video";
  if (artifact.mime.startsWith("audio/")) return "audio";
  return "image";
}

/** True when the gateway signed a URL the list can draw a picture from (an image or a video frame). */
export function artifactHasVisualPreview(artifact: Pick<SessionArtifact, "kind" | "mime" | "url">): boolean {
  const media = artifactMediaKind(artifact);
  return Boolean(artifact.url) && (media === "image" || media === "video");
}

export function SessionArtifactIcon({
  artifact,
  className = "size-3.5",
}: {
  artifact: Pick<SessionArtifact, "kind" | "mime">;
  className?: string;
}) {
  const iconClassName = cn(className, "shrink-0 text-muted-foreground");
  if (artifact.kind === "plan") return <ListChecks className={iconClassName} aria-hidden />;
  const media = artifactMediaKind(artifact);
  if (media === "video") return <Film className={iconClassName} aria-hidden />;
  if (media === "audio") return <Music className={iconClassName} aria-hidden />;
  if (media === "image") return <ImageIcon className={iconClassName} aria-hidden />;
  return <FileText className={iconClassName} aria-hidden />;
}

/**
 * A picture of an artifact that fills its parent: the image itself, the first
 * frame of a video (with a play mark), or the kind's icon when there is nothing
 * to draw. The parent sets the size and the rounding.
 */
export function ArtifactThumbnail({
  artifact,
  compact = false,
  iconClassName = "size-4",
  className,
}: {
  artifact: SessionArtifact;
  /** Small tiles hide the "Preview unavailable" caption and shrink the play mark. */
  compact?: boolean;
  iconClassName?: string;
  className?: string;
}) {
  const media = artifactMediaKind(artifact);
  if (artifactHasVisualPreview(artifact)) {
    return (
      <span className={cn("relative block size-full overflow-hidden", className)}>
        <AssetPreview
          asset={{ url: artifact.url ?? undefined, kind: media === "video" ? "video" : "image", name: artifact.title }}
          compact={compact}
        />
      </span>
    );
  }
  return (
    <span className={cn("grid size-full place-items-center", className)}>
      <SessionArtifactIcon artifact={artifact} className={iconClassName} />
    </span>
  );
}
