import type { SessionArtifact } from "@/lib/types";

/**
 * Format user-selected session artifacts as a clean, readable reference header
 * prepended to the outgoing prompt so both the LLM (which can read the path)
 * and the rendered user bubble (which links file paths) handle them naturally.
 */
export function formatArtifactReferencesMessage(
  content: string,
  artifacts?: readonly Pick<SessionArtifact, "title" | "path" | "previewPath">[] | null,
): string {
  if (!artifacts?.length) return content;
  const lines = artifacts.map((artifact) => {
    const target = artifact.path.trim() || artifact.previewPath.trim();
    const title = artifact.title.trim();
    if (title && title !== target && !target.endsWith(`/${title}`)) {
      return `- ${title}: \`${target}\``;
    }
    return `- \`${target}\``;
  });
  const header = lines.length === 1
    ? `Referenced artifact:\n${lines[0]}`
    : `Referenced artifacts:\n${lines.join("\n")}`;
  const trimmed = content.trim();
  return trimmed ? `${header}\n\n${trimmed}` : header;
}
