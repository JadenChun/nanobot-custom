/** Shareable references for Kohaku sessions, e.g. for handing a chat to another agent. */

const SESSION_LINK_PREFIX = "kohaku://session/";

/**
 * Build a `kohaku://session/<session key>` link. The raw key (for example
 * `websocket:<uuid>`) stays readable, so the history file can still be found
 * by stripping the prefix; only characters that would break a URL are encoded.
 */
export function sessionLink(key: string): string {
  const encoded = encodeURIComponent(key)
    .replace(/%3A/gi, ":")
    // encodeURIComponent keeps parentheses, which would end a markdown link early.
    .replace(/\(/g, "%28")
    .replace(/\)/g, "%29");
  return SESSION_LINK_PREFIX + encoded;
}

/** Markdown link titled with the chat title, or the bare link when untitled. */
export function sessionMarkdownLink(key: string, title?: string | null): string {
  const link = sessionLink(key);
  const label = (title ?? "").replace(/\s+/g, " ").trim();
  if (!label) return link;
  return `[${label.replace(/[\\[\]]/g, "\\$&")}](${link})`;
}
