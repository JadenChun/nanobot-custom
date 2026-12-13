import type { GoalPlanStep, UIMessage } from "@/lib/types";

/** Longest direction phrase the working header shows before truncating. */
const DIRECTION_MAX_CHARS = 96;
const MAX_RAW_NOTE_CHARS = 4096;
const MAX_RAW_PLAN_STEP_CHARS = 512;

const THINK_BLOCK_RE = /<(think|thinking|thought)>[\s\S]*?<\/\1>/gi;
const UNCLOSED_THINK_RE = /<(?:think|thinking|thought)(?:>|(?![A-Za-z0-9_\-:>/]))/i;
const ORPHAN_CLOSE_THINK_RE = /<\/(?:think|thinking|thought)>/gi;
const FENCE_BACKTICK_RE = /```/g;
const FENCE_TILDE_RE = /~~~/g;
const FENCE_BACKTICK_BLOCK_RE = /```[\s\S]*?```/g;
const FENCE_TILDE_BLOCK_RE = /~~~[\s\S]*?~~~/g;
const INLINE_CODE_RE = /`[^`]*`/g;
const SHELL_PROMPT_LINE_RE = /^\s*\$\s+.*$/gm;
const IMAGE_MD_RE = /!\[[^\]]*\]\([^)]*\)/g;
const LINK_MD_RE = /\[([^\]]*)\]\([^)]*\)/g;
const URL_RE = /(?:https?|wss?|ftp|file):\/\/[^\s<>"')\]}]+/gi;
const BEARER_BASIC_RE = /\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+/gi;
const QUERY_SECRET_RE = /[?&](?:api_?key|access_?token|auth_?token|refresh_?token|id_?token|token|secret|password|passwd|auth|signature|sig|key)=[^\s&#]+/gi;
const ENV_SECRET_RE = /(^|[\s;,({])(?:[A-Z0-9_]*?(?:API[_-]?KEY|ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|REFRESH[_-]?TOKEN|ID[_-]?TOKEN|TOKEN|SECRET|PASSWORD|PASSWD|AUTH|CREDENTIAL|PRIVATE[_-]?KEY|ACCESS[_-]?KEY|SECRET[_-]?KEY)[A-Z0-9_]*)\s*=\s*(?:"[^"]*"|'[^']*'|[^\s;,)}]+)/gim;
const CLI_SECRET_FLAG_RE = /--(?:api-?key|access-?token|auth-?token|token|secret|password|auth)(?:=|\s+)(?:"[^"]*"|'[^']*'|[^\s]+)/gi;
const HEADER_SECRET_RE = /["']?(?:authorization|api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password)["']?\s*[:=]\s*(?:"[^"]*"|'[^']*'|[^\s,;}]+)/gi;
const TOKEN_PREFIX_RE = /\b(?:(?:sk(?:-proj|-ant)?|xox[baprs]?|xapp)[-_][A-Za-z0-9._-]{8,}|(?:gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{16,})|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[0-9A-Za-z_-]{20,}|\d{6,12}:[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}\.[A-Za-z0-9._-]{4,})\b/g;
const PEM_BLOCK_RE = /-----BEGIN [A-Z0-9 ]+-----[\s\S]*?(?:-----END [A-Z0-9 ]+-----|$)/g;
const HOME_MAC_RE = /\/Users\/[^/\s"']+/g;
const HOME_LINUX_RE = /\/home\/[^/\s"']+/g;
const HOME_WIN_RE = /[A-Za-z]:\\Users\\[^\\\s"']+/g;
const TMP_PRIVATE_RE = /\/private\/tmp\/[^\s"']+/g;
const TMP_RE = /\/tmp\/[^\s"']+/g;
const VAR_FOLDERS_RE = /\/var\/folders\/[^\s"']+/g;
const TOOL_RESULTS_RE = /\/\.(?:nanobot|kohaku)\/tool-results\/[^\s"']+/g;
const MD_LINE_PREFIX_RE = /^\s{0,3}(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?)/gm;
const CJK_CHAR_RE = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]/g;
const ALNUM_CHAR_RE = /[\p{L}\p{N}]/u;
const SENTENCE_END_RE = /([。！？]+|[.!?]+(?=\s|$))/g;
const ABBREV_BEFORE_DOT_RE = /(?:^|\b)(?:e\.g|i\.e|etc|vs)$/i;
// eslint-disable-next-line no-control-regex
const CONTROL_CHAR_RE = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/;

const DANGLING_FILLER_WORDS = new Set([
  "running", "executing", "checking", "reading", "writing", "editing", "testing",
  "working", "looking", "trying", "using", "doing", "starting", "continuing",
  "finishing", "processing", "handling", "preparing", "fetching", "scanning",
  "analyzing", "inspecting", "verifying", "reviewing", "updating", "loading",
  "searching", "building", "fixing", "now", "next", "then", "currently",
  "still", "also", "just", "here", "the", "a", "an", "in", "on", "at", "to",
  "for", "of", "with", "from", "by", "via", "and", "or", "into", "onto",
]);

const TRAILING_DANGLING_CONNECTORS = new Set([
  "in", "on", "at", "to", "for", "of", "with", "from", "by", "via",
  "the", "a", "an", "and", "or", "into", "onto",
]);

function truncateMiddle(value: string, maxLength: number): string {
  if (value.length <= maxLength) return value;
  if (maxLength === 1) return value.slice(0, 1);
  const head = Math.ceil((maxLength - 1) * 0.62);
  const tail = Math.floor((maxLength - 1) * 0.38);
  if (tail <= 0) return `${value.slice(0, head)}…`;
  return `${value.slice(0, head)}…${value.slice(-tail)}`;
}

function stripMarkdownEmphasis(value: string): string {
  // Strip outer emphasis markers without clobbering underscores inside snake_case identifiers or home `~`.
  return value
    .replace(/(^|[^\p{L}\p{N}_])(?:[*_]+|~~+)/gu, "$1")
    .replace(/(?:[*_]+|~~+)(?=$|[^\p{L}\p{N}_])/gu, "");
}

function splitSentences(paragraph: string): string[] {
  const parts: string[] = [];
  let start = 0;
  SENTENCE_END_RE.lastIndex = 0;
  for (let match = SENTENCE_END_RE.exec(paragraph); match !== null; match = SENTENCE_END_RE.exec(paragraph)) {
    const token = match[0];
    const end = match.index;
    if (token === "." && ABBREV_BEFORE_DOT_RE.test(paragraph.slice(start, end))) {
      continue;
    }
    const segment = paragraph.slice(start, end).trim();
    if (segment) parts.push(segment);
    start = SENTENCE_END_RE.lastIndex;
  }
  const tail = paragraph.slice(start).trim();
  if (tail) parts.push(tail);
  return parts;
}

function stripDanglingConnectors(value: string): string {
  const words = value.split(/\s+/).filter(Boolean);
  while (
    words.length > 0
    && TRAILING_DANGLING_CONNECTORS.has(words[words.length - 1].toLowerCase().replace(/^[,;:]+|[,;:]+$/g, ""))
  ) {
    words.pop();
  }
  return words.join(" ");
}

function isMeaningfulDirection(value: string, strippedSensitive: boolean): boolean {
  if (!value || !ALNUM_CHAR_RE.test(value)) return false;
  const cjkMatches = value.match(CJK_CHAR_RE);
  if (cjkMatches && cjkMatches.length > 0) {
    const alnumCount = (value.match(/[\p{L}\p{N}]/gu) ?? []).length;
    return alnumCount >= (strippedSensitive ? 3 : 2);
  }
  const words = value
    .split(/\s+/)
    .map((word) => word.replace(/^[.,;:!?"'()[\]{}]+|[.,;:!?"'()[\]{}]+$/g, ""))
    .filter(Boolean);
  if (words.length === 0) return false;
  if (strippedSensitive) {
    if (words.length < 2) return false;
    if (words.every((word) => DANGLING_FILLER_WORDS.has(word.toLowerCase()))) return false;
  }
  return true;
}

/**
 * Sanitize an entire candidate note or plan step before sentence extraction or truncation.
 */
export function sanitizeAndExtractDirection(
  candidate: string,
  options: { isPlanStep: boolean; maxChars?: number },
): string | undefined {
  const maxChars = options.maxChars ?? DIRECTION_MAX_CHARS;
  if (typeof candidate !== "string" || maxChars < 1) return undefined;
  if (CONTROL_CHAR_RE.test(candidate)) return undefined;
  const rawLimit = options.isPlanStep ? MAX_RAW_PLAN_STEP_CHARS : MAX_RAW_NOTE_CHARS;
  if (candidate.length > rawLimit || !candidate.trim()) return undefined;

  let text = candidate.replace(THINK_BLOCK_RE, " ");
  if (UNCLOSED_THINK_RE.test(text)) return undefined;
  text = text.replace(ORPHAN_CLOSE_THINK_RE, " ");

  if (((text.match(FENCE_BACKTICK_RE) ?? []).length % 2) !== 0) return undefined;
  if (((text.match(FENCE_TILDE_RE) ?? []).length % 2) !== 0) return undefined;

  let strippedSensitive = false;
  const omit = (pattern: RegExp, source: string, replacement = " "): string => {
    let changed = false;
    const updated = source.replace(pattern, (...args) => {
      changed = true;
      if (replacement === "$1 ") {
        return `${String(args[1] ?? "")} `;
      }
      return replacement;
    });
    if (changed) strippedSensitive = true;
    return updated;
  };

  text = omit(FENCE_BACKTICK_BLOCK_RE, text);
  text = omit(FENCE_TILDE_BLOCK_RE, text);

  const singleBackticks = text.match(/`/g)?.length ?? 0;
  if (singleBackticks % 2 !== 0) return undefined;
  text = omit(INLINE_CODE_RE, text);
  text = omit(SHELL_PROMPT_LINE_RE, text);
  text = omit(PEM_BLOCK_RE, text);
  text = omit(IMAGE_MD_RE, text);
  text = text.replace(LINK_MD_RE, "$1");
  text = omit(URL_RE, text);
  text = omit(BEARER_BASIC_RE, text);
  text = omit(QUERY_SECRET_RE, text);
  text = omit(CLI_SECRET_FLAG_RE, text);
  text = omit(ENV_SECRET_RE, text, "$1 ");
  text = omit(HEADER_SECRET_RE, text);
  text = omit(TOKEN_PREFIX_RE, text);

  text = text
    .replace(HOME_MAC_RE, "~")
    .replace(HOME_LINUX_RE, "~")
    .replace(HOME_WIN_RE, "~")
    .replace(TMP_PRIVATE_RE, "/tmp/…")
    .replace(TMP_RE, "/tmp/…")
    .replace(VAR_FOLDERS_RE, "/var/folders/…")
    .replace(TOOL_RESULTS_RE, "/.kohaku/tool-results/…");

  text = stripMarkdownEmphasis(text.replace(MD_LINE_PREFIX_RE, "")).trim();
  if (!text) return undefined;

  let extracted: string | undefined;
  if (options.isPlanStep) {
    extracted = text.replace(/\s+/g, " ").trim();
  } else {
    const paragraphs = text
      .split(/\n\s*\n/)
      .map((part) => part.replace(/\s+/g, " ").trim())
      .filter(Boolean);
    const paragraph = paragraphs.pop();
    if (!paragraph) return undefined;
    const sentences = splitSentences(paragraph);
    extracted = sentences.pop();
  }

  if (!extracted) return undefined;
  extracted = extracted.replace(/[\s:：.。]+$/u, "").trim();
  while (extracted.endsWith("…") && !extracted.endsWith("/…")) {
    extracted = extracted.slice(0, -1).trimEnd();
  }
  extracted = extracted.replace(/[\s:：.。]+$/u, "").trim();
  if (
    extracted.length >= 2
    && extracted[0] === extracted[extracted.length - 1]
    && (extracted[0] === "'" || extracted[0] === '"')
  ) {
    extracted = extracted.slice(1, -1).trim();
  }
  if (strippedSensitive) {
    extracted = stripDanglingConnectors(extracted);
  }
  if (!isMeaningfulDirection(extracted, strippedSensitive)) return undefined;
  return truncateMiddle(extracted, maxChars);
}

/**
 * Where the running turn is headed, in the agent's own words.
 *
 * The in-progress plan step when a plan exists, otherwise the last sentence of
 * the agent's latest finished progress note. The individual step running now is
 * left to the activity rows below the header.
 */
export function describeWorkingDirection(
  messages: UIMessage[],
  plan?: readonly GoalPlanStep[] | null,
): string | undefined {
  const planStep = plan?.find((item) => item.status === "in_progress")?.step;
  if (planStep) {
    const safePlan = sanitizeAndExtractDirection(planStep, { isPlanStep: true });
    if (safePlan) return safePlan;
  }
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message.activityKind !== "model" || message.isStreaming) continue;
    if (!message.content.trim()) continue;
    return lastSentence(message.content);
  }
  return undefined;
}

/**
 * The note's last sentence. The app prompt asks the agent to end a progress note
 * with its direction, so a longer note that first reports findings still works.
 */
export function lastSentence(markdown: string): string | undefined {
  return sanitizeAndExtractDirection(markdown, { isPlanStep: false });
}
