import { formatToolCallTrace, canonicalToolTrace } from "@/lib/tool-traces";
import type { ToolProgressEvent, UIMessage } from "@/lib/types";

import { safeActivityDetail } from "./activity-text";
import { traceLinesForMessage } from "./trace-activity-model";

const EXPLORED_TOOLS = new Set([
  "read",
  "read_file",
  "read_text_file",
  "grep",
  "rg",
  "ripgrep",
  "search_code",
  "search_content",
  "search_files_content",
  "find_text",
  "find",
  "find_file",
  "find_files",
  "glob",
  "search_files",
  "list_dir",
  "list_directory",
  "list_files",
  "ls",
  "web_fetch",
  "memory_search",
  "search_memory",
  "recall_memory",
]);

const WEB_SEARCH_TOOLS = new Set(["web_search", "x_search"]);

const SHELL_TOOLS = new Set([
  "exec",
  "exec_command",
  "execute_command",
  "run_command",
  "run_shell",
  "shell",
  "terminal",
  "bash",
  "sh",
  "exec_session",
  "write_stdin",
  "list_exec_sessions",
]);

const FILE_EDIT_TOOLS = new Set(["write_file", "edit_file", "apply_patch"]);
const CLI_RUN_TOOLS = new Set(["run_cli_app", "cli_anything_run"]);
const MCP_TOOL_NAME_RE = /^mcp_([a-z0-9_-]+?)_(.+)$/i;

export interface ActivityClusterSummaryInput {
  messages: UIMessage[];
  fileEditsCount: number;
  cliRunsCount: number;
  mcpRuns: Array<{ displayName: string }>;
  reasoningSteps: number;
}

/**
 * Produce a concise, human-readable summary label for a collapsed work batch
 * between progress updates (e.g. "Explored files, ran commands, edited files"
 * or "Ran add sidebar.media and mediaLibrary keys to all 10 locales").
 *
 * Returns null when there are no meaningful clauses so callers can fall back
 * to their localized default label.
 */
export function summarizeActivityCluster({
  messages,
  fileEditsCount,
  cliRunsCount,
  mcpRuns,
}: ActivityClusterSummaryInput): string | null {
  let explored = 0;
  let webSearches = 0;
  let commands = cliRunsCount;
  let edits = fileEditsCount;
  let other = mcpRuns.length;

  let singleShellSummary: string | null = null;
  let shellTraceCount = 0;

  for (const message of messages) {
    if (message.kind !== "trace") continue;
    const argsByTraceKey = toolArgsByTraceKey(message.toolEvents ?? []);
    for (const line of traceLinesForMessage(message)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const fnMatch = /^([a-zA-Z0-9_.-]+)\((.*)\)$/.exec(trimmed);
      if (!fnMatch) {
        other += 1;
        continue;
      }
      const rawName = fnMatch[1];
      const name = rawName.toLowerCase().split(".").pop() || rawName.toLowerCase();
      if (CLI_RUN_TOOLS.has(name) || MCP_TOOL_NAME_RE.test(rawName)) {
        continue;
      }
      if (FILE_EDIT_TOOLS.has(name)) {
        // Avoid double-counting file edits already tracked in fileEdits.
        if (fileEditsCount === 0) edits += 1;
        continue;
      }
      if (EXPLORED_TOOLS.has(name)) {
        explored += 1;
        continue;
      }
      if (WEB_SEARCH_TOOLS.has(name)) {
        webSearches += 1;
        continue;
      }
      if (SHELL_TOOLS.has(name)) {
        commands += 1;
        shellTraceCount += 1;
        if (name !== "exec_session" && name !== "write_stdin" && name !== "list_exec_sessions") {
          const toolArgs = argsByTraceKey.get(canonicalToolTrace(line))
            ?? singleShellEventArgs(message.toolEvents ?? []);
          singleShellSummary = extractShellSummary(fnMatch[2] ?? "", toolArgs);
        }
        continue;
      }
      other += 1;
    }
  }

  // Single shell command with an explicit summary/description gets its full phrase.
  if (
    shellTraceCount === 1
    && commands === 1
    && explored === 0
    && webSearches === 0
    && edits === 0
    && other === 0
    && singleShellSummary
  ) {
    return `Ran ${singleShellSummary}`;
  }

  const clauses: string[] = [];
  if (explored > 0) {
    clauses.push(explored === 1 ? "explored file" : "explored files");
  }
  if (webSearches > 0) {
    clauses.push("searched the web");
  }
  if (commands > 0) {
    clauses.push(commands === 1 ? "ran command" : "ran commands");
  }
  if (edits > 0) {
    clauses.push(edits === 1 ? "edited file" : "edited files");
  }
  if (other > 0) {
    if (mcpRuns.length === 1 && other === 1) {
      clauses.push(`used ${mcpRuns[0]!.displayName}`);
    } else {
      clauses.push(other === 1 ? "ran tool" : "ran tools");
    }
  }

  if (clauses.length === 0) return null;
  const joined = clauses.join(", ");
  return joined[0]!.toUpperCase() + joined.slice(1);
}

function toolArgsByTraceKey(events: ToolProgressEvent[]): Map<string, unknown> {
  const map = new Map<string, unknown>();
  for (const event of events) {
    if (event.arguments === undefined) continue;
    const line = formatToolCallTrace(event);
    if (!line) continue;
    const key = canonicalToolTrace(line);
    if (!map.has(key)) {
      map.set(key, parseArgs(event.arguments));
    }
  }
  return map;
}

function singleShellEventArgs(events: ToolProgressEvent[]): unknown {
  const seen = new Set<string>();
  const matches: unknown[] = [];
  for (const event of events) {
    const rawName = typeof event.name === "string" ? event.name : "";
    const name = rawName.toLowerCase().split(".").pop() || rawName.toLowerCase();
    if (!SHELL_TOOLS.has(name) || event.arguments === undefined) continue;
    const key = event.call_id || canonicalToolTrace(formatToolCallTrace(event) ?? "");
    if (key && seen.has(key)) continue;
    if (key) seen.add(key);
    matches.push(parseArgs(event.arguments));
  }
  return matches.length === 1 ? matches[0] : undefined;
}

function parseArgs(raw: unknown): unknown {
  if (typeof raw !== "string") return raw;
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  try {
    return JSON.parse(trimmed);
  } catch {
    return undefined;
  }
}

function extractShellSummary(rawArgs: string, toolArgs: unknown): string | null {
  const fromTool = summaryFromRecord(toolArgs);
  const fromTrace = rawArgs.trim() ? summaryFromRecord(parseArgs(rawArgs)) : "";
  const candidate = fromTool || fromTrace;
  if (!candidate) return null;
  const cleaned = safeActivityDetail(candidate, 84).trim().replace(/\.+$/, "");
  if (!cleaned) return null;
  const firstWord = cleaned.split(/\s+/, 1)[0] ?? "";
  if (/^[A-Z][a-z]+$/.test(firstWord)) {
    return cleaned[0]!.toLowerCase() + cleaned.slice(1);
  }
  return cleaned;
}

function summaryFromRecord(value: unknown): string {
  if (!value || typeof value !== "object" || Array.isArray(value)) return "";
  const record = value as Record<string, unknown>;
  for (const key of ["description", "summary"]) {
    const field = record[key];
    if (typeof field === "string" && field.trim()) return field.trim();
  }
  return "";
}
