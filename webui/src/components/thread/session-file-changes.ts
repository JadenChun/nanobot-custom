import type { UIFileEdit, UIMessage } from "@/lib/types";

export interface SessionFileChange {
  /** Normalized path used to merge repeated edits of one file. */
  key: string;
  /** Path as reported by the edit tool (usually workspace-relative). */
  path: string;
  /** Path suitable for the file preview panel. */
  previewPath: string;
  added: number;
  deleted: number;
  /** Number of completed edit calls that touched this file. */
  edits: number;
  /** True when the most recent edit removed the file. */
  removed: boolean;
  binary: boolean;
}

export interface SessionFileChangeSummary {
  files: SessionFileChange[];
  added: number;
  deleted: number;
}

function editCallKey(edit: UIFileEdit): string {
  if (edit.call_id && edit.path) return `${edit.call_id}|${edit.tool}|${edit.path}`;
  if (edit.call_id) return `${edit.call_id}|${edit.tool}`;
  return `${edit.tool}|${edit.path}`;
}

function normalizePath(path: string): string {
  return path.replace(/\\/g, "/");
}

/**
 * Collapse every completed file edit in the loaded transcript into one row per
 * file, most recently edited first. Lifecycle events for the same tool call are
 * deduplicated so a start/end pair counts once.
 */
export function summarizeSessionFileChanges(messages: readonly UIMessage[]): SessionFileChangeSummary {
  const latestByCall = new Map<string, UIFileEdit>();
  for (const message of messages) {
    for (const edit of message.fileEdits ?? []) {
      const key = editCallKey(edit);
      // Re-insert so iteration order follows the latest event for each call.
      latestByCall.delete(key);
      latestByCall.set(key, edit);
    }
  }

  const byFile = new Map<string, SessionFileChange>();
  for (const edit of latestByCall.values()) {
    if (edit.status !== "done" || edit.pending || !edit.path) continue;
    const previewPath = edit.absolute_path || edit.path;
    const key = normalizePath(previewPath);
    const binary = !!edit.binary;
    const existing = byFile.get(key);
    const next: SessionFileChange = {
      key,
      path: edit.path,
      previewPath,
      added: (existing?.added ?? 0) + (binary ? 0 : edit.added),
      deleted: (existing?.deleted ?? 0) + (binary ? 0 : edit.deleted),
      edits: (existing?.edits ?? 0) + 1,
      removed: edit.operation === "delete",
      binary: binary || !!existing?.binary,
    };
    // Move to the end so the most recently edited file sorts last, then reverse.
    byFile.delete(key);
    byFile.set(key, next);
  }

  const files = [...byFile.values()].reverse();
  return {
    files,
    added: files.reduce((sum, file) => sum + file.added, 0),
    deleted: files.reduce((sum, file) => sum + file.deleted, 0),
  };
}
