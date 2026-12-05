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

interface RecordedFileEdit {
  createdAt: number;
  edit: Pick<UIFileEdit, "path" | "absolute_path" | "added" | "deleted" | "operation" | "binary">;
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
 * file, most recently edited first. Keep completed edits across an incomplete
 * history refresh and count the live and saved copies of each call once.
 */
export function summarizeSessionFileChanges(
  messages: readonly UIMessage[],
  retained?: ReadonlyMap<string, RecordedFileEdit>,
): SessionFileChangeSummary & { records: ReadonlyMap<string, RecordedFileEdit> } {
  const records = new Map(retained);
  for (const message of messages) {
    for (const edit of message.fileEdits ?? []) {
      if (edit.status !== "done" || edit.pending || !edit.path) continue;
      const key = editCallKey(edit);
      const { path, absolute_path, added, deleted, operation, binary } = edit;
      records.delete(key);
      records.set(key, {
        createdAt: message.createdAt,
        edit: { path, absolute_path, added, deleted, operation, binary },
      });
    }
  }

  const byFile = new Map<string, SessionFileChange>();
  const ordered = [...records.values()].sort((a, b) => a.createdAt - b.createdAt);
  for (const { edit } of ordered) {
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
    records,
  };
}
