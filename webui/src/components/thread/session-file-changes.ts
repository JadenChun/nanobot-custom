import type { UIFileDiff, UIFileEdit, UIMessage } from "@/lib/types";

/** One completed edit call, kept so the Changes tab can show each diff on its own. */
export interface SessionFileEdit {
  callId: string;
  /** Row that carried the edit; may be replaced when the saved copy supersedes the live one. */
  messageId: string;
  /** Stable across live and saved copies; the preferred handle for jumping to the turn. */
  turnId?: string;
  /** Whole-session position of the turn, kept so an unloaded turn can still be found. */
  turnOrdinal?: number;
  createdAt: number;
  added: number;
  deleted: number;
  diff?: UIFileDiff;
  binary: boolean;
  removed: boolean;
}

export interface SessionFileChange {
  /** Normalized path used to merge repeated edits of one file. */
  key: string;
  /** Path as reported by the edit tool (usually workspace-relative). */
  path: string;
  /** Path suitable for the file preview panel. */
  previewPath: string;
  added: number;
  deleted: number;
  /** Completed edit calls that touched this file, oldest first. */
  edits: SessionFileEdit[];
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
  messageId: string;
  turnId?: string;
  turnOrdinal?: number;
  edit: Pick<
    UIFileEdit,
    "call_id" | "path" | "absolute_path" | "added" | "deleted" | "operation" | "binary" | "diff"
  >;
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
  // Only user rows carry the whole-session ordinal; remember it for the turn's edits.
  const turnOrdinals = new Map<string, number>();
  for (const message of messages) {
    if (message.role === "user" && message.turnId && message.turnOrdinal !== undefined) {
      turnOrdinals.set(message.turnId, message.turnOrdinal);
    }
  }
  for (const message of messages) {
    for (const edit of message.fileEdits ?? []) {
      if (edit.status !== "done" || edit.pending || !edit.path) continue;
      const key = editCallKey(edit);
      const { call_id, path, absolute_path, added, deleted, operation, binary, diff } = edit;
      const turnOrdinal = (message.turnId ? turnOrdinals.get(message.turnId) : undefined)
        ?? records.get(key)?.turnOrdinal;
      records.delete(key);
      records.set(key, {
        createdAt: message.createdAt,
        messageId: message.id,
        turnId: message.turnId,
        turnOrdinal,
        edit: { call_id, path, absolute_path, added, deleted, operation, binary, diff },
      });
    }
  }

  const byFile = new Map<string, SessionFileChange>();
  const ordered = [...records.values()].sort((a, b) => a.createdAt - b.createdAt);
  for (const { edit, createdAt, messageId, turnId, turnOrdinal } of ordered) {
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
      edits: [
        ...(existing?.edits ?? []),
        {
          callId: edit.call_id,
          messageId,
          turnId,
          turnOrdinal,
          createdAt,
          added: binary ? 0 : edit.added,
          deleted: binary ? 0 : edit.deleted,
          diff: edit.diff,
          binary,
          removed: edit.operation === "delete",
        },
      ],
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
