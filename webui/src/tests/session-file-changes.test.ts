import { describe, expect, it } from "vitest";

import { summarizeSessionFileChanges } from "@/components/thread/session-file-changes";
import type { UIFileEdit, UIMessage } from "@/lib/types";

function edit(overrides: Partial<UIFileEdit>): UIFileEdit {
  return {
    call_id: "call-1",
    tool: "edit_file",
    path: "src/app.ts",
    absolute_path: "/repo/src/app.ts",
    added: 0,
    deleted: 0,
    status: "done",
    ...overrides,
  };
}

function trace(id: string, fileEdits: UIFileEdit[]): UIMessage {
  return { id, role: "tool", kind: "trace", content: "", createdAt: 0, fileEdits };
}

describe("summarizeSessionFileChanges", () => {
  it("merges edits per file, counts each call once, and lists recent files first", () => {
    const summary = summarizeSessionFileChanges([
      trace("m1", [
        edit({ call_id: "a", status: "editing", added: 99 }),
        edit({ call_id: "a", added: 3, deleted: 1 }),
      ]),
      trace("m2", [edit({ call_id: "b", path: "README.md", absolute_path: "/repo/README.md", added: 2 })]),
      // Same file as call "a", edited again later.
      trace("m3", [edit({ call_id: "c", added: 4, deleted: 2 })]),
    ]);

    expect(summary.files.map((file) => file.path)).toEqual(["src/app.ts", "README.md"]);
    expect(summary.files[0]).toMatchObject({
      previewPath: "/repo/src/app.ts",
      added: 7,
      deleted: 3,
      edits: 2,
    });
    expect(summary.added).toBe(9);
    expect(summary.deleted).toBe(3);
  });

  it("skips failed, pending, and in-progress edits and marks deletions", () => {
    const summary = summarizeSessionFileChanges([
      trace("m1", [
        edit({ call_id: "a", status: "error", added: 5 }),
        edit({ call_id: "b", path: "", pending: true }),
        edit({ call_id: "c", path: "src/wip.ts", status: "editing", added: 1 }),
        edit({ call_id: "d", path: "old.txt", absolute_path: undefined, operation: "delete", deleted: 4 }),
        edit({ call_id: "e", path: "logo.png", absolute_path: undefined, binary: true, added: 10 }),
      ]),
    ]);

    expect(summary.files.map((file) => [file.path, file.removed, file.binary])).toEqual([
      ["logo.png", false, true],
      ["old.txt", true, false],
    ]);
    expect(summary.files[0].added).toBe(0);
    expect(summary.files[1].previewPath).toBe("old.txt");
  });
});
