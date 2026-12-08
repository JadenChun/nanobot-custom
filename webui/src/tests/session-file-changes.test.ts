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
    });
    expect(summary.files[0].edits.map((item) => [item.callId, item.messageId, item.added, item.deleted]))
      .toEqual([["a", "m1", 3, 1], ["c", "m3", 4, 2]]);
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

  it("keeps every edit's diff, turn id and removal state in chronological order", () => {
    const diffA = { format: "unified", text: "@@ -1 +1 @@\n-a\n+b\n" };
    const diffC = { format: "unified", text: "@@ -2 +2 @@\n-c\n+d\n", truncated: true };
    const summary = summarizeSessionFileChanges([
      { ...trace("m1", [edit({ call_id: "a", added: 1, deleted: 1, diff: diffA })]), turnId: "t1", createdAt: 10 },
      { ...trace("m2", [edit({ call_id: "c", added: 1, deleted: 1, diff: diffC })]), turnId: "t2", createdAt: 20 },
      { ...trace("m3", [edit({ call_id: "d", operation: "delete", deleted: 5 })]), turnId: "t3", createdAt: 30 },
    ]);

    const [file] = summary.files;
    expect(file.edits.map((item) => [item.callId, item.turnId, item.removed])).toEqual([
      ["a", "t1", false],
      ["c", "t2", false],
      ["d", "t3", true],
    ]);
    expect(file.edits[0].diff).toBe(diffA);
    expect(file.edits[1].diff?.truncated).toBe(true);
    expect(file.edits[2].diff).toBeUndefined();
    expect(file.removed).toBe(true);
  });

  it("retains completed edits with their diffs across a history refresh that no longer lists them", () => {
    const diff = { format: "unified", text: "@@ -1 +1 @@\n-a\n+b\n" };
    const first = summarizeSessionFileChanges([
      { ...trace("m1", [edit({ call_id: "a", added: 1, deleted: 1, diff })]), turnId: "t1", createdAt: 10 },
    ]);
    const refreshed = summarizeSessionFileChanges([], first.records);

    expect(refreshed.files).toHaveLength(1);
    expect(refreshed.files[0].edits[0]).toMatchObject({ callId: "a", turnId: "t1", messageId: "m1" });
    expect(refreshed.files[0].edits[0].diff).toBe(diff);
  });

  it("counts a live and a saved copy of one call once and keeps the saved copy's identity", () => {
    const summary = summarizeSessionFileChanges([
      { ...trace("live-1", [edit({ call_id: "a", added: 2 })]), turnId: "t1", createdAt: 10 },
      { ...trace("saved-1", [edit({ call_id: "a", added: 2 })]), turnId: "t1", createdAt: 11 },
    ]);
    expect(summary.files[0].edits).toHaveLength(1);
    expect(summary.files[0].edits[0].messageId).toBe("saved-1");
    expect(summary.added).toBe(2);
  });

  it("remembers the turn ordinal from the user row, including after that row leaves the window", () => {
    const user: UIMessage = {
      id: "u1", role: "user", content: "go", createdAt: 5, turnId: "t1", turnOrdinal: 7,
    };
    const first = summarizeSessionFileChanges([
      user,
      { ...trace("m1", [edit({ call_id: "a", added: 1 })]), turnId: "t1", createdAt: 10 },
    ]);
    expect(first.files[0].edits[0].turnOrdinal).toBe(7);

    // The next refresh only carries the trace row; the ordinal must survive.
    const refreshed = summarizeSessionFileChanges(
      [{ ...trace("m1", [edit({ call_id: "a", added: 1 })]), turnId: "t1", createdAt: 10 }],
      first.records,
    );
    expect(refreshed.files[0].edits[0].turnOrdinal).toBe(7);
  });
});
