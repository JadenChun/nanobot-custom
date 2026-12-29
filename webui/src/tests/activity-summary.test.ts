import { describe, expect, it } from "vitest";

import { summarizeActivityCluster } from "@/components/thread/activity/activity-summary";
import type { UIMessage } from "@/lib/types";

function trace(id: string, lines: string[], overrides: Partial<UIMessage> = {}): UIMessage {
  return {
    id,
    role: "tool",
    kind: "trace",
    content: lines[0] ?? "",
    traces: lines,
    createdAt: 1,
    ...overrides,
  };
}

describe("summarizeActivityCluster", () => {
  it("returns the full shell summary when a single command has one", () => {
    expect(
      summarizeActivityCluster({
        messages: [
          trace("t1", ['exec({"command":"python3 script.py","summary":"Add sidebar.media and mediaLibrary keys to all 10 locales"})']),
        ],
        fileEditsCount: 0,
        cliRunsCount: 0,
        mcpRuns: [],
        reasoningSteps: 0,
      }),
    ).toBe("Ran add sidebar.media and mediaLibrary keys to all 10 locales");
  });

  it("uses toolEvents arguments when trace line omits summary", () => {
    expect(
      summarizeActivityCluster({
        messages: [
          trace("t1", ['exec({"command":"ls"})'], {
            toolEvents: [{
              phase: "end",
              call_id: "c1",
              name: "exec",
              arguments: { command: "ls", summary: "List workspace files" },
            }],
          }),
        ],
        fileEditsCount: 0,
        cliRunsCount: 0,
        mcpRuns: [],
        reasoningSteps: 0,
      }),
    ).toBe("Ran list workspace files");
  });

  it("summarizes mixed work batches with accurate pluralization and no edit double-counting", () => {
    expect(
      summarizeActivityCluster({
        messages: [
          trace("t1", [
            'read_file({"path":"a.ts"})',
            'grep({"pattern":"foo"})',
            'exec({"command":"npm test"})',
            'exec({"command":"npm run lint"})',
            'edit_file({"path":"a.ts"})',
            'edit_file({"path":"b.ts"})',
          ]),
        ],
        fileEditsCount: 2,
        cliRunsCount: 0,
        mcpRuns: [],
        reasoningSteps: 1,
      }),
    ).toBe("Explored files, ran commands, edited files");

    expect(
      summarizeActivityCluster({
        messages: [
          trace("t1", [
            'read_file({"path":"a.ts"})',
            'exec({"command":"npm test"})',
            'edit_file({"path":"a.ts"})',
          ]),
        ],
        fileEditsCount: 1,
        cliRunsCount: 0,
        mcpRuns: [],
        reasoningSteps: 0,
      }),
    ).toBe("Explored file, ran command, edited file");
  });

  it("counts file edit trace lines when fileEditsCount is 0", () => {
    expect(
      summarizeActivityCluster({
        messages: [trace("t1", ['edit_file({"path":"a.ts"})'])],
        fileEditsCount: 0,
        cliRunsCount: 0,
        mcpRuns: [],
        reasoningSteps: 0,
      }),
    ).toBe("Edited file");
  });

  it("names a single MCP run and includes web searches", () => {
    expect(
      summarizeActivityCluster({
        messages: [],
        fileEditsCount: 0,
        cliRunsCount: 0,
        mcpRuns: [{ displayName: "ComfyUI" }],
        reasoningSteps: 0,
      }),
    ).toBe("Used ComfyUI");

    expect(
      summarizeActivityCluster({
        messages: [trace("t1", ['web_search({"query":"vitest"})'])],
        fileEditsCount: 0,
        cliRunsCount: 0,
        mcpRuns: [],
        reasoningSteps: 0,
      }),
    ).toBe("Searched the web");
  });

  it("returns null for empty or reasoning-only folds", () => {
    expect(
      summarizeActivityCluster({
        messages: [],
        fileEditsCount: 0,
        cliRunsCount: 0,
        mcpRuns: [],
        reasoningSteps: 1,
      }),
    ).toBeNull();
  });
});
