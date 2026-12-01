import { describe, expect, it } from "vitest";

import { sessionLink, sessionMarkdownLink } from "@/lib/session-link";

describe("session links", () => {
  it("wraps the raw session key in a kohaku:// link", () => {
    expect(sessionLink("websocket:5ffa6384-b5e3-43b4-a368-32336a5f36ef")).toBe(
      "kohaku://session/websocket:5ffa6384-b5e3-43b4-a368-32336a5f36ef",
    );
  });

  it("encodes characters that would break a URL but keeps colons readable", () => {
    expect(sessionLink("cli:my chat (1)")).toBe("kohaku://session/cli:my%20chat%20%281%29");
  });

  it("titles the markdown link with the chat title", () => {
    expect(sessionMarkdownLink("websocket:abc", "Review issue 1553")).toBe(
      "[Review issue 1553](kohaku://session/websocket:abc)",
    );
  });

  it("escapes brackets and flattens whitespace in the title", () => {
    expect(sessionMarkdownLink("websocket:abc", "  Fix [bug]\n now ")).toBe(
      "[Fix \\[bug\\] now](kohaku://session/websocket:abc)",
    );
  });

  it("falls back to the bare link when there is no title", () => {
    expect(sessionMarkdownLink("websocket:abc", "  ")).toBe("kohaku://session/websocket:abc");
  });
});
