import { render, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ThreadMessages } from "@/components/thread/ThreadMessages";
import type { UIMessage } from "@/lib/types";

const CHROME_LINUX_UA =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36";
const WEBKITGTK_UA =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";

describe("history word reveal", () => {
  // happy-dom reports a Linux AppleWebKit agent on Linux hosts; pin one so the
  // result does not depend on where the suite runs.
  let userAgent = CHROME_LINUX_UA;
  beforeEach(() => {
    userAgent = CHROME_LINUX_UA;
    vi.spyOn(navigator, "userAgent", "get").mockImplementation(() => userAgent);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("animates only the latest completed assistant body and stops when it changes", async () => {
    const messages: UIMessage[] = [
      { id: "user", role: "user", content: "Question", createdAt: 1 },
      {
        id: "older", role: "assistant", content: "Earlier answer", turnId: "older-turn", createdAt: 2,
      },
      {
        id: "latest", role: "assistant", content: "Latest answer", turnId: "latest-turn", createdAt: 3,
      },
    ];
    const { container, rerender } = render(
      <ThreadMessages messages={messages} revealLatestHistoryMessage />,
    );

    await waitFor(() => {
      expect(container.querySelectorAll(".markdown-content")).toHaveLength(2);
    });
    const bodies = container.querySelectorAll(".markdown-content");
    expect(bodies[0].querySelector("[data-sd-animate]")).not.toBeInTheDocument();
    expect(bodies[1].querySelectorAll("[data-sd-animate]").length).toBeGreaterThan(0);

    rerender(
      <ThreadMessages
        messages={messages.map((message) => message.id === "latest"
          ? { ...message, content: "Updated answer" }
          : message)}
        revealLatestHistoryMessage
      />,
    );

    await waitFor(() => {
      expect(container).toHaveTextContent("Updated answer");
      expect(container.querySelectorAll(".markdown-content [data-sd-animate]")).toHaveLength(0);
    });
  });

  it("shows the reply without per-word animation on Linux WebKitGTK", async () => {
    userAgent = WEBKITGTK_UA;
    const messages: UIMessage[] = [
      { id: "user", role: "user", content: "Question", createdAt: 1 },
      {
        id: "latest", role: "assistant", content: "Latest answer", turnId: "latest-turn", createdAt: 2,
      },
    ];
    const { container } = render(
      <ThreadMessages messages={messages} revealLatestHistoryMessage />,
    );

    await waitFor(() => {
      expect(container.querySelector(".markdown-content")).toHaveTextContent("Latest answer");
    });
    expect(container.querySelectorAll(".markdown-content [data-sd-animate]")).toHaveLength(0);
  });
});
