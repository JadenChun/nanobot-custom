import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MediaLibraryView } from "@/components/media/MediaLibraryView";
import { setAppLanguage } from "@/i18n";
import {
  createMobileRuntime,
  installMobileRuntime,
  resetMobileRuntime,
  type MobileTransport,
} from "@/lib/mobile-runtime";
import type { ChatSummary, SessionGeneratedAssetsPayload } from "@/lib/types";

function jsonResponse(payload: SessionGeneratedAssetsPayload): Response {
  return {
    ok: true,
    headers: new Headers({ "content-type": "application/json" }),
    json: async () => payload,
  } as Response;
}

function makeAsset(
  id: string,
  name: string,
  overrides: { kind?: "image" | "video"; mime?: string; createdAt?: number } = {},
) {
  return {
    id,
    kind: overrides.kind ?? ("image" as const),
    mime: overrides.mime ?? "image/png",
    name,
    url: `/api/media/sig/${id}`,
    path: `/home/test/media/generated/${name}`,
    bytes: 123,
    createdAt: overrides.createdAt ?? Date.now(),
  };
}

const sessions: ChatSummary[] = [
  {
    key: "websocket:chat-1",
    chatId: "chat-1",
    title: "Beacon design",
    updatedAt: Date.now(),
    preview: "",
    messageCount: 2,
  },
  {
    key: "websocket:chat-2",
    chatId: "chat-2",
    title: "Launch trailer",
    updatedAt: Date.now() - 86_400_000,
    preview: "",
    messageCount: 4,
  },
];

function makeMixedPayload(): SessionGeneratedAssetsPayload {
  const now = Date.now();
  const yesterday = now - 24 * 60 * 60 * 1000;
  const older = new Date(2025, 4, 15, 12, 0, 0).getTime();
  return {
    schemaVersion: 1,
    sessionKey: "",
    total: 3,
    next: null,
    groups: [
      {
        id: "g-1",
        sessionKey: "websocket:chat-1",
        turnId: "t1",
        toolCallId: "c1",
        toolName: "mcp_comfy_generate_image",
        sequence: 1,
        startedAt: now,
        arguments: {},
        artifacts: [makeAsset("img-today", "lighthouse.png", { createdAt: now })],
      },
      {
        id: "g-2",
        sessionKey: "websocket:chat-2",
        turnId: "t2",
        toolCallId: "c2",
        toolName: "mcp_comfy_generate_video",
        sequence: 1,
        startedAt: yesterday,
        arguments: {},
        artifacts: [makeAsset("vid-yesterday", "teaser.mp4", { kind: "video", mime: "video/mp4", createdAt: yesterday })],
      },
      {
        id: "g-3",
        sessionKey: "websocket:chat-1",
        turnId: "t3",
        toolCallId: "c3",
        toolName: "mcp_comfy_generate_image",
        sequence: 1,
        startedAt: older,
        arguments: {},
        artifacts: [makeAsset("img-older", "archive.png", { createdAt: older })],
      },
    ],
  };
}

function showFrame(video: Element) {
  Object.defineProperties(video, { videoWidth: { value: 320 }, videoHeight: { value: 180 } });
  fireEvent.loadedData(video);
}

describe("MediaLibraryView", () => {
  beforeEach(async () => {
    await setAppLanguage("en");
  });

  afterEach(() => {
    resetMobileRuntime();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("stays idle when inactive and fetches the global library when active", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(makeMixedPayload()));
    vi.stubGlobal("fetch", fetchMock);

    const { rerender } = render(
      <MediaLibraryView
        active={false}
        token="tok"
        sessions={sessions}
        onOpenChat={vi.fn()}
      />,
    );
    expect(fetchMock).not.toHaveBeenCalled();

    rerender(
      <MediaLibraryView
        active
        token="tok"
        sessions={sessions}
        onOpenChat={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/api/generated-assets?limit=50"),
        expect.objectContaining({ headers: { Authorization: "Bearer tok" } }),
      );
    });
    expect(await screen.findAllByTestId("media-library-tile")).toHaveLength(3);
  });

  it("groups media by date newest first and filters by Images and Videos", async () => {
    const user = userEvent.setup();
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(makeMixedPayload())));

    render(
      <MediaLibraryView
        active
        token="tok"
        sessions={sessions}
        onOpenChat={vi.fn()}
      />,
    );

    expect(await screen.findByRole("region", { name: "Today" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Yesterday" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: /May 15, 2025/ })).toBeInTheDocument();
    expect(screen.getByText("3 items")).toBeInTheDocument();

    const groups = screen.getByTestId("media-library-groups");
    const headings = within(groups).getAllByRole("heading", { level: 2 }).map((h) => h.textContent);
    expect(headings[0]).toBe("Today");
    expect(headings[1]).toBe("Yesterday");
    expect(headings[2]).toMatch(/2025/);

    await user.click(screen.getByRole("button", { name: "Videos" }));
    expect(screen.getAllByTestId("media-library-tile")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Open teaser.mp4" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Images" }));
    expect(screen.getAllByTestId("media-library-tile")).toHaveLength(2);
    expect(screen.queryByRole("button", { name: "Open teaser.mp4" })).not.toBeInTheDocument();
  });

  it("shows empty filtered state when no loaded items match the filter", async () => {
    const user = userEvent.setup();
    const onlyImages: SessionGeneratedAssetsPayload = {
      schemaVersion: 1,
      sessionKey: "",
      total: 1,
      next: null,
      groups: [{
        id: "g-1",
        sessionKey: "websocket:chat-1",
        turnId: "t1",
        toolCallId: "c1",
        toolName: "mcp_comfy_generate_image",
        sequence: 1,
        startedAt: Date.now(),
        arguments: {},
        artifacts: [makeAsset("img-1", "solo.png")],
      }],
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(onlyImages)));

    render(
      <MediaLibraryView
        active
        token="tok"
        sessions={sessions}
        onOpenChat={vi.fn()}
      />,
    );

    expect(await screen.findByTestId("media-library-tile")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Videos" }));
    expect(screen.getByText("No matching media loaded yet.")).toBeInTheDocument();
  });

  it("opens the lightbox and supports Open chat, Copy media link, and Copy path", async () => {
    const user = userEvent.setup();
    const onOpenChat = vi.fn();
    const writeText = vi.fn(async () => {});
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(makeMixedPayload())));

    render(
      <MediaLibraryView
        active
        token="tok"
        sessions={sessions}
        titleOverrides={{ "websocket:chat-1": "Renamed beacon" }}
        onOpenChat={onOpenChat}
      />,
    );

    expect(await screen.findAllByText("Renamed beacon")).toHaveLength(2);

    await user.click(screen.getByRole("button", { name: "Open lighthouse.png" }));
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: "Media actions: lighthouse.png" }));
    await user.click(await screen.findByRole("menuitem", { name: "Open chat" }));
    expect(onOpenChat).toHaveBeenCalledWith("websocket:chat-1");

    await user.click(screen.getByRole("button", { name: "Media actions: lighthouse.png" }));
    await user.click(await screen.findByRole("menuitem", { name: "Copy media link" }));
    expect(writeText).toHaveBeenCalledWith(expect.stringContaining("/api/media/sig/img-today"));
    expect(await screen.findByRole("status")).toHaveTextContent("Link copied");

    await user.click(screen.getByRole("button", { name: "Media actions: lighthouse.png" }));
    await user.click(await screen.findByRole("menuitem", { name: "Copy path" }));
    expect(writeText).toHaveBeenCalledWith("/home/test/media/generated/lighthouse.png");
    expect(await screen.findByRole("status")).toHaveTextContent("Path copied");
  });

  it("loads the next page and renders empty/error states", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({
        schemaVersion: 1,
        sessionKey: "",
        total: 1,
        next: "cursor-1",
        groups: [],
      }))
      .mockResolvedValueOnce(jsonResponse(makeMixedPayload()));
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MediaLibraryView
        active
        token="tok"
        sessions={sessions}
        onOpenChat={vi.fn()}
      />,
    );

    expect(await screen.findByText("No media found yet. Load more to check older chats.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Load more" }));
    expect(await screen.findAllByTestId("media-library-tile")).toHaveLength(3);
    expect(fetchMock).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/generated-assets?limit=50&cursor=cursor-1"),
      expect.anything(),
    );
  });

  it("renders retry state on failure", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: false, status: 500, json: async () => ({}) } as Response)
      .mockResolvedValueOnce(jsonResponse(makeMixedPayload()));
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MediaLibraryView
        active
        token="tok"
        sessions={sessions}
        onOpenChat={vi.fn()}
      />,
    );

    expect(await screen.findByText("Could not load media.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findAllByTestId("media-library-tile")).toHaveLength(3);
  });

  it("renders video previews via mobile transport and opens postered player", async () => {
    vi.stubGlobal("IntersectionObserver", undefined);
    const onlyVideo: SessionGeneratedAssetsPayload = {
      schemaVersion: 1,
      sessionKey: "",
      total: 1,
      next: null,
      groups: [{
        id: "g-v",
        sessionKey: "websocket:chat-2",
        turnId: "t1",
        toolCallId: "c1",
        toolName: "mcp_comfy_generate_video",
        sequence: 1,
        startedAt: Date.now(),
        arguments: {},
        artifacts: [makeAsset("vid-1", "clip.mp4", { kind: "video", mime: "video/mp4" })],
      }],
    };
    const runtime = createMobileRuntime({} as MobileTransport);
    vi.spyOn(runtime, "request").mockResolvedValue({
      requestId: 1,
      status: 200,
      headers: {},
      bodyBase64: btoa(JSON.stringify(onlyVideo)),
    });
    installMobileRuntime(runtime);
    const poster = "data:image/jpeg;base64,cG9zdGVy";
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(
      { drawImage: vi.fn() } as unknown as CanvasRenderingContext2D,
    );
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue(poster);
    const user = userEvent.setup();

    render(
      <MediaLibraryView
        active
        token="tok"
        sessions={sessions}
        onOpenChat={vi.fn()}
      />,
    );

    const grid = await screen.findByTestId("media-library-groups");
    const video = await waitFor(() => {
      const element = grid.querySelector('video[src="/api/media/sig/vid-1"]');
      expect(element).not.toBeNull();
      return element!;
    });
    showFrame(video);
    expect(grid.querySelector("canvas[width='320'][height='180']")).not.toBeNull();

    await user.click(screen.getByRole("button", { name: "Open clip.mp4" }));
    const dialog = await screen.findByRole("dialog", { name: "clip.mp4" });
    const player = dialog.querySelector("video[controls]");
    const posterFrame = dialog.querySelector("video[aria-hidden][preload='auto']");
    expect(posterFrame).not.toBeNull();
    showFrame(posterFrame!);
    expect(player).toHaveAttribute("poster", poster);
    expect(player).toHaveAttribute("preload", "none");
  });
});
